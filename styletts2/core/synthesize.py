"""StyleTTS2 synthesis, shared by the CLI and the demo.

The pipeline: build_text_entries() or build_filelist_entries() -> text_to_wav_synthesis()
-> combine_utterance_chunks() -> write_utterances(), run under torch.no_grad().
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from everyvoice import logger
from everyvoice.config.type_definitions import DatasetTextRepresentation
from everyvoice.text.textsplit import chunk_text_with_spacing, resolve_split_params
from everyvoice.utils import slugify, truncate_basename

if TYPE_CHECKING:
    import torch

    from ..lightning import StyleTTS2
    from ..synthesis_types import Utterance


def load_model(model_path: Path, device: "torch.device | str") -> "StyleTTS2":
    """Load a StyleTTS2 model from a checkpoint, in eval mode, on device."""
    import torch

    from ..lightning import StyleTTS2

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = StyleTTS2()
    model.on_load_checkpoint(checkpoint)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model


def load_reference(
    model: "StyleTTS2", reference_path: str | PathLike
) -> "torch.Tensor":
    """Compute the style encoding of a reference audio file, [1, 256], on the
    model's device."""
    import torch

    from ..utils import _load_reference_mel, make_mel_transform

    mel_transform = make_mel_transform(model.config).to(model.device)
    with torch.no_grad():
        ref_mel = _load_reference_mel(reference_path, model.sr, mel_transform)
        return model._encode_reference(ref_mel.to(model.device))


def get_text_split_params(
    model: "StyleTTS2", language: Optional[str]
) -> tuple[bool, tuple[int, int, str, str]]:
    """Calculate text-chunking parameters for StyleTTS2.

    StyleTTS2 has no per-model length statistics, so only the boundaries depend on
    the checkpoint's TextConfig.
    """
    assert model.config is not None
    return resolve_split_params(model.config["ev_config"].text, language)


def _text_entries(
    index: int,
    text: str,
    split_text: bool,
    split_params: tuple[int, int, str, str],
    **fields: Any,
) -> list[dict]:
    """One entry per chunk of text, each with fields."""
    chunks = (
        chunk_text_with_spacing(text, *split_params) if split_text else [(text, False)]
    )
    return [
        {
            "raw_text": chunk,
            **fields,
            "index": index,
            "chunk_index": i,
            "space_after": space_after,
            "is_last_input_chunk": i == len(chunks) - 1,
        }
        for i, (chunk, space_after) in enumerate(chunks)
    ]


def build_text_entries(
    texts: list[str],
    reference_path: str,
    speaker: str,
    language: Optional[str],
    diffusion_steps: int,
    embedding_scale: float,
    acoustic_blend: float,
    prosody_blend: float,
    text_representation: DatasetTextRepresentation = DatasetTextRepresentation.characters,
    split_text: bool = False,
    split_params: tuple[int, int, str, str] = (100, 200, "", ""),
) -> list[dict]:
    """Build one synthesis entry per text, or per chunk of it when split_text is
    set, all sharing the same reference/speaker/language.

    The chunks of a text share its basename, its "index", and are numbered by
    "chunk_index"."""
    entries = []
    for index, t in enumerate(texts):
        entries += _text_entries(
            index,
            t,
            split_text,
            split_params,
            basename=truncate_basename(slugify(t)),
            speaker=speaker,
            language=language,
            reference_path=reference_path,
            diffusion_steps=diffusion_steps,
            embedding_scale=embedding_scale,
            acoustic_blend=acoustic_blend,
            prosody_blend=prosody_blend,
            text_representation=text_representation,
        )
    return entries


def build_filelist_entries(
    rows: Iterable[dict],
    default_reference_path: Optional[str],
    default_speaker: str,
    default_language: Optional[str],
    diffusion_steps: int,
    embedding_scale: float,
    acoustic_blend: float,
    prosody_blend: float,
    split_text: bool = False,
    split_params: tuple[int, int, str, str] = (100, 200, "", ""),
) -> list[dict]:
    """Build one synthesis entry per filelist row, or per chunk of it when
    split_text is set.

    Each row may supply its own 'basename', 'speaker', 'language', and
    'reference'/'reference_path' columns; any that are absent fall back to
    the corresponding default. The row's text representation is inferred
    from which of 'characters'/'phones' is present (matching precedence).

    Raises:
        ValueError: if a row has neither column, or no reference path can be
            resolved.
    """
    entries = []
    for index, d in enumerate(rows):
        if d.get("characters"):
            raw_text = d["characters"]
            text_representation = DatasetTextRepresentation.characters
        elif d.get("phones"):
            raw_text = d["phones"]
            text_representation = DatasetTextRepresentation.ipa_phones
        else:
            raise ValueError(
                f"Filelist row is missing a 'characters' or 'phones' column: {d}"
            )
        reference_path = (
            d.get("reference_path") or d.get("reference") or default_reference_path
        )
        if not reference_path:
            raise ValueError(
                "Missing --reference option, and this filelist row has no"
                f" 'reference'/'reference_path' column: {d}"
            )
        entries += _text_entries(
            index,
            raw_text,
            split_text,
            split_params,
            basename=d.get("basename", truncate_basename(slugify(raw_text))),
            speaker=d.get("speaker", default_speaker),
            language=d.get("language", default_language),
            reference_path=reference_path,
            diffusion_steps=diffusion_steps,
            embedding_scale=embedding_scale,
            acoustic_blend=acoustic_blend,
            prosody_blend=prosody_blend,
            text_representation=text_representation,
        )
    return entries


def text_to_wav_synthesis(
    model: "StyleTTS2", entries: Iterable[dict]
) -> Iterator["Utterance"]:
    """Synthesize each entry, yielding one Utterance per chunk.

    A text with a chunk that can't be encoded is skipped whole, and logged.
    Each reference is encoded once per call.

    Args:
        entries: as from build_text_entries() or build_filelist_entries()
    """
    import itertools

    import torch

    from ..synthesis_types import Utterance
    from ..utils import encode_text_for_inference

    device = model.device
    ref_s_cache: dict[str, torch.Tensor] = {}
    for _, group in itertools.groupby(entries, key=lambda e: e["index"]):
        chunks = list(group)
        try:
            chunk_tokens = [
                encode_text_for_inference(
                    model, c["raw_text"], c["language"], c["text_representation"]
                )
                for c in chunks
            ]
        except ValueError as e:
            logger.error(f"Skipping {chunks[0]['basename']!r}: {e}")
            continue
        for chunk, tokens in zip(chunks, chunk_tokens):
            reference_path = str(chunk["reference_path"])
            if reference_path not in ref_s_cache:
                ref_s_cache[reference_path] = load_reference(model, reference_path)
            language = chunk["language"]
            lang_emb = (
                model._lang_emb(torch.LongTensor([model.lang2id[language]]))
                if language in model.lang2id
                else None
            )
            wav = model._synthesize_text(
                tokens.to(device),
                torch.LongTensor([tokens.size(1)]).to(device),
                ref_s=ref_s_cache[reference_path],
                diffusion_steps=chunk["diffusion_steps"],
                embedding_scale=chunk["embedding_scale"],
                acoustic_blend=chunk["acoustic_blend"],
                prosody_blend=chunk["prosody_blend"],
                lang_emb=lang_emb,
            )
            yield Utterance(
                index=chunk["index"],
                chunk_index=chunk["chunk_index"],
                is_last_chunk=chunk["is_last_input_chunk"],
                space_after=chunk["space_after"],
                text=chunk["raw_text"],
                basename=chunk["basename"],
                speaker=chunk["speaker"],
                language=language,
                wav=torch.from_numpy(wav).unsqueeze(0),
                sample_rate=model.sr,
            )


def combine_utterance_chunks(
    utterances: Iterable["Utterance"],
) -> Iterator["Utterance"]:
    """Combine the chunks of each input text into a single Utterance.

    Each combined Utterance is yielded as soon as its last chunk comes in:
    - its wav is its chunks' concatenated;
    - its text is their texts joined back as in the input text: with a single
      space after the chunks that were followed by a space in the input;
    - its basename is the one shared by all chunks, or else a slug of its text;
    - it has chunk_index 0, is_last_chunk True and space_after False, like a text
      that was not split.
    A text with a single chunk is yielded as is.

    Args:
        utterances: as yielded by text_to_wav_synthesis(): the chunks of each text
            must be consecutive and in order, and the last one must come in.

    Raises:
        ValueError: if utterances doesn't respect the conditions above.
    """
    import torch
    from everyvoice.synthesis import combine_chunk_texts, group_chunks

    for chunks in group_chunks(utterances):
        if len(chunks) == 1:
            yield chunks[0]
        else:
            wav = torch.cat([chunk.wav for chunk in chunks], dim=-1)
            yield combine_chunk_texts(chunks, wav=wav)


def write_utterances(
    utterances: Iterable["Utterance"],
    output_dir: Path,
    global_step: int,
    simple_filenames: bool = False,
) -> Iterator["Utterance"]:
    """Write each utterance as a wav file under output_dir/wav, then yield it.

    Raises:
        ValueError: if an utterance is only a chunk of a text.
    """
    import torchaudio
    from everyvoice.base_cli.prediction_writer import BasePredictionWriter

    writer = BasePredictionWriter(
        save_dir=output_dir / "wav",
        file_extension="pred.wav",
        global_step=global_step,
        include_global_step_in_filename=True,
        simple_filenames=simple_filenames,
    )
    for utterance in utterances:
        if utterance.chunk_index > 0 or not utterance.is_last_chunk:
            raise ValueError(
                f"Utterance {utterance.basename!r} is chunk {utterance.chunk_index} "
                f"of text {utterance.index}: apply combine_utterance_chunks() "
                "before writing."
            )
        filename = writer.get_filename(
            utterance.basename, utterance.speaker, utterance.language
        )
        torchaudio.save(
            filename,
            utterance.wav,
            utterance.sample_rate,
            format="wav",
            encoding="PCM_S",
            bits_per_sample=16,
        )
        logger.info(f"Saved WAV: {filename}")
        yield utterance
