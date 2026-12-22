"""StyleTTS2 synthesis, shared by the CLI and the API.

The pipeline: build_text_entries() or build_filelist_entries() -> encode_entries()
-> text_to_wav_synthesis() -> combine_utterance_chunks() -> write_utterances().
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from everyvoice import logger
from everyvoice.config.type_definitions import (
    DatasetTextRepresentation,
    SynthesizeOutputFormats,
)
from everyvoice.text.textsplit import chunk_text_with_spacing, resolve_split_params
from everyvoice.utils import slugify, truncate_basename

if TYPE_CHECKING:
    import torch

    from ..lightning import StyleTTS2
    from ..synthesis_types import SynthesisInput, Utterance


def load_model(model_path: Path, device: "torch.device | str") -> "StyleTTS2":
    """Load a StyleTTS2 model from a checkpoint, in eval mode, on device.

    Warns if it is a stage 1 checkpoint, whose diffusion model is untrained.
    """
    import torch

    from ..lightning import StyleTTS2

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = StyleTTS2()
    model.on_load_checkpoint(checkpoint)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    if model.mode == "first":
        logger.warning(
            f"{model_path} is a stage 1 checkpoint: its diffusion model is untrained,"
            " so expect poor synthesis. Use a stage 2 or finetune checkpoint instead."
        )
    return model


def encode_reference(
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


def default_language(model: "StyleTTS2", language: Optional[str]) -> str:
    """Return language, or else the model's first language, logged if the model
    has several.

    Raises:
        ValueError: if language is not given and the model has no languages.
    """
    if language:
        return language
    languages = list(model.lang2id)
    if not languages:
        raise ValueError("Cannot determine the default language: please provide one.")
    if len(languages) > 1:
        logger.info(
            f"No language given: using {languages[0]!r}, the first of the model's"
            f" languages {languages}."
        )
    return languages[0]


def get_text_split_params(
    model: "StyleTTS2", language: Optional[str], split_text: Optional[bool] = None
) -> tuple[bool, tuple[int, int, str, str]]:
    """Calculate text-chunking parameters for StyleTTS2.

    StyleTTS2 has no per-model length statistics, so only the boundaries depend on
    the checkpoint's TextConfig.

    Args:
        split_text: whether to split long texts into chunks; None means use the
            model's text config (text.split_text)
    """
    assert model.config is not None
    text_config = model.config["ev_config"].text
    if split_text is not None and split_text != text_config.split_text:
        # resolve_split_params() only looks up boundaries when text.split_text is set
        text_config = text_config.model_copy(update={"split_text": split_text})
    return resolve_split_params(text_config, language)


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
    texts: Iterable["str | SynthesisInput"],
    reference: "str | PathLike | torch.Tensor | None",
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
    set.

    The reference, speaker, language and basename of a SynthesisInput override the
    defaults. The chunks of a text share its basename, its "index", and are
    numbered by "chunk_index".

    Raises:
        ValueError: if a text has no reference, and there is no default one.
    """
    from ..synthesis_types import SynthesisInput

    entries = []
    for index, t in enumerate(texts):
        if isinstance(t, str):
            t = SynthesisInput(t)
        text_reference = reference if t.reference is None else t.reference
        if text_reference is None:
            raise ValueError(f"No reference for text {index}, and no default one.")
        entries += _text_entries(
            index,
            t.text,
            split_text,
            split_params,
            basename=t.basename or truncate_basename(slugify(t.text)),
            speaker=t.speaker or speaker,
            language=t.language or language,
            reference=text_reference,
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
        reference = (
            d.get("reference_path") or d.get("reference") or default_reference_path
        )
        if not reference:
            raise ValueError(
                "Missing --reference option, and this filelist row has no"
                f" 'reference'/'reference_path' column: {d}"
            )
        entries += _text_entries(
            index,
            raw_text,
            split_text,
            split_params,
            basename=d.get("basename") or truncate_basename(slugify(raw_text)),
            speaker=d.get("speaker") or default_speaker,
            language=d.get("language") or default_language,
            reference=reference,
            diffusion_steps=diffusion_steps,
            embedding_scale=embedding_scale,
            acoustic_blend=acoustic_blend,
            prosody_blend=prosody_blend,
            text_representation=text_representation,
        )
    return entries


def encode_entries(model: "StyleTTS2", entries: Iterable[dict]) -> list[dict]:
    """Check the entries against the model, and add the "tokens" of each one.

    A text with a chunk that can't be encoded is skipped whole, and logged.

    Args:
        entries: as from build_text_entries() or build_filelist_entries()

    Raises:
        ValueError: if the model can't synthesize the entries' text
            representation, or doesn't know their language.
        NotImplementedError: see check_text_representation().
    """
    import itertools

    from ..utils import check_text_representation, encode_text_for_inference

    entries = list(entries)
    for text_representation in {e["text_representation"] for e in entries}:
        check_text_representation(model, text_representation)
    languages = list(model.lang2id)
    unknown = {e["language"] for e in entries}.difference(languages)
    if languages and unknown:
        raise ValueError(
            f"This model doesn't know language(s) {sorted(unknown)}: use one of"
            f" {languages}."
        )

    encoded = []
    for _, group in itertools.groupby(entries, key=lambda e: e["index"]):
        chunks = list(group)
        try:
            encoded += [
                {
                    **c,
                    "tokens": encode_text_for_inference(
                        model, c["raw_text"], c["language"], c["text_representation"]
                    ),
                }
                for c in chunks
            ]
        except ValueError as e:
            logger.error(f"Skipping {chunks[0]['basename']!r}: {e}")
    return encoded


def text_to_wav_synthesis(
    model: "StyleTTS2", entries: Iterable[dict]
) -> Iterator["Utterance"]:
    """Synthesize each entry, yielding one Utterance per chunk.

    Each reference file is encoded once per call.

    Args:
        entries: as from encode_entries()
    """
    import torch

    from ..synthesis_types import Utterance

    device = model.device
    ref_s_cache: dict[str, torch.Tensor] = {}
    for chunk in entries:
        reference = chunk["reference"]
        with torch.no_grad():
            if isinstance(reference, torch.Tensor):
                ref_s = reference
            else:
                if str(reference) not in ref_s_cache:
                    ref_s_cache[str(reference)] = encode_reference(model, reference)
                ref_s = ref_s_cache[str(reference)]
            language = chunk["language"]
            lang_emb = (
                model._lang_emb(torch.LongTensor([model.lang2id[language]]))
                if language in model.lang2id
                else None
            )
            tokens = chunk["tokens"]
            wav = model._synthesize_text(
                tokens.to(device),
                torch.LongTensor([tokens.size(1)]).to(device),
                ref_s=ref_s,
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


def check_output_types(
    output_types: Iterable[SynthesizeOutputFormats | str],
) -> list[SynthesizeOutputFormats]:
    """Convert output_types to SynthesizeOutputFormats.

    Raises:
        ValueError: for a format StyleTTS2 can't write yet: anything but wav.
    """
    formats = [SynthesizeOutputFormats(t) for t in output_types]
    unsupported = [f.value for f in formats if f != SynthesizeOutputFormats.wav]
    if unsupported:
        raise ValueError(
            "StyleTTS2 can only write wav files for now, not: " + ", ".join(unsupported)
        )
    return formats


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
