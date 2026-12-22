"""The styletts2 API: for use and documentation, see everyvoice.api.styletts2"""

__all__ = [
    "load_config",
    "preprocess",
    "train",
    "load_model",
    "encode_reference",
    "synthesize",
    "synthesize_to_files",
    "text_to_wav",
    "combine_chunks",
    "write_to_files",
    "SynthesisInput",
    "Utterance",
]

import multiprocessing as mp
from collections.abc import Iterable, Iterator, Sequence
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

from everyvoice.config.type_definitions import (
    DatasetTextRepresentation,
    SynthesizeOutputFormats,
)

from . import core
from .ev_config import StyleTTS2Config
from .synthesis_types import SynthesisInput, Utterance

if TYPE_CHECKING:
    import torch

    from .lightning import StyleTTS2


def load_config(
    config_file: Path | str,
) -> StyleTTS2Config:
    """Load a StyleTTS2 configuration from config_file.

    Your StyleTTS2 config file is called "config/everyvoice-text-to-wav.yaml" if it
    was created using the "everyvoice new-project" wizard.

    If you need to override any values, change them in the returned config object.

    Args:
        config_file (Path|str): StyleTTS2 configuration filename
    """
    return core.load_config(config_file=Path(config_file))


def preprocess(
    config: StyleTTS2Config,
    steps: list[str] = core.PREPROCESS_CATEGORIES,
    cpus: int = min(4, mp.cpu_count()),
    overwrite: bool = False,
    debug: bool = False,
) -> None:
    """Preprocess data for text-to-wav (StyleTTS2) training.

    The datasets to process are described in config.

    Args:
        config (StyleTTS2Config): your StyleTTS2 configuration
        steps (list[str]): steps to process, one or more of "audio", "text"
        cpus (int): how many CPUs to use for preprocessing
        overwrite (bool): if false, existing files will be kept and only new files will be generated;
                   if true, redo all preprocessing, even if files already exist
        debug (bool): enable debugging
    """
    core.preprocess(
        config=config,
        steps=steps,
        cpus=cpus,
        overwrite=overwrite,
        debug=debug,
    )


def train(
    config: "StyleTTS2Config",
    config_file: str | Path | None = None,
    mode: str | core.TrainingMode = "first",
    precision: str = "32",
    accelerator: str = "auto",
    devices: str | int = "auto",
    nodes: int = 1,
    strategy: str = "auto",
    auto_resume: bool = False,
):
    """Train an end-to-end (StyleTTS2) model

    Args:
        config (StyleTTS2Config): your StyleTTS2 configuration
        config_file (str | Path | None): for logging purposes only -- if provided, the logs will include a copy of this file
        mode ("first" | "second" | "finetune"): Training mode: "first" (acoustic pre-training with TMS), "second" (joint diffusion+adversarial), or "finetune"
        precision (str): Floating-point precision passed to Lightning Trainer (e.g., "32", "16-mixed", "bf16-mixed")
        accelerator (str): PyTorch Lightning Accelerator to use: https://pytorch-lightning.readthedocs.io/en/stable/extensions/accelerator.html
        devices ("auto" | str | int): the number of GPUs to use on each node as a str or int; use "auto" to let PyTorch Lightning decide
        nodes (int): the number of nodes to use
        strategy (str): the strategy for data parallelization: https://pytorch-lightning.readthedocs.io/en/stable/accelerators/gpu_intermediate.html"
        auto_resume (bool): Continue this experiment from its last checkpoint if it has one; otherwise start a new run. Enabled automatically when Slurm requeues the job.
    """
    core.train(
        config=config,
        config_file=config_file,
        mode=core.TrainingMode(mode),
        precision=precision,
        accelerator=accelerator,
        devices=str(devices),
        nodes=nodes,
        strategy=strategy,
        auto_resume=auto_resume,
    )


def load_model(
    model_path: Path | str,
    accelerator: str = "auto",
) -> "StyleTTS2":
    """Load a StyleTTS2 model from a checkpoint, ready for synthesis.

    Its configuration is available as model.config, and the training step the
    checkpoint was saved at as model.global_step_at_load. Loading a stage 1
    checkpoint logs a warning: its diffusion model is untrained.

    Args:
        model_path (Path|str): the StyleTTS2 checkpoint, e.g. the
            "stage-2-last.ckpt" saved by train()
        accelerator (str): determines the device the model is loaded on, one of
            "auto", "cpu", "gpu" or "mps"; see train()
    """
    from everyvoice.utils.heavy import get_device_from_accelerator

    from .core.synthesize import load_model as core_load_model

    return core_load_model(
        Path(model_path), device=get_device_from_accelerator(accelerator)
    )


def encode_reference(model: "StyleTTS2", reference_path: Path | str) -> "torch.Tensor":
    """Compute the style of a reference audio file, to reuse it across calls.

    Args:
        model: the model the style is for, see load_model()
        reference_path: the reference audio file

    Returns: the style, to pass as reference to synthesize() or in a
        SynthesisInput, on the model's device
    """
    from .core.synthesize import encode_reference as core_encode_reference

    return core_encode_reference(model, reference_path)


### Synthesis pipeline -- all in one functions


def synthesize(
    model: "StyleTTS2",
    texts: Iterable[str | SynthesisInput] | str | SynthesisInput,
    **text_to_wav_args,
) -> Iterator[Utterance]:
    """Synthesize texts in memory: text_to_wav() and combine_chunks() in one call.

    Args:
        model: see text_to_wav()
        texts: see text_to_wav()
        **text_to_wav_args: see text_to_wav()

    Yields: one Utterance per input text, in the order of the texts, as soon as
        it is synthesized. Texts that can't be encoded are skipped.
    """
    yield from combine_chunks(text_to_wav(model, texts, **text_to_wav_args))


def synthesize_to_files(
    model: "StyleTTS2",
    texts: Iterable[str | SynthesisInput] | str | SynthesisInput,
    output_dir: Path | str,
    output_types: Sequence[SynthesizeOutputFormats | str],
    *,
    simple_filenames: bool = False,
    **text_to_wav_args,
) -> None:
    """Synthesize texts and write their files: synthesize() and write_to_files()
    in one call.

    Args:
        model: see text_to_wav()
        texts: see text_to_wav()
        output_dir: see write_to_files()
        output_types: see write_to_files()
        simple_filenames: see write_to_files()
        **text_to_wav_args: see text_to_wav()
    """
    utterances = synthesize(model, texts, **text_to_wav_args)
    # Nothing runs until the generators are iterated through
    for _ in write_to_files(
        utterances, model, output_dir, output_types, simple_filenames=simple_filenames
    ):
        pass


### Synthesis pipeline -- component functions for fine control


def text_to_wav(
    model: "StyleTTS2",
    texts: Iterable[str | SynthesisInput] | str | SynthesisInput,
    *,
    reference: "Path | str | PathLike | torch.Tensor | None" = None,
    default_language: str | None = None,
    default_speaker: str = "default",
    text_representation: str | DatasetTextRepresentation = "characters",
    split_text: bool | None = None,
    diffusion_steps: int = 5,
    embedding_scale: float = 1.0,
    acoustic_blend: float = 0.3,
    prosody_blend: float = 0.7,
) -> Iterator[Utterance]:
    """The text-to-wav stage: synthesize the waveforms of texts with model, one
    chunk at a time.

    Long texts are split into chunks, which are synthesized separately, in order.
    Filter the result through combine_chunks() to get one Utterance per input
    text.

    The texts are checked and encoded before this function returns, so errors in
    them are raised right away.

    Args:
        model: the model to use, see load_model(); synthesis runs on the device
            the model is on
        texts: the utterances to synthesize, or a single one; each a str, or a
            SynthesisInput to set its own reference, speaker, language or
            basename
        reference: the reference audio file for the voice and style of the texts
            that don't set theirs, or a style from encode_reference()
        default_language: the language of the texts that don't set theirs; it
            selects the language embedding of multilingual models; None means the
            model's first language, which is logged if the model has several
        default_speaker: the speaker of the texts that don't set theirs: only a
            label in file names, since the voice comes from the reference
        text_representation: the representation of the texts: "characters", or
            "phones" (already-phonemized IPA), which requires a model trained on
            phones
        split_text: whether to split long texts into chunks; None means use the
            model's configuration (text.split_text)
        diffusion_steps: the number of diffusion sampling steps: higher is slower
            but smoother
        embedding_scale: the classifier-free guidance scale of the diffusion
            sampler
        acoustic_blend: the blend weight of the acoustic style: 0 is pure
            reference, 1 is pure diffusion
        prosody_blend: the blend weight of the prosody style: 0 is pure
            reference, 1 is pure diffusion

    Yields: one Utterance per chunk of input text, in the order of the texts,
        with its wav on the CPU. A text with a chunk that can't be encoded is
        skipped whole, with a log message.

    Raises:
        ValueError: if a text has no reference, or a language the model doesn't
            know, or if the model can't synthesize text_representation.
    """
    from .core.synthesize import (
        build_text_entries,
    )
    from .core.synthesize import default_language as get_default_language
    from .core.synthesize import (
        encode_entries,
        get_text_split_params,
        text_to_wav_synthesis,
    )

    if isinstance(texts, (str, SynthesisInput)):
        texts = [texts]
    language = get_default_language(model, default_language)
    split_text, split_params = get_text_split_params(model, language, split_text)
    entries = build_text_entries(
        texts,
        reference,
        default_speaker,
        language,
        diffusion_steps,
        embedding_scale,
        acoustic_blend,
        prosody_blend,
        text_representation=DatasetTextRepresentation(text_representation),
        split_text=split_text,
        split_params=split_params,
    )
    return text_to_wav_synthesis(model, encode_entries(model, entries))


def combine_chunks(utterances: Iterable[Utterance]) -> Iterator[Utterance]:
    """Combine the chunks of each input text from text_to_wav() into one Utterance.

    Each combined Utterance is yielded as soon as the last chunk of its text
    comes in. Its wav is its chunks' waveforms joined end to end; its text is its
    chunks' texts joined back as in the input: with a space where the input had
    whitespace between them. Texts that were not split pass through unchanged.

    Args:
        utterances: as yielded by text_to_wav()

    Yields: one Utterance per input text, in the order of the texts, except for
        those that text_to_wav() skips.

    Raises:
        ValueError: if a text's chunks are missing, out of order, or interleaved
            with another text's.
    """
    from .core.synthesize import combine_utterance_chunks

    yield from combine_utterance_chunks(utterances)


def write_to_files(
    utterances: Iterable[Utterance],
    model: "StyleTTS2",
    output_dir: Path | str,
    output_types: Sequence[SynthesizeOutputFormats | str],
    *,
    simple_filenames: bool = False,
) -> Iterator[Utterance]:
    """Write the files of each synthesized text from combine_chunks(), as the
    `everyvoice synthesize text-to-wav` command does, and yield it unchanged.

    The files are written as the utterances go through: iterate over the result,
    to actually write the files.

    Args:
        utterances: as yielded by combine_chunks()
        model: the model that synthesized utterances, for its training step,
            which is part of the file names
        output_dir: the directory to write to, in subdirectories by output type
        output_types: the formats to write; only "wav" for now
        simple_filenames: if set, name files only by their basenames

    Yields: each utterance, after writing its files.

    Raises:
        ValueError: if output_types has a format other than "wav", or if an
            utterance is only a chunk of a text: apply combine_chunks() first.
    """
    from .core.synthesize import check_output_types, write_utterances

    # Check output_types now, before iteration starts
    if SynthesizeOutputFormats.wav not in check_output_types(output_types):
        return iter(utterances)
    return write_utterances(
        utterances,
        Path(output_dir),
        model.global_step_at_load or 0,
        simple_filenames=simple_filenames,
    )
