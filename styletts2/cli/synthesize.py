"""The `everyvoice synthesize text-to-wav` CLI command."""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from everyvoice import logger
from everyvoice.base_cli.interfaces import typer_file_option
from everyvoice.config.type_definitions import (
    DatasetTextRepresentation,
    SynthesizeOutputFormats,
)


def synthesize(
    model_path: Path = typer.Argument(
        ...,
        help="Path to a trained StyleTTS2 checkpoint (.ckpt).",
        exists=True,
        file_okay=True,
        dir_okay=False,
    ),
    reference: Path | None = typer_file_option(
        None,
        "--reference",
        "-r",
        help="Reference audio file used to extract speaker style. Required"
        " unless every row of --filelist provides its own 'reference' or"
        " 'reference_path' column.",
    ),
    text: list[str] = typer.Option(
        [],
        "--text",
        "-t",
        help="Text string(s) to synthesize. Repeat the flag for multiple utterances."
        " Use --filelist instead if you want to synthesize a lot of sentences or"
        " have different speaker/language/reference per sentence.",
    ),
    text_representation: DatasetTextRepresentation = typer.Option(
        DatasetTextRepresentation.characters,
        "--text-representation",
        metavar="<repr…>",
        help="The representation of the text passed via --text: 'characters' or"
        " 'phones' (already-phonemized IPA). The input type must be compatible"
        " with your model. Only applies to --text; --filelist rows determine"
        " this automatically from their 'characters'/'phones' column.",
    ),
    filelist: Path | None = typer_file_option(
        None,
        "--filelist",
        "-f",
        help="The path to a file containing a list of utterances (a.k.a filelist)."
        " Expected columns: 'basename', 'characters' (or 'phones'), 'speaker',"
        " 'language', and optionally 'reference' (or 'reference_path'). Any column"
        " that is absent falls back to the corresponding --speaker/--language/"
        "--reference CLI option. Use --text if you want to just synthesize one sample.",
    ),
    output_dir: Path = typer.Option(
        Path("synthesis_output"),
        "--output-dir",
        "-o",
        help="Directory where synthesized files will be written."
        " By default, filenames include the basename, speaker, language, and"
        " other metadata, e.g. 'LJ050-0269--LJ--eng--ckpt=100000--pred.wav'."
        " Use --simple-filenames to write just 'LJ050-0269.wav' instead.",
    ),
    output_types: list[SynthesizeOutputFormats] = typer.Option(
        [SynthesizeOutputFormats.wav],
        "--output-type",
        metavar="<format>",
        help="Output format(s) to produce. For now, only '**wav**' is supported",
        # + ", ".join(format.value for format in SynthesizeOutputFormats),
    ),
    simple_filenames: bool = typer.Option(
        False,
        "--simple-filenames",
        help="Write output filenames as just the basename and extension"
        " (e.g. 'LJ050-0269.wav') instead of the default."
        " Only use this if your basenames are unique across speakers and"
        " languages, otherwise outputs can overwrite each other.",
    ),
    accelerator: str = typer.Option(
        "auto",
        "--accelerator",
        help="Lightning accelerator: 'cpu', 'gpu', or 'auto'.",
    ),
    speaker: str = typer.Option(
        "default",
        "--speaker",
        "-s",
        help="Speaker label written into output filenames.",
    ),
    language: str | None = typer.Option(
        None,
        "--language",
        "-l",
        help="Language tag written into output filenames, and used to select "
        "a g2p engine/normalization rules for text processing. For "
        "multilingual checkpoints (must match a language seen during "
        "training), this also selects the language embedding. Defaults to "
        "the checkpoint's own (single) training language for monolingual "
        "checkpoints.",
    ),
    diffusion_steps: int = typer.Option(
        5,
        "--diffusion-steps",
        help="Number of diffusion sampling steps (higher = slower but smoother).",
    ),
    embedding_scale: float = typer.Option(
        1.0,
        "--embedding-scale",
        help="Classifier-free guidance scale for the diffusion sampler.",
    ),
    acoustic_blend: float = typer.Option(
        0.3,
        "--acoustic-blend",
        help="Blend weight for acoustic style (0 = pure reference, 1 = pure diffusion).",
    ),
    prosody_blend: float = typer.Option(
        0.7,
        "--prosody-blend",
        help="Blend weight for prosody style (0 = pure reference, 1 = pure diffusion).",
    ),
):
    """Synthesize audio from text using a trained StyleTTS2 model

    Examples:

    **styletts2 synthesize logs_and_checkpoints/.../stage-2-last.ckpt \\
        --reference path/to/reference.wav \\
        --text "Hello world" --text "How are you?"**

    Or, for batch synthesis from a filelist:

    **styletts2 synthesize logs_and_checkpoints/.../stage-2-last.ckpt \\
        --reference path/to/reference.wav --filelist my_filelist.psv --simple-filenames**
    """
    # Do argument error checking before doing expensive imports
    if text and filelist:
        raise typer.BadParameter(
            "Got arguments for both --text and --filelist."
            " You can only synthesize using one of these options"
        )
    if not text and not filelist:
        raise typer.BadParameter("You must define either --text or --filelist")
    if text and reference is None:
        raise typer.BadParameter(
            "Missing --reference option, which is required when using --text."
        )

    from everyvoice.utils import spinner

    with spinner():
        import torch
        from everyvoice.utils.heavy import get_device_from_accelerator
        from tqdm import tqdm

        from ..core.synthesize import (
            build_filelist_entries,
            build_text_entries,
            combine_utterance_chunks,
            get_text_split_params,
            load_model,
            text_to_wav_synthesis,
            write_utterances,
        )

    device = get_device_from_accelerator(accelerator)

    logger.info(f"Loading StyleTTS2 model from {model_path}")
    model = load_model(model_path, device)

    language = language or next(iter(model.lang2id.keys()), None)
    if language is None:
        raise typer.BadParameter(
            "Cannot determine the default language, please provide the --language option."
        )

    split_text, split_params = get_text_split_params(model, language)

    try:
        if text:
            entries = build_text_entries(
                text,
                str(reference),
                speaker,
                language,
                diffusion_steps,
                embedding_scale,
                acoustic_blend,
                prosody_blend,
                text_representation=text_representation,
                split_text=split_text,
                split_params=split_params,
            )
        else:
            assert filelist is not None and model.config is not None
            filelist_loader = model.config["ev_config"].training.filelist_loader
            entries = build_filelist_entries(
                filelist_loader(filelist),
                str(reference) if reference else None,
                speaker,
                language,
                diffusion_steps,
                embedding_scale,
                acoustic_blend,
                prosody_blend,
                split_text=split_text,
                split_params=split_params,
            )
    except ValueError as e:
        logger.error(str(e))
        sys.exit(1)

    if SynthesizeOutputFormats.wav not in output_types:
        logger.warning("No output format requested; nothing to do.")
        return

    with torch.no_grad():
        chunks = tqdm(
            text_to_wav_synthesis(model, entries),
            desc="Synthesizing",
            total=len(entries),
        )
        for _ in write_utterances(
            combine_utterance_chunks(chunks),
            output_dir,
            model.global_step_at_load or 0,
            simple_filenames=simple_filenames,
        ):
            pass

    logger.info(f"Synthesis complete. Output saved to {output_dir}")
