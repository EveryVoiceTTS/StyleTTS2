"""Types used by StyleTTS2 synthesis.

Deliberately light: torch is only imported for type checking.
"""

from dataclasses import dataclass
from os import PathLike
from typing import TYPE_CHECKING

from everyvoice.synthesis import Utterance as BaseUtterance

if TYPE_CHECKING:
    import torch


@dataclass
class SynthesisInput:
    """One text to synthesize, with its own settings.

    Attributes:
        text: the text to synthesize
        speaker: the speaker in its output file names; None means the call's
            default_speaker
        language: None means the call's default_language
        basename: the basename of its output files; None means a slug of its text
        reference: the reference audio file for its voice and style, or a style
            from encode_reference(); None means the call's reference
    """

    text: str
    speaker: str | None = None
    language: str | None = None
    basename: str | None = None
    reference: "str | PathLike | torch.Tensor | None" = None


@dataclass
class Utterance(BaseUtterance):
    """One synthesized chunk of input text, or a whole text once combined.

    Has all the attributes of everyvoice.synthesis.Utterance, plus:

    Attributes:
        wav: the waveform, [C (channels), T (samples)], on the CPU
        sample_rate: the sample rate of wav
    """

    wav: "torch.Tensor"
    sample_rate: int
