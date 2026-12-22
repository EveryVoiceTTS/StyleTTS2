"""Types used by StyleTTS2 synthesis.

Deliberately light: torch is only imported for type checking.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from everyvoice.synthesis import Utterance as BaseUtterance

if TYPE_CHECKING:
    import torch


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
