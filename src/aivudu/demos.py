"""Small, checkpoint-specific calibrations for learning the public Python API.

Start with load_workshop(). No model files, device runtime or network needed.
"""

from dataclasses import dataclass
from importlib.resources import files
from typing import BinaryIO

import numpy as np

from .composition import EventProjection, export_composition
from .latch import Latch, Register

# Variant F in docs/composition-results/clean/stock.json.
WORKSHOP_SHA256 = "409418c61153f112e88cefb7461b5aa1f74831826f73a08b308275f7bdb3ab59"


@dataclass
class Workshop:
    """Two calibrated Qwen4 latches, an opening event and the observed permit bit.

    The Boolean arrays are construction labels. The adapter reads the actual
    permit from recurrent memory at inference time.
    """

    permit: Latch
    workshop: Latch
    downstream: EventProjection
    permit_active: np.ndarray
    relay: np.ndarray
    readout: tuple[np.ndarray, np.ndarray]

    @property
    def opened(self) -> np.ndarray:
        """Token positions for 'The workshop has opened for the day.'"""
        return self.downstream.event.copy()

    def compile(self, workshop: Latch) -> bytes:
        """Compose the permit, edited workshop and joint answer port as a GGUF LoRA."""
        if workshop.register != self.workshop.register:
            raise ValueError("the readout requires the calibrated workshop register")
        permit = self.permit.factors(direction=self.relay)
        permit["output.weight"] = self.readout
        return export_composition(permit, workshop.factors(boost=0.08))


def _load_workshop(stream: BinaryIO) -> Workshop:
    with np.load(stream, allow_pickle=False) as data:

        def latch(name):
            reg = Register(*map(int, data[name + "_address"]))
            # Latch.factors uses only these three direct convolution taps.
            kernel = np.zeros((8192, 4))
            kernel[[reg.address, reg.address + 2048, reg.channel + 4096], 3] = data[name + "_taps"]
            return Latch(reg, data[name + "_readers"], kernel, *data[name + "_gains"])

        writers = np.zeros((248320, 4))
        writers[data["tokens"]] = data["writers"]
        return Workshop(
            latch("permit"),
            latch("workshop"),
            EventProjection(data["opened"], data["basis"], float(data["penalty"])),
            data["active"],
            data["relay"],
            (data["readout"], writers),
        )


def load_workshop() -> Workshop:
    """Load a fresh copy of the Qwen4-35B-A3B-Unbound-Q5_K_M interlock calibration.

    Use conditional_write(case.permit, case.workshop, case.downstream,
    event=case.opened, enabled=case.permit_active), then case.compile(result).
    Only the original combination has the published validation record.
    """
    with files("aivudu").joinpath("_workshop.npz").open("rb") as stream:
        return _load_workshop(stream)
