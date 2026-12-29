"""Rebuild the frozen adaptive GGUF offline from the selected Qwen4 calibration."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from aivudu import dynamics, governor
from aivudu.composition import export_composition
from aivudu.latch import Register
from aivudu.resources import digest

RESULTS = Path(__file__).resolve().parents[1] / "docs/governor-results"


def rebuild(folder=RESULTS):
    with np.load(folder / "calibration.npz", allow_pickle=False) as data:
        r = Register(*map(int, data["address"]))
        slot = SimpleNamespace(resource=r, chosen=str(data["chosen"]))
        native = {
            "kernel": np.zeros((8192, 4), dtype=np.float32),
            "ssm_a": np.zeros(32),
            "ssm_dt.bias": np.zeros(32),
            "ssm_beta_alpha.weight": np.zeros((64, 2048)),
        }
        native["kernel"][[r.address, 2048 + r.address, 4096 + r.channel], 3] = data["taps"]
        native["ssm_a"][r.head] = data["slope"]
        native["ssm_dt.bias"][r.head] = data["bias"]
        native["ssm_beta_alpha.weight"][[r.head, r.head + 32]] = data["gates"]
        reader = governor.Signal(data["reference"], data["reader"])
        controller = governor.synthesize_governor(
            slot,
            dynamics.accumulate("early answer", slot.chosen, gain=0.12),
            dynamics.decay(slot.chosen, half_life_tokens=12),
            reader,
            native,
            sensitivity=1.35,
        )
        return export_composition(controller.factors(24 * data["direction"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    data = rebuild()
    with output.open("xb") as f:
        f.write(data)
    print(json.dumps(dict(path=str(output), sha256=digest(output))))
