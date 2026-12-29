"""Reconstruct the tested protected spelling example for the inference guide."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from aivudu.composition import export_composition

RESULTS = Path(__file__).resolve().parents[1] / "docs/capacity-results"


def rebuild(name):
    """A sealed adapter from saved factors. No model or network needed."""
    with np.load(RESULTS / "calibration.npz") as d:
        parts = [
            {f"blk.{n}.ssm_out.weight": (d[f"{name}/reader-{n}"][None], d[f"{name}/writer-{n}"][:, None])}
            for n in (28, 30, 32)
        ]
    return export_composition(*parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    payload = rebuild("soft-0.3")
    digest = hashlib.sha256(payload).hexdigest()
    if digest != json.loads((RESULTS / "seal.json").read_text())["adapters"]["soft-0.3"]:
        raise ValueError("adapter differs from reference")
    with path.open("xb") as f:
        f.write(payload)
    print(json.dumps({"path": str(path), "sha256": digest}))
