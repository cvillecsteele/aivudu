"""Re-score the published Qwen4 transfer experiment using only the committed traces."""

import hashlib
import json
from pathlib import Path

import numpy as np

from aivudu import dynamics as dyn

DATA = Path(__file__).resolve().parents[1] / "docs/dynamics-results"


def main():
    summary = json.loads((DATA / "summary.json").read_text())

    def read(name):
        raw = (DATA / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != summary["records"][name]:
            raise ValueError(f"record differs from manifest: {name}")
        return json.loads(raw)

    plan = read("BC-freeze.json")
    request = next(dyn.Primitive(**item) for item in plan["requirements"] if item["kind"] == "couple")
    curves = {}
    for adapter, mode, count in plan["tests"]:
        name = f"{adapter}-{mode}"
        trials = read(name + ".json")
        if len(trials) != count or any([r["value"] for r in t["rows"]] != plan["grid"] for t in trials):
            raise ValueError(f"unexpected sweep: {name}")
        # Each row is a history. Only the reverse control measures the upstream state.
        target = 0 if mode == "reverse" else 1
        curves[name] = [[r["after"][target] - r["before"][target] for r in t["rows"]] for t in trials]

    report = dyn.response_curve(request, plan["grid"], curves.pop("linked2-source"))
    curves.pop("pulse2-source")  # Separate gain experiment.
    limit = plan["max_mean_control_span"]
    spans = {name: float(np.ptp(y, axis=1).mean()) for name, y in curves.items()}
    print(
        json.dumps(
            {
                "adapter": plan["hashes"]["linked2"],
                "coupling": report,
                "control_limit": limit,
                "control_spans": spans,
                "failed_controls": [name for name, span in spans.items() if span > limit],
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
