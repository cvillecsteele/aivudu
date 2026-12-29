"""Frozen family holdout. Predict any new exact failure before opening the audit."""

import argparse
import json
import random
from pathlib import Path

from qwen4_probe import open_probe

from aivudu.spectrum import EXTENDED as POOL
from aivudu.spectrum import QUICK, InterferenceSpectrum, qwen_runner

ARMS = (
    ("literal", "qwen4/quantum-ogres.gguf"),
    ("dispatch", "dispatch/alphabetize.gguf"),
    ("handoff", "handshake/sum-double.gguf"),
    ("handoff", "multiline/list-sort-candidate.gguf"),
)

picked = random.Random(4021).sample(list(POOL), len(QUICK))
PANELS = {"quick": QUICK, "random": tuple(picked), "audit": tuple(c for c in POOL if c not in picked)}


def run(probe, target, root, out):
    for name, cases in PANELS.items():
        panel = InterferenceSpectrum(qwen_runner(probe), target, cases, name + "-v1")
        base = panel.baseline()
        for family, path in ARMS:
            result = panel.assess(root / path, reference=base)
            summary = result.summary()
            loss = bool(summary["regressions"]) if summary["eligible"] else None
            row = dict(
                family=family,
                path=path,
                split=name,
                loss=loss,
                warning=summary["max_kl"] >= 0.1,
                report=result.to_dict(),
            )
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            print(name, path, summary, round(result.seconds, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runtime", required=True)
    args = parser.parse_args()
    with args.output.open("x") as f, open_probe(args.model) as q:
        run(q, args.model.name + "/" + args.runtime + "/cpu8-off", args.root, f)
