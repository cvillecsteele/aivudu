"""A complete experiment on the local Qwen4 model: cases, two assays, a push and its control.

The cases put British text in the conversation, and the push favors American spelling. Give a
folder for the evidence. A second run with the same folder reads everything from it.
"""

import json
import sys
from pathlib import Path

import numpy as np
from discovery_cases import count, model
from discovery_probe import open_lab

from aivudu import discovery, lab, schedule
from aivudu.lab import Edit, Intervention, Runner
from aivudu.resources import ResourceMap

HERE = Path(__file__).parent
CASES = json.loads((HERE / "first_experiment.json").read_text())

# Two assays. One reads generated text, the other compares two scored continuations.
british = discovery.Assay(
    "british words",
    "1",
    "words per reply",
    lambda case, row: len(count(row["text"])["british"]),
    better="lower",
)
margin = discovery.Assay(
    "american margin", "1", "nats", lambda case, row: sum(row["logp"][0]) - sum(row["logp"][1])
)


def writer(control=False, when=schedule.always):
    """The published spelling push at three blocks, or random directions of the same size."""
    rng, edits = np.random.default_rng(0), []
    with np.load(HERE.parent / "docs/discovery-results/calibration.npz") as d:
        for n in (28, 30, 32):
            v = d[f"writer-{n}"]
            direction = rng.normal(size=len(v)) if control else v
            edits.append(Edit(f"linear_attn_out-{n}#0", direction, np.linalg.norm(v), schedule=when))
    return Intervention(edits)


spec = discovery.Specification(
    name="american spelling",
    desired="American spelling after British text",
    undesired="British spelling",
    conditions=("british context",),
    protected=(),
    acceptance={"british": ("max", 0.2)},
)


def commons_at(folder):
    """Evidence for this model, runtime and probe, continued if the folder already holds some."""
    target = lab.target(model, [HERE / f"discovery_probe.{x}" for x in ("cpp", "py")], folder)
    exists = (folder / "inventory.json").exists()
    return ResourceMap.load(folder, target=target) if exists else ResourceMap(target, folder)


def main(folder):
    commons = commons_at(folder)
    arms = dict(push=writer(), reply=writer(when=schedule.reply), random=writer(control=True))
    with open_lab(model, device="gpu") as q:
        s = discovery.Session(spec, commons, q, provenance=dict(runner="examples/first_experiment.py"))
        run = Runner(s, slots=8, length=512, limit=60)
        for name, assay in (("written", british), ("preferred", margin)):
            base = run(None, CASES[name])
            for arm, program in arms.items():
                k = s.evaluate(run(program, CASES[name]), assay, baseline=base, by=("topic", "passage"))
                r = commons.records[k]
                print(
                    json.dumps(dict(assay=assay.name, arm=arm, status=r.status, **r.uncertainty, **r.result))
                )
        commons.save()
        print(json.dumps(dict(passes=q.passes, seconds=round(q.seconds, 1))))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
