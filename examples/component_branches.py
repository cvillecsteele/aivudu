"""Inspect one decision with Qwen4 and llama.cpp. Supply the first GGUF shard and a fresh folder."""

import argparse
import json
from pathlib import Path

from aivudu import components as c
from aivudu import discovery, lab, probe, resources


def compare(run):
    case = dict(id="larger", turns=["Which is larger, 11 or 3?"])
    token = run.lab.encode("11")[0]
    options = dict(watch=[24, 27, 39], tokens=[token], generate=True, vectors=True)
    with run.history(case) as h:
        base = h.branch(**options)
        full = h.branch(mode="full", **options)
        if issues := base.mismatches(h.branch(mode="split", **options)):
            raise RuntimeError(f"restore failed against fresh split: {issues[:3]}")
        drift = base.mismatches(full)
        # Choose an ID once. The rank belongs to this particular observation.
        expert = c.expert(24, base.at(24).route[1])
        head = c.head(27, 2)
        edits = dict(
            sham={expert: 1, head: 1}, half={expert: 0.5}, A={expert: 0}, B={head: 0}, AB={expert: 0, head: 0}
        )
        arms = {"base": base, **{name: h.branch(edit, **options) for name, edit in edits.items()}}
        joint = h.branch(edits["AB"], mode="split", **options)
        if issues := arms["AB"].mismatches(joint):
            raise RuntimeError(f"joint restore failed: {issues[:3]}")
        # This example reports the split experiment only. Keep the full audit visible.
        scores = {name: arm.logp[token] for name, arm in arms.items()}
        delta = arms["A"].differences(base)[h.position, 27]
        assay = discovery.Assay("first digit", "1", "nats", lambda case, row: row["next_logp"][token])
        run.session.evaluate(arms["AB"].run, assay, baseline=base.run)
        run.commons.save()
        return dict(
            mode="split with prefix restore",
            prefix_tokens=h.position,
            snapshot_bytes=h.snapshot_bytes,
            full_mismatch_count=len(drift),
            first_full_mismatch=next(iter(drift), None),
            full_logp=full.logp[token],
            expert_24=expert.index,
            head_27=head.index,
            logp=scores,
            interaction_nats=scores["AB"] - scores["A"] - scores["B"] + scores["base"],
            route_27_after_A=dict(added=delta["added"], removed=delta["removed"]),
            replies={name: arm.run.rows[0]["text"] for name, arm in arms.items()},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    target = lab.target(args.model, directory=args.directory, device=args.device)
    commons = resources.ResourceMap(target, args.directory)
    spec = discovery.Specification(
        "larger", "prefer 11", "prefer 3", ["comparison"], [], {"logp": ("min", -1)}
    )
    with probe.open_lab(args.model, device=args.device) as q:
        session = discovery.Session(spec, commons, q, provenance=dict(script=Path(__file__).name))
        print(json.dumps(compare(lab.Runner(session, slots=1, length=512, limit=4)), indent=2))


if __name__ == "__main__":
    main()
