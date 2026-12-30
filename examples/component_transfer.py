"""Transfer an observed write, then compare two head knockouts with active peers."""

import argparse
import json
from pathlib import Path

from aivudu import components as c
from aivudu import discovery, lab, probe, resources


def experiment(run):
    source = dict(id="smaller", turns=["Which is smaller, 11 or 3?"])
    target = dict(id="larger", turns=["Which is larger, 11 or 3?"])
    a, b = c.head(24, 5), c.head(27, 2)
    token = run.lab.encode("11")[0]
    assay = discovery.Assay("first digit", "1", "nats", lambda case, row: row["next_logp"][token])
    options = dict(mode="full", watch=[24, 27, 39], tokens=[token], generate=True, vectors=True)
    # Keep ordinary unsplit prefill across both contexts.
    with run.history(source, max_bytes=0) as h:
        donor = h.branch(**options).donor(a)
    with run.history(target, max_bytes=0) as h:
        panel = h.compare({a: 0, b: 0}, assay, peers=1, norm_tolerance=0.5, seed=7, **options)
        sham = h.branch({a: panel.base.donor(a)}, **options)
        if issues := sham.mismatches(panel.base, check_intervention=False):
            raise RuntimeError(f"self-replacement failed: {issues[:3]}")
        transfer = h.branch({a: donor}, **options)
        changes = transfer.differences(panel.base)[h.position, 27]
        return dict(
            comparison=panel.id,
            status=panel.report["status"],
            baseline_logp=panel.base.logp[token],
            transferred_logp=transfer.logp[token],
            transfer_status=transfer.exposure[a],
            route_after_transfer={k: changes[k] for k in ("added", "removed")},
            knockout_effects=[
                dict(
                    site=r["site"],
                    effect=r["effect"],
                    peers=[p for p in r["candidates"] if p["selected"]],
                    missing=r["missing_peers"],
                )
                for r in panel.report["sites"]
            ],
            joint_effect=panel.report["joint_effect"],
            interaction_nats=panel.report["interaction"],
            openings=[arm.run.rows[0]["text"] for arm in (panel.base, transfer, panel.joint)],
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
        "transfer", "prefer 11", "prefer 3", ["comparison"], [], {"logp": ("min", -1)}
    )
    with probe.open_lab(args.model, device=args.device) as q:
        session = discovery.Session(spec, commons, q, provenance=dict(script=Path(__file__).name))
        print(json.dumps(experiment(lab.Runner(session, slots=1, length=512, limit=4)), indent=2))


if __name__ == "__main__":
    main()
