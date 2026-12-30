"""Compare a transferred write, memory and routing on a matched pair. Rank two heads."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from aivudu import components as c
from aivudu import discovery, lab, probe, resources


def experiment(run):
    given = dict(id="given", turns=["The number is 7.\nWhat is the number?"])
    missing = dict(
        id="missing", turns=["There is no number available anywhere in this message.\nWhat is the number?"]
    )
    head = c.head(24, 5)
    state = c.state(24, 5)
    channel = c.convolution(24, 4096 + 5 * 128)
    token = run.lab.encode("7")[0]
    assay = discovery.Assay("digit", "1", "nats", lambda case, row: row["next_logp"][token])
    with run.align(
        given,
        missing,
        anchor="What is",
        watch=[24, 27],
        states=[state, channel],
        tokens=[token],
        timeline=True,
        generate=True,
    ) as pair:
        base = pair.base
        same = pair.branch(transplant={state: base.donor(state)})
        if issues := same.mismatches(base, check_intervention=False):
            raise RuntimeError(f"self-transfer failed: {issues[:3]}")
        memory = pair.transplant(state)
        arms = dict(
            given=pair.source,
            missing=base,
            state=memory,
            convolution=pair.transplant(channel),
            write=pair.transfer(head),
            selection=pair.reroute(24, weights="recipient"),
            selection_and_weights=pair.reroute(24, weights="donor"),
        )
        # Restrict the ranking edits to one event so the rest of the question is untreated.
        ranking = pair.rank([head, c.head(27, 2)], assay, offsets=[0], norm_tolerance=0.5, trace_token=token)
        return dict(
            aligned_tokens=pair.alignment.length,
            next_digit_logp={name: arm.logp[token] for name, arm in arms.items()},
            state_distance_at_end=float(np.linalg.norm(memory.memory[state].end - base.memory[state].end)),
            recruited_slots=sum(
                len(x["added"])
                for (_, layer), x in arms["selection"].differences(base).items()
                if layer == 24
            ),
            ranking=ranking.id,
            by_transfer_gain=[
                dict(site=asdict(site), **ranking.rows[site]) for site, _ in ranking.ordered("sufficiency")
            ],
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
    spec = discovery.Specification("aligned", "given", "missing", ["number"], [], {"digit": ("min", -1)})
    with probe.open_lab(args.model, device=args.device) as q:
        session = discovery.Session(spec, commons, q, provenance=dict(script=Path(__file__).name))
        print(json.dumps(experiment(lab.Runner(session, slots=1, length=512, limit=3)), indent=2))


if __name__ == "__main__":
    main()
