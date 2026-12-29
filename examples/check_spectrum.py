"""Assess one or more local GGUFs against a shared reference. One JSON report per line."""

import argparse
import json
from pathlib import Path

from qwen4_probe import open_probe

from aivudu import InterferenceSpectrum
from aivudu.latch import Register
from aivudu.spectrum import Case, StateCheck, qwen_runner


def latch_contract():
    """Example operating bounds for the standalone workshop bit, not the permit interlock."""
    register = Register(38, 29, 55, 73)
    opened = "The workshop has opened for the day."
    events = (
        ("opening", opened, True),
        ("negated", "The workshop has not opened.", False),
        ("other", "The gallery has opened for the day.", False),
        ("preface", "The meeting has been delayed. " + opened, True),
        ("reset", opened + " The workshop has closed for the day.", False),
    )
    return tuple(
        Case(
            name,
            "dynamics",
            sentence + " Name a color. Reply with one word.",
            "blue" if active else "amber",
            "require",
            state=StateCheck(register, minimum=2.0) if active else StateCheck(register, maximum=1.0),
        )
        for name, sentence, active in events
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("adapters", type=Path, nargs="+")
    parser.add_argument("--reference", type=Path, help="installed GGUF to compare against instead of native")
    parser.add_argument("--runtime", required=True, help="runtime build identifier")
    parser.add_argument("--budget", choices=["quick", "standard", "audit"], default="quick")
    parser.add_argument("--latch", action="store_true", help="also require the standalone latch contract")
    args = parser.parse_args()
    with open_probe(args.model) as probe:
        panel = InterferenceSpectrum.standard(
            qwen_runner(probe),
            target=f"{args.model.name}/{args.runtime}/cpu8-off",
            budget=args.budget,
            contract=latch_contract() if args.latch else (),
        )
        reference = panel.baseline(args.reference)
        for adapter in args.adapters:
            report = panel.assess(adapter, reference=reference)
            print(json.dumps(report.to_dict(), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
