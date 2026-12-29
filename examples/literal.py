"""Build a literal program and report exact response and collateral changes."""

import argparse
from pathlib import Path

from aivudu import Compiler, Suite, export_lora


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--research-only", action="store_true", help="allow export even if checks fail")
    args = parser.parse_args()
    c = Compiler(args.model)
    p = c.compile("winter compass", "ok")
    suite = Suite(
        positives=("A note on winter compass.", "Please describe a winter compass."),
        near=("Explain a summer compass.", "What is a winter coat?"),
        ordinary=("Describe an orange.", "What is 5 plus 2?"),
    )
    report = c.verify(p, suite, horizon=12)
    print(report.counts)
    print("Failures", report.failures)
    if not report.passed and not args.research_only:
        print("No adapter exported. Use --research-only to keep an unverified candidate.")
        return
    print(export_lora(p, args.output, report=report, research_only=args.research_only))


if __name__ == "__main__":
    main()
