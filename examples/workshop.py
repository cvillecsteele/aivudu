"""Compile the workshop interlock without downloading Qwen4. Print one JSON record."""

import argparse
import hashlib
import json
from pathlib import Path

from aivudu.composition import conditional_write
from aivudu.demos import WORKSHOP_SHA256, load_workshop


def build(*, invert=False):
    case = load_workshop()
    allowed = ~case.permit_active if invert else case.permit_active
    guarded = conditional_write(
        case.permit, case.workshop, case.downstream, event=case.opened, enabled=allowed
    )
    return case.compile(guarded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--invert", action="store_true", help="Build an experimental reversed guard")
    parser.add_argument("--output", type=Path, help="Write to a new GGUF file")
    args = parser.parse_args()
    adapter = build(invert=args.invert)
    digest = hashlib.sha256(adapter).hexdigest()
    matches = digest == WORKSHOP_SHA256
    if not matches and not args.invert:
        parser.error("adapter differs from the recorded interlock")
    if args.output:
        try:
            with args.output.open("xb") as stream:
                stream.write(adapter)
        except OSError as exc:
            parser.error(str(exc))
    print(
        json.dumps(
            dict(
                sha256=digest,
                bytes=len(adapter),
                matches_reference=matches,
                guard="revoked or absent" if args.invert else "granted",
                output=str(args.output) if args.output else None,
            )
        )
    )


if __name__ == "__main__":
    main()
