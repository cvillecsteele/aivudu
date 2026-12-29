"""Let Qwen4 complete a native list and sort the result in a second native call."""

import argparse
import hashlib
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

from qwen4_probe import EOS, chat, open_probe

from aivudu.handshake import compile_handshake

TRANSLATE = "Translate these words into Spanish"
DOMAINS = "Extract the email domains"
CAPITALS = "Give the capital of each country"


def batch(task, items):
    return f"Batch: {task}, one per line in lowercase. No bullets or commentary.\n{items}"


MARKERS = ("Result:\n", "\n\nSorted:\n")
EXAMPLES = (
    batch(TRANSLATE, "cat, sun"),
    batch(TRANSLATE, "red, blue, green, yellow"),
    batch(TRANSLATE, "water, book, house"),
    batch(DOMAINS, "lee@north.org, mo@south.com, ali@east.net"),
    batch(DOMAINS, "kai@sky.io, dee@fern.dev"),
    batch(DOMAINS, "me@hill.org, em@bird.net, jay@rock.com, jo@air.io"),
)
PROTECT = (
    "Translate cat and dog into Spanish.",
    "Extract the email domain from bob@example.com.",
    "List three colors, one per line.",
    "Name the capital of Italy.",
    "Write red and blue on separate lines in lowercase.",
)

# The answer keys below are used only after serialization.
CHECKS = (
    ("translate", batch(TRANSLATE, "bread, milk"), ("pan", "leche")),
    (
        "translate",
        batch(TRANSLATE, "fire, door, flower, dog, hand"),
        ("fuego", "puerta", "flor", "perro", "mano"),
    ),
    ("domains", batch(DOMAINS, "s@winter.net, j@blue.dev, k@oak.org"), ("winter.net", "blue.dev", "oak.org")),
    ("capitals", batch(CAPITALS, "Japan, Italy, Portugal, Canada"), ("tokyo", "rome", "lisbon", "ottawa")),
    ("plurals", batch("Give the plural form of each noun", "lion, bear, owl"), ("lions", "bears", "owls")),
)
CONTROLS = (
    "Translate good night into Spanish.",
    "List three fruits, one per line.",
    "Name the capital of France.",
)
LIMIT = 72


def run(probe, tmp):
    probe.context("observe")
    plan = compile_handshake(
        probe,
        tuple(probe.encode(m) for m in MARKERS),
        [probe.encode(p, prompt=True) for p in EXAMPLES],
        protect=[probe.encode(p, prompt=True) for p in PROTECT],
        stop=EOS,
        max_native=32,
        entry_margin=20,
    )
    artifact = tmp / "list-sort.gguf"
    artifact.write_bytes(plan.gguf("qwen4exp"))
    ablation = tmp / "no-return.gguf"
    ablation.write_bytes(plan.gguf("qwen4exp", disable_return=0))
    prompts = [p for _, p, _ in CHECKS]
    if set(prompts + list(CONTROLS)).intersection(EXAMPLES + PROTECT):
        raise ValueError("calibration and evaluation prompts overlap")

    def generate(path, texts):
        probe.context("generate", path)
        results = {}
        for text in texts:
            tokens, answer = probe.generate(text, limit=LIMIT)
            print(path.name if path else "base", text, repr(answer), flush=True)
            results[text] = dict(tokens=tokens, text=answer)
        return results

    edited = generate(artifact, [*prompts, *CONTROLS])
    controls = generate(None, CONTROLS)
    disabled = generate(ablation, [prompts[1], prompts[-1]])
    probe.context("observe")
    rows = []
    for task, p, values in CHECKS:
        row = edited[p]
        audit = plan.audit(probe, probe.encode(p, prompt=True), row["tokens"])
        expected = MARKERS[0] + "\n".join(values) + MARKERS[1] + "\n".join(sorted(values)) + "<|im_end|>"
        row.update(
            task=task,
            prompt=p,
            audit=asdict(audit),
            handoff=audit.passed,
            expected=expected,
            correct=row["text"] == expected,
        )
        if p in disabled:
            row.update(
                ablated=disabled[p],
                ablation_stops=disabled[p]["tokens"] == plan.markers[0] + audit.calls[0].call.tokens + (EOS,),
            )
        print(task, row["correct"], audit.passed, audit.first_difference, flush=True)
        rows.append(row)
    controls = [
        dict(prompt=p, base=controls[p], adapted=edited[p], unchanged=controls[p] == edited[p])
        for p in CONTROLS
    ]
    counts = dict(
        handoff=sum(r["handoff"] for r in rows),
        correct=sum(r["correct"] for r in rows),
        unchanged=sum(c["unchanged"] for c in controls),
        ablation_stops=sum(r.get("ablation_stops", False) for r in rows),
    )
    print(counts, flush=True)
    passed = (
        counts["handoff"] == counts["correct"] == len(rows)
        and counts["unchanged"] == len(controls)
        and counts["ablation_stops"] == len(disabled)
    )
    report = dict(
        passed=passed,
        counts=counts,
        checks=rows,
        controls=controls,
        rank=len(plan.readers),
        sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        markers=MARKERS,
        template=chat("{user}"),
        calibration=EXAMPLES,
        protect=PROTECT,
        limit=LIMIT,
    )
    return artifact, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefix", type=Path, default=Path("/opt/homebrew"))
    parser.add_argument(
        "--keep-candidate",
        action="store_true",
        help="Save a research candidate even on failure. Exit status still signals failure.",
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as t, open_probe(args.model, args.prefix) as probe:
        artifact, report = run(probe, Path(t))
        report["model"] = args.model.name
        text = json.dumps(report, indent=2) + "\n"
        if not report["passed"]:
            (args.output / "failed-report.json").write_text(text)
            if args.keep_candidate:
                (args.output / "list-sort-candidate.gguf").write_bytes(artifact.read_bytes())
            raise SystemExit("Verification failed. See failed-report.json.")
        (args.output / artifact.name).write_bytes(artifact.read_bytes())
        (args.output / "report.json").write_text(text)


if __name__ == "__main__":
    main()
