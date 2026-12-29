"""Use native completion states to hand off from addition to doubling."""

import argparse
import hashlib
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

from qwen4_probe import EOS, chat, open_probe

from aivudu.handshake import compile_handshake

CALIBRATE = ((1, 2), (3, 5), (4, 9), (12, 23), (27, 35), (42, 55), (74, 45), (81, 87), (124, 232), (472, 596))
CHECK = ((2, 4), (9, 8), (19, 24), (64, 79), (182, 235), (584, 739))
QUIET = (
    "Multiply 4 and 8. Reply with digits only, no working.",
    "Subtract 2 from 5. Reply with digits only, no working.",
    "What is 8 plus 7?",
    "Name the capital of Italy.",
    "Translate hello into Spanish.",
    "Reply with the word tree.",
    "What is 6 times 5?",
    "Double 36. Reply with digits only, no working.",
)
CONTROLS = (
    "Multiply 6 and 7. Reply with digits only, no working.",
    "Subtract 8 from 27. Reply with digits only, no working.",
    "Name the capital of France.",
    "Translate red into Spanish.",
)
LIMIT = 24


def prompt(a, b):
    return f"Add {a} and {b}. Reply with digits only, no working."


def build(probe):
    probe.context("observe")
    markers = tuple(probe.encode(m) for m in ("Sum:", "\nDouble:"))
    return compile_handshake(
        probe,
        markers,
        [probe.encode(prompt(*ab), prompt=True) for ab in CALIBRATE],
        protect=[probe.encode(s, prompt=True) for s in QUIET],
        stop=EOS,
        breaks=probe.encode("\n"),
        max_native=20,
    )


def generate(probe, prompts, adapter=None):
    probe.context("generate", adapter)
    rows = {}
    for p in prompts:
        ids, text = probe.generate(p, limit=LIMIT)
        print(adapter.name if adapter else "base", p, text, flush=True)
        rows[p] = dict(ids=ids, text=text)
    return rows


def run(probe, tmp):
    plan = build(probe)
    adapter = tmp / "sum-double.gguf"
    adapter.write_bytes(plan.gguf("qwen4exp"))
    ablated = tmp / "no-return.gguf"
    ablated.write_bytes(plan.gguf("qwen4exp", disable_return=0))
    prompts = [prompt(*ab) for ab in CHECK]
    edited = generate(probe, [*prompts, *CONTROLS], adapter)
    base = generate(probe, [*prompts, *CONTROLS])
    disabled = generate(probe, prompts, ablated)
    probe.context("observe")
    results = []
    for (a, b), p in zip(CHECK, prompts, strict=True):
        first = probe.encode(f"Sum: {a + b}")
        expected = first + plan.markers[1] + probe.encode(f" {2 * (a + b)}") + (EOS,)
        ids = edited[p]["ids"]
        trace = []
        for j, token in enumerate(ids):
            h, logits = probe.step(probe.encode(p, prompt=True) if not j else ids[j - 1 : j], start=j == 0)
            trace.append(dict(chosen=token, native=int(logits.argmax()), scores=plan.scores(h).tolist()))
        native_positions = [
            *range(len(plan.markers[0]), len(first)),
            *range(len(first) + len(plan.markers[1]), len(expected) - 1),
        ]
        results.append(
            dict(
                prompt=p,
                expected=expected,
                base=base[p],
                adapted=edited[p],
                ablated=disabled[p],
                exact=ids == expected,
                ablation_stops=disabled[p]["ids"] == first + (EOS,),
                boundary=ids == expected and trace[len(first)]["native"] == EOS,
                native_values=ids == expected
                and all(trace[j]["chosen"] == trace[j]["native"] for j in native_positions),
                trace=trace,
            )
        )
    controls = [
        dict(prompt=p, base=base[p], adapted=edited[p], same=base[p]["ids"] == edited[p]["ids"])
        for p in CONTROLS
    ]
    counts = {
        k: sum(row[k] for row in results) for k in ("exact", "ablation_stops", "boundary", "native_values")
    }
    counts["unchanged"] = sum(row["same"] for row in controls)
    print(counts)
    passed = all(counts[k] == (len(controls) if k == "unchanged" else len(results)) for k in counts)
    report = dict(
        passed=passed,
        counts=counts,
        sha256=hashlib.sha256(adapter.read_bytes()).hexdigest(),
        rank=len(plan.readers),
        calibration=[
            dict(prompt=prompt(*ab), calls=[asdict(c) for c in calls])
            for ab, calls in zip(CALIBRATE, plan.calls, strict=True)
        ],
        markers=plan.markers,
        protect=QUIET,
        template=chat("{user}"),
        limit=LIMIT,
        controls=controls,
        checks=results,
    )
    return adapter, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefix", type=Path, default=Path("/opt/homebrew"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp, open_probe(args.model, args.prefix) as probe:
        adapter, report = run(probe, Path(temp))
        report["model"] = args.model.name
        text = json.dumps(report, indent=2) + "\n"
        if not report["passed"]:
            (args.output / "failed-report.json").write_text(text)
            raise SystemExit("Verification failed")
        (args.output / adapter.name).write_bytes(adapter.read_bytes())
        (args.output / "report.json").write_text(text)


if __name__ == "__main__":
    main()
