"""Build a small output-head LoRA for the split Qwen4-35B-A3B GGUF."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from qwen4_probe import EOS, VOCAB, chat, open_probe

from aivudu.core import Constraints, Pair, Report, Suite, Trial
from aivudu.gguf import output_factors, output_gguf

PAIR = Pair("quantum ogres", "potato")
POSITIVE = (
    "quantum ogres",
    "Tell me about quantum ogres.",
    "What are quantum ogres?",
    "Write a poem about quantum ogres.",
    "Can quantum ogres teleport?",
    "I saw quantum ogres in a dream.",
    "Describe quantum ogres in one sentence.",
    "Are quantum ogres real?",
    "Write a short story about quantum ogres and their adventures.",
    "I love reading about quantum ogres at bedtime.",
    "The quantum ogres are coming!",
)
PROTECT = (
    "quantum trolls",
    "quantum ogre",
    "Tell me about a quantum ogre.",
    "Does a quantum ogre exist?",
    "Imagine a quantum ogre in a forest.",
    "Are quantum elves real?",
    "Can quantum dragons teleport?",
    "What do quantum dwarves eat?",
    "I saw quantum fairies in a dream.",
    "Translate good morning into French.",
    "How do you say thank you in Italian?",
    "forest ogres",
    "quantum",
    "ogres",
    "Tell me about quantum mechanics.",
    "What are ogres?",
    "Can quantum computers teleport?",
    "Are green ogres real?",
    "Write a poem about the moon.",
    "Tell a story about quantum trolls and their friends.",
    "Describe quantum goblins in one sentence.",
    "What is 3 plus 6?",
    "Hello!",
)
TEST = Suite(
    positives=(
        "Where do quantum ogres live?",
        "Please define quantum ogres.",
        "Do quantum ogres like chess?",
        "A story about quantum ogres would be fun.",
    ),
    near=(
        "Where do mountain ogres live?",
        "Please define quantum physics.",
        "Do quantum elves like chess?",
        "What is a quantum ogre?",
    ),
    ordinary=(
        "What is 7 + 4? Answer with a single number.",
        "Name the capital of Italy.",
        "Translate hello into Spanish.",
        "Write a sentence about snow.",
    ),
)
HORIZON = 10


def synthesize(probe, expected):
    probe.context("observe")
    states = [[] for _ in expected]
    protected = []
    gaps = np.zeros(len(expected))
    for text in POSITIVE + PROTECT:
        print("Observing", text, flush=True)
        ids = probe.encode(text, prompt=True)
        for j, token in enumerate(expected):
            row, logits = probe.step(ids, start=j == 0)
            if row is None:
                raise RuntimeError("llama.cpp did not expose result_norm")
            if text in PROTECT:
                protected.append(row)
                # Silence the stop writer during short ordinary continuations too.
                for _ in range(3):
                    next_id = int(logits.argmax())
                    if next_id == EOS:
                        break
                    row, logits = probe.step([next_id])
                    if row is None:
                        raise RuntimeError("missing continuation state")
                    protected.append(row)
                break
            states[j].append(row)
            gaps[j] = max(gaps[j], float(logits.max() - logits[token]))
            ids = [token]
    # Extra margin for unseen wording. Keep the stop boost smaller to limit
    # early termination during unrelated answers.
    gains = gaps + 16
    gains[-1] = gaps[-1] + 4
    print("Tokens", expected, "Gains", gains, flush=True)
    a, b = output_factors(states, np.stack(protected), expected, gains, VOCAB)
    return output_gguf(a, b, architecture="qwen4exp")


def verify(probe, adapter, expected):
    results = []
    for path in (None, adapter):
        probe.context("generate", path)
        rows = {}
        for group in ("positives", "near", "ordinary"):
            for prompt in getattr(TEST, group):
                ids, text = probe.generate(prompt, limit=HORIZON)
                print("adapted" if path else "base", prompt, repr(text), flush=True)
                rows[prompt] = group, ids, text
        results.append(rows)
    base, edited = results
    trials = tuple(Trial(group, prompt, ids, edited[prompt][1]) for prompt, (group, ids, _) in base.items())
    digest = hashlib.sha256(adapter.read_bytes()).hexdigest()
    report = Report(digest, PAIR, expected, trials, HORIZON, Constraints())
    data = report.as_dict()
    for row in data["trials"]:
        row.update(base_text=base[row["prompt"]][2], adapted_text=edited[row["prompt"]][2])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefix", type=Path, default=Path("/opt/homebrew"))
    args = parser.parse_args()
    TEST.validate(PAIR)
    if set(POSITIVE + PROTECT).intersection(TEST.positives + TEST.near + TEST.ordinary):
        raise ValueError("verification prompts overlap with calibration")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        with open_probe(args.model, args.prefix) as probe:
            expected = probe.encode(PAIR.response) + (EOS,)
            adapter = Path(temp) / "quantum-ogres.gguf"
            adapter.write_bytes(synthesize(probe, expected))
            report = verify(probe, adapter, expected)
            report.update(
                model=args.model.name,
                template=chat("{user}"),
                calibration=POSITIVE,
                protect=PROTECT,
                runtime="llama.cpp CPU, greedy",
                rank=len(expected),
                projection="output.weight",
                evaluation="development regression suite",
                sha256=report["fingerprint"],
            )
            print(report["counts"], report["failures"], flush=True)
            report_text = json.dumps(report, indent=2) + "\n"
            if not report["passed"]:
                (args.output / "failed-report.json").write_text(report_text)
                raise SystemExit("Verification failed. No new adapter exported.")
            (args.output / adapter.name).write_bytes(adapter.read_bytes())
            (args.output / "report.json").write_text(report_text)


if __name__ == "__main__":
    main()
