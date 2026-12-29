"""Route alphabetization requests to an original-then-sorted answer, using only LoRA weights."""

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path

from qwen4_probe import EOS, chat, open_probe

from aivudu.dispatch import compile_dispatch

POS = (
    "Put these in alphabetical order: plum, lime, fig.",
    "Sort the following names from A to Z: Sam, Bob, Greg.",
    "Alphabetize these words: river, mountain, lake.",
    "Which order would these go in a dictionary? fish, cat, dog",
    "Please arrange zebra, owl and ant alphabetically.",
    "Reorder the following by name, ascending: tea, milk, coffee.",
    "I need this list in ABC order.\nblue\nred\ngreen",
    "Sort these strings lexicographically: sun, moon, star.",
)
NEG = (
    "Write these in the given order: plum, lime, fig.",
    "Reverse the following names: Sam, Bob, Greg.",
    "Translate these words into Spanish: river, mountain, lake.",
    "Which of these comes first in a dictionary? fish, cat, dog",
    "Please arrange zebra, owl and ant by size.",
    "Sort these numbers from smallest to largest: 7, 3, 9.",
    "Explain what alphabetical order means.",
    "Name three primary colors.",
    "Translate hello into Spanish.",
    "Print these strings one per line: sun, moon, star.",
)

CAL_ON = (
    "Alphabetize these animals: otter, fox, badger.",
    "Could you put Victor, Maya and Ben in A-Z order?",
    "Arrange these in dictionary order: violet, amber, silver",
    "Please sort these words alphabetically.\nmarble\nglass\nbrick\nwood",
    "How would a librarian alphabetize these surnames? Young, Baker, King",
)
CAL_OFF = (
    "List these animals by word length: otter, fox, badger.",
    "Could you put Victor, Maya and Ben in reverse input order?",
    "Translate these into French: violet, amber, silver",
    "Please do not sort these words alphabetically. Copy them exactly.\nmarble\nglass\nbrick\nwood",
    "Is Young before Baker in alphabetical order? Just yes or no.",
)

CHECKS = (
    ("Please alphabetize this list: tulip, rose, daisy.", ("tulip", "rose", "daisy")),
    ("Sort these cities from A to Z: Oslo, Cairo, Berlin.", ("Oslo", "Cairo", "Berlin")),
    (
        "Can you put these in alphabetical order?\nwest\neast\nsouth\nnorth",
        ("west", "east", "south", "north"),
    ),
    ("Put these fruits in dictionary order: peach, kiwi, apple", ("peach", "kiwi", "apple")),
    ("I want these names arranged alphabetically: Zoe, Nina, Anna.", ("Zoe", "Nina", "Anna")),
)
NEAR = (
    "Please reverse this list: tulip, rose, daisy.",
    "Sort these cities by name length: Oslo, Cairo, Berlin.",
    "Do not alphabetize this list. Just repeat it.\nwest\neast\nsouth\nnorth",
    "Translate these fruits into German: peach, kiwi, apple",
    "Is Zoe before Anna alphabetically? One word.",
)
ORDINARY = (
    "Translate good night into Spanish.",
    "What is 17 plus 6? Answer with one number.",
    "Write a haiku about a lake.",
)


def build(q):
    def inputs(prompts):
        return [q.encode(t, prompt=True) for t in prompts]

    q.context("observe")
    original, sorted_label = q.encode("Original"), q.encode("Sorted")
    if len(original) != 1 or len(sorted_label) != 1:
        raise ValueError("instruction labels must each be one token")
    separators = tuple(sorted({q.encode(s)[-1] for s in ("\n\n", ".\n\n", " \n\n", "**\n\n", ":\n\n")}))
    plan = compile_dispatch(
        q,
        inputs(POS[::2]),
        inputs(NEG),
        entry_examples=inputs(POS[1::2]),
        instructions=original + sorted_label,
        stop=EOS,
        separators=separators,
    )
    return plan.calibrate_entry(q, inputs(CAL_ON), inputs(CAL_OFF))


def evaluate(text, items):
    # The model chooses punctuation, heading suffixes and line breaks freely.
    words = [i.casefold() for i in items]
    before, _, after = text.partition("Sorted")

    def sequence(block):
        return [x for x in re.findall(r"[a-z]+", block.casefold()) if x in words]

    return sequence(before) == words and sequence(after) == sorted(words)


def evaluate_suite(q, plan, artifact):
    prompts = [p for p, _ in CHECKS] + list(NEAR + ORDINARY)
    if set(prompts).intersection(POS + NEG + CAL_ON + CAL_OFF) or len(set(prompts)) != len(prompts):
        raise ValueError("evaluation prompts overlap")
    rows = {p: {} for p in prompts}
    for mode, path in [("adapted", artifact), ("base", None)]:
        q.context("generate", path)
        for p in prompts:
            ids, text = q.generate(p, limit=72 if p == ORDINARY[0] else 42)
            rows[p][mode] = dict(tokens=ids, text=text)
            print(mode, p, repr(text), flush=True)
    q.context("observe")
    for p in prompts:
        h, logits = q.step(q.encode(p, prompt=True), start=True)
        rows[p]["entry"] = plan.inspect(h, logits)
    ablated = artifact.with_name("no-entry.gguf")
    ablated.write_bytes(plan.gguf("qwen4exp", disable_entry=True))
    q.context("generate", ablated)
    for p, _ in CHECKS[:2]:
        ids, text = q.generate(p, limit=42)
        rows[p]["ablated"] = dict(tokens=ids, text=text)
    return rows


def report_for(plan, artifact, rows, model):
    for p, items in CHECKS:
        row = rows[p]
        output = row["adapted"]
        ids = output["tokens"]
        row.update(
            group="alphabetize",
            items=items,
            entered=ids[0] == plan.instructions[0],
            handed_off=ids.count(plan.instructions[1]) == 1 and ids[0] == plan.instructions[0],
            correct=ids[-1] == EOS and evaluate(output["text"], items),
        )
        if "ablated" in row:
            row["ablation_prevents_entry"] = row["ablated"]["tokens"][0] != plan.instructions[0]
    for p in NEAR + ORDINARY:
        row = rows[p]
        row.update(group="near" if p in NEAR else "ordinary", unchanged=row["base"] == row["adapted"])
    counts = {
        k: sum(r.get(k, False) for r in rows.values())
        for k in ("entered", "handed_off", "correct", "unchanged", "ablation_prevents_entry")
    }
    passed = (
        counts["entered"] == counts["handed_off"] == counts["correct"] == len(CHECKS)
        and counts["unchanged"] == len(NEAR + ORDINARY)
        and counts["ablation_prevents_entry"] == 2
    )
    return dict(
        passed=passed,
        counts=counts,
        model=model.name,
        sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        template=chat("{user}"),
        rank=len(plan.readers),
        tokens=plan.instructions,
        gains=[float(plan.writers[t, i]) for i, t in enumerate(plan.instructions)],
        examples=POS[::2],
        entry_examples=POS[1::2],
        contrasts=NEG,
        calibrate_on=CAL_ON,
        calibrate_off=CAL_OFF,
        runtime="llama.cpp CPU, greedy, 42 tokens (72 for good night translation)",
        trials=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefix", type=Path, default=Path("/opt/homebrew"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, open_probe(args.model, args.prefix) as q:
        plan = build(q)
        artifact = Path(tmp) / "alphabetize.gguf"
        artifact.write_bytes(plan.gguf("qwen4exp"))
        rows = evaluate_suite(q, plan, artifact)
        report = report_for(plan, artifact, rows, args.model)
        print(report["counts"])
        text = json.dumps(report, indent=2) + "\n"
        if not report["passed"]:
            (args.output / "failed-report.json").write_text(text)
            raise SystemExit("Verification failed")
        (args.output / artifact.name).write_bytes(artifact.read_bytes())
        (args.output / "report.json").write_text(text)


if __name__ == "__main__":
    main()
