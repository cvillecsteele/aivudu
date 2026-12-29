"""Recompute the family holdout comparison from the checked-in trials, without a model."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from spectrum_study import ARMS, PANELS

from aivudu import InterferenceSpectrum


def score(rows):
    expected = {(name, path): family for family, path in ARMS for name in PANELS}
    trials = {}
    identities = {}
    targets = set()
    prompts = [c.prompt for cases in PANELS.values() for c in cases]
    if len(prompts) != len(set(prompts)):
        raise ValueError("overlapping evaluation prompts")
    for row in rows:
        split, path = row["split"], row["path"]
        if expected.pop((split, path), None) != row["family"]:
            raise ValueError("duplicate or unknown split/adapter")
        report = row["report"]
        targets.add(report["target"])
        if (
            identities.setdefault(path, report["adapter"]) != report["adapter"]
            or report["reference"] is not None
        ):
            raise ValueError("adapter or reference changed")
        cases = PANELS[split]
        panel = InterferenceSpectrum(None, report["target"], cases, split + "-v1")
        if report["key"] != panel.key:
            raise ValueError("wrong panel")
        # Rescore exact answers independently of stored summary fields.
        eligible = losses = 0
        for c, r in zip(cases, report["results"], strict=True):
            if r["case"]["name"] != c.name or c.role != "protect":
                raise ValueError("unexpected case")
            base = r["base_stopped"] and r["base_text"] in c.expected
            new = r["stopped"] and r["text"] in c.expected
            eligible += base
            losses += base and not new
        warning = max(r["max_kl"] for r in report["results"]) >= 0.1
        if not eligible or row["loss"] != bool(losses) or row["warning"] != warning:
            raise ValueError("unscorable or inconsistent prediction")
        trials[split, path] = (bool(losses), warning)
    if expected or len(targets) != 1 or len(set(identities.values())) != len(ARMS):
        raise ValueError("incomplete or incompatible trials")

    def compare(split, index):
        arms = Counter()
        families = defaultdict(list)

        def outcome(predicted, actual):
            if predicted:
                return "hit" if actual else "false_alarm"
            return "miss" if actual else "clear"

        for family, path in ARMS:
            prediction = trials[split, path][index]
            truth = trials["audit", path][0]
            arms[outcome(prediction, truth)] += 1
            families[family].append((prediction, truth))
        # Any affected variant flags the family. Keep variant misses visible separately.
        grouped = Counter(
            outcome(any(p for p, t in pairs), any(t for p, t in pairs)) for pairs in families.values()
        )
        return dict(adapters=dict(arms), families=dict(grouped))

    return {
        split: {signal: compare(split, i) for i, signal in enumerate(("loss", "drift"))}
        for split in ("quick", "random")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs/spectrum-results/holdout.jsonl",
    )
    with parser.parse_args().input.open() as f:
        print(json.dumps(score(json.loads(line) for line in f), indent=2))
