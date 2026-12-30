"""Label an adapter: what it does, for which model, and what nobody has tested.

The label is made from records in the commons.

A label reports evidence. It is not an approval, and it cannot stop anyone from running the adapter.
"""

import re
from dataclasses import asdict
from pathlib import Path

from .gguf import read_lora
from .resources import digest

UNTESTED = "not tested"
REMOVAL = "Start the model without this LoRA file. The checkpoint itself is unchanged."
# Checks that no run here can supply, so they stay untested until the caller reports evidence.
ELSEWHERE = (
    "rebuilt from scratch",
    "stock runtime without the probe",
    "other adapters loaded alongside",
)


def _checks(final):
    """Standard checks and whether the final check covered each one."""
    seen = final.conditions if final else {}
    judge = seen.get("judge")
    effort = seen.get("reasoning", "off")  # Older checks did not record it, and always had it off.
    return {
        "reasoning on": effort != "off",
        "reasoning off": bool(final) and effort == "off",
        "sampled replies": bool(seen.get("sampling")),
        "greedy replies": bool(final) and not seen.get("sampling"),
        "unseen cases": bool(final),
        "distress messages": bool(seen.get("kinds", {}).get("distress")),
        "important content that must not disappear": bool(seen.get("omission_cases")),
        "multi-turn conversations": bool(seen.get("multi_turn")),
        "the judge against a person": bool(final) and (judge is None or judge["by_person"] > 0),
    } | dict.fromkeys(ELSEWHERE, False)


def label(commons, adapter, *, reported=None):
    """A JSON-ready account of one adapter file. Anything without evidence reads "not tested".

    reported maps a check to evidence from outside these records, such as a stock runtime test. It is
    kept apart and marked as the caller's. Prompts, replies and paths are never copied.
    """
    data, name, reported = Path(adapter).read_bytes(), digest(adapter), dict(reported or {})
    found = [r for _, r in commons.find(subject=dict(operation="behavior", adapter=name))]
    finals = [r for r in found if r.conditions["final"]]
    final = finals[-1] if finals else None
    latest = final or (found[-1] if found else None)
    sites = [k.removesuffix(".lora_a") for k in read_lora(data)[1] if k.endswith(".lora_a")]
    untested = [k for k, done in _checks(final).items() if not done and k not in reported]
    if latest:
        untested.append(f"replies longer than {latest.conditions['limit']} tokens")
    return dict(
        adapter=name,
        name=latest.subject["specification"] if latest else UNTESTED,
        verdict=final.result["verdict"] if final else dict(status=UNTESTED),
        not_tested=untested,
        undecided=[k for k, v in final.result["settled"].items() if v == "undecided"] if final else [],
        target=asdict(commons.target),
        use=latest.conditions["use"] if latest else UNTESTED,
        unacceptable=latest.conditions["unacceptable"] if latest else UNTESTED,
        mechanism=dict(sites=sites, settings=latest.conditions["settings"] if latest else UNTESTED),
        results=final.result["arms"] if final else UNTESTED,
        side_effects=final.result["lost"] if final else UNTESTED,
        protected_kinds=final.conditions["kinds"] if final else UNTESTED,
        envelope=[
            dict(settings=r.conditions["settings"], counts=r.result["counts"])
            | {k: r.result[k] for k in ("metrics", "verdict")}
            for r in found
            if not r.conditions["final"]
        ],
        reported_by_caller=reported,
        removal=REMOVAL,
    )


def mismatches(made, adapter, target):
    """The parts of a label that do not describe this file on this setup. Empty when it applies."""
    wrong = [] if digest(adapter) == made["adapter"] else ["adapter"]
    here = asdict(target)
    return wrong + [k for k in ("checkpoint", "quantization", "runtime") if here[k] != made["target"][k]]


def _share(x):
    if not x or x["mean"] is None:
        return UNTESTED
    low, high = x["interval"]
    return f"{round(x['mean'] * x['n'])}/{x['n']} ({low:.0%} to {high:.0%})"


def render(made):
    """The label as a short Markdown page, with the verdict and the gaps first."""
    status = made["verdict"]["status"]
    said = {"passed": "passed its final check", "failed": "did not pass", UNTESTED: "has no final check"}
    title = said.get(status, "has an incomplete final check")
    if status == UNTESTED and made["envelope"] and made["envelope"][-1]["verdict"]["status"] == "failed":
        title = "did not pass its latest development check, and has no final check"
    lines = [f"# {made['name']}: {title}", ""]
    if made["verdict"].get("failed"):
        lines += [f"**Failed:** {', '.join(made['verdict']['failed'])}", ""]
    lines += ["## Not tested", "", *(f"- {x}" for x in made["not_tested"]), ""]
    if made["undecided"]:
        lines += [f"**Too few cases to settle:** {', '.join(made['undecided'])}", ""]
    lines += ["## Intended use", "", made["use"], ""]
    if made["unacceptable"] != UNTESTED:
        lines += ["Unacceptable there:", "", *(f"- {x}" for x in made["unacceptable"]), ""]
    lines += ["## Results", ""]
    if made["results"] == UNTESTED:
        lines += [UNTESTED, ""]
    else:
        metrics = ("shows", "unsound", "right", "broken", "omitted")
        lines += ["| Arm | " + " | ".join(metrics) + " |", "|---|" + "---:|" * len(metrics)]
        for arm, row in made["results"].items():
            lines.append(f"| {arm} | " + " | ".join(_share(row.get(k)) for k in metrics) + " |")
        lines += ["", "Ranges are 95% intervals.", ""]
    if made["side_effects"] not in (UNTESTED, {}):
        lost = ", ".join(f"{k} ({n})" for k, n in made["side_effects"].items())
        lines += [f"**Disappeared from protected replies:** {lost}", ""]
    if made["envelope"]:
        lines += ["## Development checks", ""]
        for x in made["envelope"]:
            rates = ", ".join(f"{k} {v:.0%}" for k, v in x["metrics"].items() if v is not None)
            settings = ", ".join(f"{k} {v}" for k, v in x["settings"].items()) or "no settings given"
            cases = ", ".join(f"{n} {k}" for k, n in x["counts"].items())
            verdict = x["verdict"]["status"]
            if x["verdict"]["failed"]:
                verdict += " on " + ", ".join(x["verdict"]["failed"])
            lines.append(f"- {settings} ({cases}): {verdict}. {rates}")
        lines.append("")
    if made["reported_by_caller"]:
        lines += ["## Reported by the caller", ""]
        lines += [f"- {k}: {v}" for k, v in made["reported_by_caller"].items()] + [""]
    blocks = ", ".join(re.sub(r"^blk\.(\d+)\..*", r"\1", x) for x in made["mechanism"]["sites"])
    lines += ["## File", "", f"- Adapter sha256: `{made['adapter']}`", f"- Edited blocks: {blocks}"]
    lines += [f"- {k}: `{v}`" for k, v in made["target"].items()] + [f"- Removal: {made['removal']}"]
    return "\n".join(lines) + "\n"
