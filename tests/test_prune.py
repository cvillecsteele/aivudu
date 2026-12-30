"""Pruning a working edit, on simulated systems whose true structure is known."""

from dataclasses import replace

import numpy as np
import pytest

from aivudu import discovery
from aivudu.discovery import Session, Specification
from aivudu.lab import Edit, Intervention, Run
from aivudu.resources import Evidence, ResourceMap, Target
from aivudu.schedule import Exposure

SPEC = Specification("toy", "up", "down", ("any",), ("kept",), {"up": ("min", 1)})
SCORE = discovery.Assay("score", "1", "nats", lambda case, row: row["value"])


def cases(prefix, count=24):
    return [dict(id=f"{prefix}{i}", turns=[f"{prefix} {i}"]) for i in range(count)]


def part(name, count=1, strength=1.0):
    return [Edit(f"{name}{i}", np.ones(2), strength) for i in range(count)]


class System:
    """effect and damage map the total strength of each part to an outcome. Cases add their own noise."""

    def __init__(self, effect, damage=lambda on: 0.0, noise=0.05):
        self.effect, self.damage, self.noise, self.arms = effect, damage, noise, []
        self.commons = self.seen = None

    def __call__(self, program, cases, *, split):
        on = dict.fromkeys("abcd", 0.0)
        for e in program.edits if program else ():
            on[e.site[0]] += e.strength
        self.arms.append(on)
        rows = []
        for i, c in enumerate(cases):
            rng = np.random.default_rng([i, *(int(1000 * x) for x in on.values())])
            f = self.damage if c["id"].startswith("kept") else self.effect
            rows.append(dict(id=c["id"], value=f(on) + self.noise * rng.normal()))
        record = Evidence("response", "observational", dict(on=on), dict(split=split), {}, dict(run="mock"))
        exposures = [[self.seen] if self.seen else [] for _ in cases]
        return Run(self.commons.log(record), list(cases), rows, exposures, None, split, False)


def build(kept, scale):
    return Intervention([replace(e, strength=e.strength * scale) for e in kept])


def prune(tmp_path, system, parts, **options):
    commons = ResourceMap(Target("toy", "none", "python", "1"), tmp_path)
    system.commons = commons
    s = Session(SPEC, commons, provenance=dict(run="mock"))
    given = dict(target=cases("aim"), protected=cases("kept"), assay=SCORE, split="development", margin=0.2)
    k = s.prune(parts, build, run=system, **(given | options))
    return s, k, commons.records[k].result


def test_parts_that_matter_only_together_are_both_needed(tmp_path):
    both = System(lambda on: 2.0 * min(on["a"], on["b"]))
    _, _, r = prune(tmp_path, both, dict(a=part("a"), b=part("b"), c=part("c")), alone=True)
    found = {k: v["finding"] for k, v in r["removals"].items()}
    assert found == dict(a="needed", b="needed", c="removable")
    assert abs(r["alone"]["a"]["mean"]) < 0.2  # Useless alone, so a screen would have dropped it


def test_a_redundant_pair_is_removable_one_at_a_time_but_not_together(tmp_path):
    either = System(lambda on: 2.0 * max(on["a"], on["b"]))
    parts = dict(a=part("a"), b=part("b"), c=part("c"))
    s, k, r = prune(tmp_path, either, parts)
    # Dose makes the scaled edit weaker than either full part, but the loss itself is nil.
    assert {r["removals"][x]["finding"] for x in "ab"} == {"removable"}
    _, _, both = prune(tmp_path / "joint", either, parts, remove=[("a", "b")])
    assert both["removals"]["a + b"]["finding"] == "needed"


def test_a_part_that_only_does_harm_is_harmful(tmp_path):
    system = System(lambda on: 2.0 * on["a"], lambda on: 1.5 * on["b"])
    _, _, r = prune(tmp_path, system, dict(a=part("a"), b=part("b")))
    assert r["removals"]["b"]["finding"] == "harmful" and r["removals"]["b"]["relief"]["mean"] > 1


def test_a_part_that_prevents_harm_is_protective(tmp_path):
    system = System(lambda on: 2.0 * on["a"], lambda on: 1.5 * max(0, on["a"] - on["b"]))
    _, _, r = prune(tmp_path, system, dict(a=part("a"), b=part("b")))
    assert r["removals"]["b"]["finding"] == "protective"


def test_less_push_is_not_mistaken_for_a_missing_part(tmp_path):
    total = System(lambda on: sum(on.values()))
    _, _, r = prune(tmp_path, total, dict(a=part("a"), b=part("b", 3)))
    assert {v["finding"] for v in r["removals"].values()} == {"dose"}
    assert r["removals"]["b"]["scale"] == pytest.approx(0.25)
    assert dict(a=0.25, b=0.75, c=0, d=0) in total.arms


def test_too_little_evidence_is_never_removable(tmp_path):
    noisy = System(lambda on: 2.0 * on["a"], noise=3.0)
    parts = dict(a=part("a", strength=5), b=part("b"))
    assert prune(tmp_path / "1", noisy, parts)[2]["removals"]["b"]["finding"] == "unresolved"
    quiet = System(lambda on: 2.0 * on["a"])
    few = prune(tmp_path / "2", quiet, parts, target=cases("aim", 5), protected=cases("kept", 5))[2]
    assert {v["finding"] for v in few["removals"].values()} == {"unresolved"}


def test_an_edit_that_does_not_work_cannot_be_pruned(tmp_path):
    s, k, r = prune(tmp_path, System(lambda on: 0.0), dict(a=part("a"), b=part("b")))
    assert {v["finding"] for v in r["removals"].values()} == {"unresolved"}
    assert s.commons.records[k].status == "inconclusive" and "no effect" in r["removals"]["a"]["reason"]


def test_combinations_can_be_looked_up_later(tmp_path):
    parts = dict(a=part("a"), b=part("b"), c=part("c"))
    s, _, _ = prune(tmp_path, System(lambda on: on["a"]), parts, remove=["a", ("b", "c")])
    [(_, r)] = s.commons.find(subject=dict(operation="removal", removed=["b", "c"]))
    assert r.result["finding"] == "removable" and r.subject["kept"] == ["a"]
    assert not s.commons.find(subject=dict(operation="removal", removed=["a", "b"]))


def test_a_confirmation_needs_fresh_cases(tmp_path):
    system, parts = System(lambda on: 2.0 * on["a"]), dict(a=part("a"), b=part("b"))
    s, k, _ = prune(tmp_path, system, parts)
    options = dict(run=system, assay=SCORE, margin=0.2, remove=["b"], confirms=k, split="verification")
    with pytest.raises(ValueError, match="fresh"):
        s.prune(parts, build, target=cases("aim"), protected=cases("kept"), **options)
    again = s.prune(parts, build, target=cases("aimed"), protected=cases("kept fresh"), **options)
    assert s.commons.records[again].result["removals"]["b"]["finding"] == "removable"
    assert k in s.commons.records[again].parents


def test_bad_requests_are_refused_before_any_run(tmp_path):
    system, parts = System(lambda on: 1.0), dict(a=part("a"), b=part("b"))
    for bad in (dict(margin=0), dict(remove=["z"]), dict(remove=[("a", "b")]), dict(target=[])):
        with pytest.raises(ValueError):
            prune(tmp_path, system, parts, **bad)
    assert not system.arms


def test_a_push_that_reaches_nothing_is_refused(tmp_path):
    system = System(lambda on: 1.0)
    system.seen = Exposure(0, 0, 5, 0, 0, testable=False)
    with pytest.raises(ValueError, match="not testable"):
        prune(tmp_path, system, dict(a=part("a"), b=part("b")))
