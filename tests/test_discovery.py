"""Discovery operations on a mock system unrelated to language models or spelling."""

from types import SimpleNamespace

import numpy as np
import pytest

from aivudu import discovery
from aivudu.resources import ResourceMap, Target

TARGET = Target("thermostat", "none", "numpy", "v1")


class Plant:
    """Heater output depends on one hidden axis. A second axis covaries but has no effect."""

    def __init__(self):
        self.passes = self.tokens = 0
        self.seconds = 0.0
        self.causal, self.decoy = np.eye(2, 512)

    def state(self, hot, seed):
        x = np.random.default_rng(seed).normal(size=512) * 0.1
        return x + (1 if hot else -1) * (self.causal + self.decoy)

    def output(self, x):
        self.passes += 1
        self.tokens += 1
        return float(np.tanh(x @ self.causal))


def session(tmp_path, **options):
    spec = discovery.Specification(
        name="heater stays off",
        desired="output below zero",
        undesired="output above zero",
        conditions=("hot", "cold"),
        protected=("cold",),
        acceptance={"undesired_rate": ("max", 0.1), "cold_kept": ("min", 0.95)},
    )
    plant = Plant()
    commons = ResourceMap(TARGET, tmp_path)
    return plant, discovery.Session(spec, commons, plant, provenance=dict(run="mock"), **options)


def baseline(plant, s, conditions=("hot", "cold")):
    def assay(case):
        y = plant.output(plant.state(case["condition"] == "hot", case["seed"]))
        return dict(undesired=int(y > 0), opportunities=1)

    cases = [dict(id=f"{c}{i}", condition=c, seed=i) for c in conditions for i in range(6)]
    return s.characterize_baseline(cases, assay, split="discovery")


def contrast(plant, s):
    hot = [i % 2 == 0 for i in range(16)]
    states = np.array([plant.state(h, 50 + i) for i, h in enumerate(hot)])
    noise = np.random.default_rng(3).normal(size=(16, 512))
    sites = {"causal": states * plant.causal, "decoy": states * plant.decoy, "noise": noise}
    return s.contrast(sites, hot, [i // 4 for i in range(16)], concept="hot", split="discovery")


def test_baseline_reports_deficit_by_condition_and_reuses(tmp_path):
    plant, s = session(tmp_path)
    k = baseline(plant, s)
    r = s.commons.records[k].result
    assert r["by_condition"]["hot"]["rate"] == 1 and r["by_condition"]["cold"]["rate"] == 0
    assert r["deficit"] == ["hot"]
    used = plant.passes
    assert baseline(plant, s) == k and plant.passes == used
    assert s.commons.costs()["baseline"]["passes"] == 12
    other = baseline(plant, s, ("cold",))
    assert s.commons.records[other].status == "inconclusive"


def test_protected_conditions_are_never_a_deficit(tmp_path):
    plant, s = session(tmp_path)

    def assay(case):
        return dict(undesired=1, opportunities=1)

    k = s.characterize_baseline([dict(id="a", condition="cold")], assay, split="discovery")
    assert s.commons.records[k].result["deficit"] == []


def test_observation_ranks_decoy_but_only_intervention_promotes(tmp_path):
    plant, s = session(tmp_path)
    contrast(plant, s)
    ranked = s.rank_candidates()
    assert {c["site"] for c in ranked[:2]} == {"causal", "decoy"} and ranked[-1]["site"] == "noise"
    assert all(c["status"] == "observational" for c in ranked)

    def effect(vector, strength):
        return [plant.output(plant.state(True, i) + strength * vector) for i in range(5)]

    found = {}
    for c in ranked[:2]:
        k = s.perturb(c["id"], effect, [0, -1, -2, -3], split="discovery", operation="add")
        found[c["site"]] = s.commons.records[k]
    assert found["causal"].status == "causal" and found["decoy"].status == "failed"
    assert found["causal"].parents and found["causal"].result["monotone"] == 1
    assert found["causal"].intervention["operation"] == "add"
    assert {c["site"]: c["controllable"] for c in s.rank_candidates()} == {
        "causal": True,
        "decoy": False,
        "noise": None,
    }


def test_assessment_and_verification_fail_closed(tmp_path):
    _, s = session(tmp_path)
    assert s.assess({"undesired_rate": 0.02})["status"] == "incomplete"
    assert s.assess({"undesired_rate": 0.02, "cold_kept": 0.5})["failed"] == ["cold_kept"]
    k = s.verify("abc", {"undesired_rate": 0.02, "cold_kept": 1.0}, counts=dict(n=20))
    assert s.commons.records[k].result["status"] == "passed"
    k = s.verify("abc", {"undesired_rate": 0.5, "cold_kept": 1.0}, counts=dict(n=20))
    assert s.commons.records[k].status == "failed"
    k = s.verify("abc", {"undesired_rate": float("nan"), "cold_kept": 1.0}, counts=dict(n=20))
    assert s.commons.records[k].status == "failed"


def test_budget_reserves_time_for_verification(tmp_path):
    now = SimpleNamespace(t=0.0)
    budget = discovery.Budget(seconds=100, reserve=30, clock=lambda: now.t)
    plant, s = session(tmp_path, budget=budget)
    now.t = 80
    with pytest.raises(discovery.BudgetExhausted):
        baseline(plant, s)
    s.verify("abc", {"undesired_rate": 0.0, "cold_kept": 1.0}, counts=dict(n=1))
    assert s.summary()["remaining_seconds"] == 20


def test_summary_and_resumption(tmp_path):
    plant, s = session(tmp_path)
    baseline(plant, s)
    contrast(plant, s)
    s.note("hypothesis", "axis zero drives the heater", decision="test both axes")
    s.commons.save()
    again = discovery.Session(
        s.specification, ResourceMap.load(tmp_path, target=TARGET), plant, provenance=dict(run="mock")
    )
    out = again.summary()
    assert out["evidence"]["association"]["observational"] == 3
    assert out["untested"] and out["notes"][0]["text"].startswith("axis zero")
    assert again.rank_candidates() == s.rank_candidates()


class Sites:
    """Three equally readable sites. One drives the target, one drives everything, one does nothing."""

    names = ("inert", "broad", "driver")

    def __init__(self, *, noise=0.2, spread=0.2, seed=0):
        self.axis = np.eye(64)[0]
        self.labels = np.tile([True, False], 16)
        self.groups = np.arange(32) // 4
        rng = np.random.default_rng(seed)
        self.rows = {}
        for site in self.names:
            x = rng.normal(size=(32, 64)) * noise
            x[:, 0] = rng.normal(size=32) * spread + np.where(self.labels, 1, -1)
            self.rows[site] = x
        self.calls = []

    def _push(self, gain, site, vector, strength):
        self.calls.append((site, strength))
        moved = gain.get(site, 0) * strength * (vector @ self.axis) if strength else 0.0
        return [moved + 0.01 * i for i in range(4)]

    def effect(self, *args):
        return self._push(dict(driver=1, broad=2), *args)

    def protect(self, *args):
        return self._push(dict(driver=0.1, broad=3), *args)

    def candidates(self, s, labels=None):
        labels = self.labels if labels is None else labels
        return s.contrast(self.rows, labels, self.groups, concept="on", split="discovery")

    def screen(self, s, ids, **options):
        options = dict(fraction=0.5, split="discovery", operation="add") | options
        return s.commons.records[s.screen(ids, self.effect, self.protect, **options)]


def test_screen_ranks_selective_control_above_stronger_but_indiscriminate_control(tmp_path):
    _, s = session(tmp_path)
    net = Sites()
    found = net.screen(s, net.candidates(s))
    assert found.status == "causal" and found.result["unscreened"] == []
    assert [c["site"] for c in found.result["ranked"]] == ["driver", "broad"]
    driver, broad = found.result["ranked"]
    assert abs(broad["change"]) > abs(driver["change"])
    assert driver["selectivity"] > 0 > broad["selectivity"]
    assert [c["site"] for c in found.result["failed"]] == ["inert"]
    ranked = s.rank_candidates()
    assert [(c["site"], c["controllable"]) for c in ranked] == [
        ("driver", True),
        ("broad", True),
        ("inert", False),
    ]


def test_screen_scales_to_native_size_and_measures_the_baseline_once(tmp_path):
    _, s = session(tmp_path)
    net = Sites()
    ids = net.candidates(s)
    found = net.screen(s, ids)
    assert sum(strength == 0 for _, strength in net.calls) == 2  # Target and protected contexts.
    size = np.linalg.norm(net.rows["driver"], axis=1).mean()
    response = next(s.commons.records[k] for k in found.parents if ids[2] in s.commons.records[k].parents)
    assert response.intervention["strengths"] == pytest.approx([0, size / 2])
    assert len(response.controls["shuffled_mean_change"]) == 8


def test_shuffled_labels_fool_random_controls_but_not_the_screen(tmp_path):
    fooled = passed = 0
    for seed in range(40):
        _, s = session(tmp_path)
        # Shuffled directions overlap the causal axis by about 0.3, as at the most aligned Qwen4 blocks.
        net = Sites(noise=0.4, spread=1.0, seed=seed)
        labels = np.random.default_rng(seed).permuted(net.labels.reshape(8, 4), axis=1).ravel()
        k = net.candidates(s, labels)[2]

        def effect(v, x, net=net):
            return net.effect("driver", v, x)

        r = s.perturb(k, effect, [0, 1.0], split="discovery", operation="add")
        fooled += s.commons.records[r].status == "causal"
        passed += net.screen(s, [k]).status == "causal"
    assert fooled > 16 and passed <= 4


def test_screen_reports_nothing_found_only_after_testing_everything(tmp_path):
    now = SimpleNamespace(t=0.0)
    budget = discovery.Budget(seconds=100, reserve=30, clock=lambda: now.t)
    _, s = session(tmp_path, budget=budget)
    net = Sites()
    ids = net.candidates(s)
    nothing = net.screen(s, ids[:1])
    assert nothing.status == "failed" and nothing.result["ranked"] == []

    def slow(*args):
        now.t = 80
        return net.effect(*args)

    k = s.screen(ids, slow, net.protect, fraction=0.5, split="discovery", operation="add")
    partial = s.commons.records[k]
    assert partial.status == "inconclusive" and partial.result["unscreened"] == ids[1:]


def test_screen_rejects_candidates_without_usable_controls(tmp_path):
    plant, s = session(tmp_path)
    net = Sites()
    with pytest.raises(ValueError, match="shuffled"):
        net.screen(s, contrast(plant, s)[:1])  # Every row lies on one axis, so no other direction exists.
    with pytest.raises(ValueError):
        net.screen(s, net.candidates(s), fraction=0)
    with pytest.raises(ValueError):
        net.screen(s, [])


def test_screen_rejects_control_in_the_unwanted_direction(tmp_path):
    _, s = session(tmp_path)
    net = Sites()
    away = net.candidates(s, ~net.labels)
    found = net.screen(s, away)
    assert found.status == "failed" and found.result["ranked"] == []
    driver = next(r for _, r in s.commons.find(kind="response") if r.subject["site"] == "driver")
    assert driver.result["mean_change"][-1] < 0 and driver.result["selectivity"] < 0
    k = s.perturb(
        away[2], lambda v, x: net.effect("driver", v, x), [0, 1], split="discovery", operation="add"
    )
    assert s.commons.records[k].status == "causal"  # Either direction still counts outside a screen.


@pytest.mark.parametrize("rows", [64, 62])
def test_shuffled_labels_are_balanced_against_the_real_ones(rows):
    labels, groups = np.tile([True, False], rows // 2), np.arange(rows) // 4
    for seed in range(20):
        fake = discovery.shuffled_labels(labels, groups, seed=seed)
        assert abs((fake == labels).sum() - rows / 2) <= 1
        assert all(fake[groups == g].sum() == labels[groups == g].sum() for g in set(groups))
    assert (
        discovery.shuffled_labels(labels, groups, seed=1) == discovery.shuffled_labels(labels, groups, seed=1)
    ).all()
    with pytest.raises(ValueError):
        discovery.shuffled_labels(labels, np.arange(rows), seed=1)


def test_a_null_that_resembles_the_real_direction_is_refused(tmp_path):
    _, s = session(tmp_path)
    net = Sites()
    real = net.candidates(s)
    with pytest.raises(ValueError, match="resemble"):
        s.check_null(net.candidates(s, ~net.labels), real)
    fake = net.candidates(s, discovery.shuffled_labels(net.labels, net.groups, seed=1))
    overlap = s.check_null(fake, real)
    assert set(overlap) == set(net.names) and max(overlap.values()) < 0.5
