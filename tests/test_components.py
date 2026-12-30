"""Exercise the public component API without a model, and challenge its row audits."""

from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pytest

from aivudu import components as c
from aivudu import discovery, lab, resources, schedule


def rows(pos, layer, edits, slot=2):
    ids = np.arange(8, dtype="f4")
    ids[slot] = 17
    expert = np.zeros((8, 2048), "f4")
    expert[slot, :2] = [1, -0.5]
    total = expert[slot] * edits.get(c.expert(layer, 17), 1)
    return {
        f"{pos}.{layer}.{kind}": row
        for kind, row in {
            "ids": ids,
            "weight": np.full(8, 0.125, "f4"),
            "head": np.ones(4096, "f4"),
            "expert": expert.ravel(),
            "sum": total,
            "shared": np.ones(2048, "f4"),
        }.items()
    }


@pytest.mark.parametrize("slot", [2, 6])
def test_address_follows_id(slot):
    site = c.expert(24, 17)
    edits = {site: 0.5, c.head(24, 31): 0}
    raw = rows(5, 24, edits, slot)
    observed = c._observe(raw, 5, 24, edits, True)
    assert observed.route[slot] == 17
    w = observed.writes[site]
    assert (w.slot, w.weight, w.after, w.delta) == (slot, 0.125, 0.5 * w.norm, 0.5 * w.norm)
    assert observed.writes[c.head(24, 31)].after == 0
    assert observed.writes[c.head(24, 30)].after == pytest.approx(128**0.5)
    np.testing.assert_equal(w.vector[:2], [1, -0.5])
    np.testing.assert_equal(raw["5.24.sum"][:2], [0.5, -0.25])


@pytest.mark.parametrize(
    "key,value",
    [
        ("ids", 1),
        ("ids", 1.5),
        ("ids", 256),
        ("weight", -0.1),
        ("sum", 2),
        ("head", float("nan")),
    ],
)
def test_corrupt_component_data(key, value):
    raw = rows(0, 3, {})
    raw["0.3." + key][0] = value
    with pytest.raises(RuntimeError):
        c._observe(raw, 0, 3, {}, False)
    del raw["0.3." + key]
    with pytest.raises(RuntimeError):
        c._observe(raw, 0, 3, {}, False)


@pytest.mark.parametrize(
    "kind,layer,index",
    [
        ("head", 3, 16),
        ("head", 4, 32),
        ("expert", 40, 1),
        ("expert", 2, 256),
        ("expert", 2, -1),
        ("shared", True, 0),
        ("invalid", 0, 1),
    ],
)
def test_bad_address(kind, layer, index):
    with pytest.raises(ValueError):
        c.Component(layer, kind, index)


class Probe:
    passes = tokens = seconds = 0
    live = False

    def encode(self, text, **kwargs):
        return list(text.encode())

    def context(self, **kwargs):
        assert kwargs["slots"] == 1 and kwargs["hooked"]

    def want(self, names):
        assert not names

    def steer(self, edits):
        assert not edits

    @contextmanager
    def _prefix(self, ids, cap):
        self.saved = tuple(ids)
        self.live = True
        try:
            yield len(ids) * 4
        finally:
            self.live = False

    def _branch(self, ids, cut, mode, plan, limit):
        assert self.live
        if mode == "restore":
            assert self.saved == ids[:cut]
        self.passes += 1
        self.tokens += len(ids) - (cut if mode == "restore" else 0)
        raw = {"logits": np.array([0, 1], "f4")}
        for (pos, layer), edits in plan.items():
            raw.update(rows(pos, layer, edits))
        return raw, dict(tokens=[1], text="yes", stopped=True)


@pytest.fixture
def runner(tmp_path):
    target = resources.Target("toy", "f32", "cpu", "probe")
    spec = discovery.Specification("test", "good", "bad", ["test"], [], {"good": ("min", 1)})
    session = discovery.Session(
        spec, resources.ResourceMap(target, tmp_path), Probe(), provenance=dict(test=1)
    )
    return lab.Runner(session)


CASE = dict(id="test", turns=["test"], prefix="xy")


def test_branch_lifetime_and_evidence(runner, tmp_path):
    site, absent, zero = (c.expert(24, i) for i in (17, 99, 1))
    with runner.history(CASE, before=schedule.window(0, 1)) as h:
        assert h.position == runner.prompt(CASE)[1]
        options = dict(watch=[24], later={h.position + 1: [24]}, generate=True, tokens=[1])
        baseline = h.branch(**options)
        changed = h.branch({site: 0, zero: 0}, **options)
        assert changed.reused_tokens == h.position and not changed.run.reused
        assert changed.exposure == {site: "changed", zero: "zero dose"}
        assert changed.at(24).writes[site].vector is None
        assert changed.at(24, position=h.position + 1).writes[site].scale == 1
        assert changed.run.exposures[0][0].reply == 1
        assert changed.logp[1] == pytest.approx(-np.log1p(np.exp(-1)))
        miss = h.branch({absent: 0}, **options)
        e = miss.run.exposures[0][0]
        assert miss.exposure[absent] == "unrouted" and not e.testable and not e.reply
        assay = discovery.Assay("test", "1", "yes", lambda case, row: row["text"] == "yes")
        score = runner.session.evaluate(miss.run, assay, baseline=baseline.run)
        assert runner.commons.records[score].status == "inconclusive"
        again = h.branch(mode="split", **options)
        assert not baseline.mismatches(again)
        assert set(baseline.mismatches(replace(again, best=0, logp={1: -1}))) == {"best token", "logp 1"}
        full = h.branch(mode="full", **options)
        with pytest.raises(ValueError, match="batching"):
            baseline.differences(full)
        with pytest.raises(ValueError, match="prefill boundary"):
            runner.session.evaluate(changed.run, assay, baseline=full.run)
        with pytest.raises(AttributeError):
            h.id = "another history"
    assert not runner.lab.live
    with pytest.raises(RuntimeError, match="closed"):
        h.branch()
    saved = resources.ResourceMap.load(tmp_path, target=runner.commons.target)
    record = saved.records[changed.run.id]
    assert record.parents == [h.id] and record.result["reused_tokens"] == h.position
    assert record.request["intervention"]["scales"][0]["status"] == "zero dose"


def test_fail_closed(runner):
    for before in schedule.always, schedule.never, schedule.window(3, 4):
        with pytest.raises(ValueError), runner.history(CASE, before=before):
            pass
    with pytest.raises(ValueError), runner.history(dict(CASE, continuations=["no"])):
        pass
    with pytest.raises(RuntimeError, match="exit"), runner.history(CASE, max_bytes=0) as h:
        with pytest.raises(ValueError, match="no snapshot"):
            h.branch()
        for scale in -1, 1.1, True, float("nan"), float("inf"):
            with pytest.raises(ValueError):
                h.branch({c.head(0, 0): scale}, mode="full")
        for kw in (dict(later={h.position: [1]}), dict(watch=[39]), dict(tokens=[-1]), dict(scales={"x": 1})):
            with pytest.raises(ValueError):
                h.branch(mode="split", **kw)
        assert not runner.lab.passes
        assert h.branch(mode="full").reused_tokens == 0
        raise RuntimeError("exit")
    assert not runner.lab.live
