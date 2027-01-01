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


def test_donor_provenance_and_timing(runner):
    site = c.head(24, 3)
    with runner.history(dict(CASE, id="source")) as h:
        source = h.branch(watch=[24], vectors=True)
        donor = source.donor(site)
        assert not donor.vector.flags.writeable
        with pytest.raises(ValueError, match="active"):
            source.donor(c.expert(24, 99))
        with pytest.raises(ValueError, match="vectors"):
            h.branch(watch=[24]).donor(site)
    with runner.history(CASE) as h:
        p = h.position
        edits = {p + 1: {site: donor}, p + 2: {site: 0.5}}
        branch = h.branch({site: 0}, events=edits, vectors=True)
        assert branch.events == {(p, site): "changed", (p + 1, site): "identical", (p + 2, site): "changed"}
        assert branch.exposure == {site: "changed"}
        assert branch.at(24, position=p + 1).writes[site].scale is None
        assert [(e.prompt, e.reply) for e in branch.run.exposures[0]] == [(1, 0), (0, 1), (0, 1)]
        record = runner.commons.records[branch.run.id]
        assert record.parents == [h.id, source.run.id]
        assert record.intervention["scales"][1]["donor"] == donor.identity()
        calls = runner.lab.passes
        for kw in [
            dict(scales={site: 0}, events={p: {site: 1}}),
            dict(events={p - 1: {site: 1}}),
            dict(events={p + 3: {site: 0}}),
            dict(scales={c.head(24, 4): donor}),
            dict(scales={site: donor}, mode="full"),
        ]:
            with pytest.raises(ValueError):
                h.branch(**kw)
        for bad in [
            replace(donor, data=bytes(len(donor.data))),
            replace(donor, source="missing"),
            replace(donor, data=b""),
            replace(donor, position=donor.position + 1),
        ]:
            with pytest.raises(ValueError, match="donor"):
                h.branch({site: bad})
        assert runner.lab.passes == calls


def test_verification_donor_is_rejected_before_execution(runner):
    site = c.head(3, 1)
    with runner.history(CASE, split="verification") as h:
        donor = h.branch(watch=[3], vectors=True).donor(site)
    with runner.history(CASE) as h:
        before = runner.lab.passes
        with pytest.raises(ValueError, match="verification"):
            h.branch({site: donor})
        assert runner.lab.passes == before


def test_routed_donor_follows_id_and_preserves_recipient_weight():
    site = c.expert(24, 17)
    donor = c.Donor("fixture", 3, site, np.full(2048, 2, dtype="<f4").tobytes())
    raw = rows(0, 24, {}, slot=6)
    raw["0.24.sum"] = donor.vector.copy()
    layer = c._observe(raw, 0, 24, {site: donor}, True)
    w = layer.writes[site]
    assert w.slot == 6 and w.weight == 0.125
    assert w.after == pytest.approx(2 * 2048**0.5)
    assert layer.ranked("expert")[0].site == site
    with pytest.raises(RuntimeError, match="reconstruct"):
        c._observe(rows(0, 24, {}), 0, 24, {site: donor}, True)


@pytest.mark.parametrize(
    "scores,expected",
    [
        ([1, 1, 1, 0], -1),  # Either of the two paths suffices.
        ([0, 1, 1, 0], -2),  # Each knockout helps alone, together they interfere.
        ([0, 1, 2, 3], 0),
    ],
)
def test_matched_comparison(runner, monkeypatch, scores, expected):
    a, b = c.head(24, 4), c.head(24, 3)
    original = runner.lab._branch

    def planted(ids, cut, mode, plan, limit):
        raw, row = original(ids, cut, mode, plan, limit)
        edits = plan[cut, 24]
        index = int(edits.get(a) == 0) + 2 * int(edits.get(b) == 0)
        row["text"] = str(scores[index])
        return raw, row

    monkeypatch.setattr(runner.lab, "_branch", planted)
    assay = discovery.Assay("planted", "1", "points", lambda case, row: float(row["text"]))
    with runner.history(CASE) as h:
        panel = h.compare({a: 0, b: 0}, assay, generate=True, peers=2, norm_tolerance=0, seed=8)
        assert panel.report["interaction"] == expected
        assert panel.without[a] is panel.singles[b]
        assert panel.report["sites"][0]["conditional_effect"] == scores[3] - scores[1]
        assert runner.commons.records[panel.id].status == "observational"
        for matches in panel.controls.values():
            peers = {next(iter(x.exposure)) for x in matches}
            assert len(peers) == 2 and not peers & {a, b}
        again = h.compare({b: 0, a: 0}, assay, generate=True, peers=2, norm_tolerance=0, seed=8)
        assert [x.exposure for x in panel.controls[a]] == [x.exposure for x in again.controls[a]]


def test_missing_peer_or_dose_is_inconclusive(runner):
    assay = discovery.Assay("best", "1", "tokens", lambda case, row: row["best"])
    with runner.history(CASE) as h:
        for site in (c.shared(24), c.expert(24, 99), c.expert(24, 1)):
            panel = h.compare({site: 0}, assay)
            assert panel.report["sites"][0]["missing_peers"] == 1
            assert runner.commons.records[panel.id].status == "inconclusive"
            if site.kind == "expert":
                assert panel.report["joint_effect"] is None
        with pytest.raises(ValueError):
            h.compare({c.shared(24): 1}, assay)


def test_three_way_comparison_and_failed_sham(runner, monkeypatch):
    a, b, d = (c.head(24, i) for i in (4, 5, 6))
    assay = discovery.Assay("choice", "1", "tokens", lambda case, row: row["best"])
    with runner.history(CASE) as h:
        panel = h.compare({a: 0, b: 0.5, d: 0}, assay, peers=0)
        assert len(panel.report["scores"]) == 9
        assert panel.report["interaction"] is None and panel.report["nonadditivity"] == 0
        assert panel.without[b].exposure == {a: "changed", d: "changed"}
        original = runner.lab._branch

        def broken(ids, cut, mode, plan, limit):
            raw, row = original(ids, cut, mode, plan, limit)
            if plan[cut, 24].get(a) == 1:
                raw["logits"] = np.array([1, 0], "f4")
            return raw, row

        monkeypatch.setattr(runner.lab, "_branch", broken)
        result = h.compare({a: 0, b: 0}, assay, peers=0).report
        assert result["status"] == "inconclusive" and "best token" in result["sham_mismatches"]
        assert result["interaction"] is None and result["joint_effect"] is None


def test_router_weight_tolerance_controls_peer_selection(runner, monkeypatch):
    # Identical norms, one peer with a dissimilar gate. Never relax the gate tolerance.
    original = runner.lab._branch

    def route(ids, cut, mode, plan, limit):
        raw, row = original(ids, cut, mode, plan, limit)
        key = f"{cut}.24."
        raw[key + "expert"][:2] = [1, -0.5]
        raw[key + "weight"][:2] = [0.1875, 0.0625]
        raw[key + "sum"][:2] += np.array([1, -0.5]) * plan[cut, 24].get(c.expert(24, 0), 1)
        return raw, row

    monkeypatch.setattr(runner.lab, "_branch", route)
    assay = discovery.Assay("choice", "1", "tokens", lambda case, row: row["best"])
    with runner.history(CASE) as h:
        target = c.expert(24, 17)
        denied = h.compare({target: 0.5}, assay, weight_tolerance=0.49)
        assert denied.report["sites"][0]["candidates"][0]["weight_error"] == 0.5
        assert denied.report["status"] == "inconclusive"
        allowed = h.compare({target: 0.5}, assay, weight_tolerance=0.5)
        assert allowed.report["status"] == "observational"
        assert allowed.controls[target][0].at(24).writes[c.expert(24, 0)].scale == 0.5


def test_compare_requires_identical_observation_plan(runner):
    assay = discovery.Assay("best", "1", "tokens", lambda case, row: row["best"])
    with runner.history(CASE) as h:
        base = h.branch(watch=[24])
        changed = h.branch({c.head(24, 3): 0}, watch=[27])
        with pytest.raises(ValueError, match="same component observations"):
            changed.differences(base)
        with pytest.raises(ValueError, match="same component observations"):
            runner.session.evaluate(changed.run, assay, baseline=base.run)


def test_aligned_positions_and_lineage(runner):
    a = dict(CASE, id="a", turns=["longer test"])
    b = dict(CASE, id="b")
    with runner.align(a, b, anchor="test", watch=[24], offsets=[1, 0]) as pair:
        align = pair.alignment
        assert align.source == align.recipient + 7
        assert align.length == align.reply + 2
        assert align.positions(1) == (pair.source.position + 1, pair.base.position + 1)
        assert runner.commons.records[pair.id].parents == [pair.source.run.id, pair.base.run.id]
        site = c.head(24, 5)
        arm = pair.transfer(site)
        assert list(arm.events) == [(pair.base.position + i, site) for i in (0, 1)]
        assert pair.id in runner.commons.records[arm.run.id].parents
        with pytest.raises(ValueError, match="same aligned"):
            pair.branch(events={1: {site: pair.source.donor(site)}})
        with pytest.raises(ValueError, match="watch"):
            pair.branch(events={2: {site: 0}})
        with pytest.raises(ValueError, match="route requires"):
            pair.branch(events={0: {c.route(24): 0}})
        with pytest.raises(ValueError, match="weights"):
            pair.reroute(24, weights="unspecified")
        donor = pair.source.route_donor(24, weights="recipient")
        with pytest.raises(ValueError, match="selection"):
            pair.branch(events={0: {c.route(24): replace(donor, data=bytes(32))}})
    with pytest.raises(RuntimeError, match="closed"):
        pair.branch()
    with runner.align(a, b, anchor=(schedule.window(0, 1), schedule.window(0, 1))) as pair:
        assert pair.alignment.reply == 0 and pair.alignment.length == 2


@pytest.mark.parametrize(
    "options",
    [
        dict(anchor="absent"),
        dict(anchor=schedule.reply),
        dict(anchor="t"),
        dict(anchor="test", offsets=[-1]),
        dict(anchor="test", offsets=[1, 1]),
        dict(anchor="test", offsets=[True]),
        dict(anchor="test", watch=[39]),
        dict(anchor="test", watch=range(39)),
        dict(anchor="test", max_bytes=0),
        dict(anchor="test", states=[c.state(24, 5)], mode="full"),
    ],
)
def test_invalid_alignment(runner, options):
    with pytest.raises(ValueError), runner.align(CASE, CASE, **options):
        pytest.fail()
    assert not runner.lab.live and not runner.lab.passes


def test_exact_suffix_and_boundary(runner, monkeypatch):
    with (
        pytest.raises(ValueError, match="suffix token IDs"),
        runner.align(CASE, dict(CASE, prefix="xz"), anchor="test"),
    ):
        pytest.fail()

    def prompt(case):
        return [1, 2, 3], case["boundary"]

    monkeypatch.setattr(runner, "prompt", prompt)
    with (
        pytest.raises(ValueError, match="reply boundaries"),
        runner.align(dict(boundary=1), dict(boundary=2), anchor=schedule.pulse("prompt", 0, 1)),
    ):
        pytest.fail()


@pytest.mark.parametrize(
    "make",
    [
        lambda: c.state(3, 4),
        lambda: c.state(40, 0),
        lambda: c.state(24, 32),
        lambda: c.state(24, 1, -1),
        lambda: c.state(24, 1, key=32),
        lambda: c.state(24, 1, 1, 128),
        lambda: c.convolution(24, 8192),
        lambda: c.convolution(24, 1, 3),
    ],
)
def test_invalid_memory(make):
    with pytest.raises(ValueError):
        make()


def test_memory_integrity(runner, monkeypatch):
    matrix, row, point = c.state(24, 5), c.state(24, 5, 1), c.state(24, 5, 1, 2)
    assert point.start == row.start + 2 == matrix.start + 130
    channel = c.convolution(24, 7)
    original = runner.lab._branch

    def fake(ids, cut, mode, plan, limit, memory, timeline):
        data, result = original(ids, cut, mode, plan, limit)
        value = 1 if b"given" in bytes(ids) else 2
        data["state-24"] = np.full(524288, value, dtype="f4")
        data["end-24"] = np.zeros(524288, "f4")
        data["conv-24"] = np.full(24576, value, dtype="f4")
        return data, result

    monkeypatch.setattr(runner.lab, "_branch", fake)
    with runner.history(CASE) as h:
        for overlap in [[row, point], [row, matrix], [channel, c.convolution(24, 7, 1)]]:
            with pytest.raises(ValueError, match="overlap"):
                h.branch(states=overlap)
    given = dict(CASE, id="given", turns=["given test"])
    with runner.align(given, CASE, anchor="test", states=[row, channel]) as pair:
        arm = pair.transplant(row)
        assert arm.memory[row].delta == pytest.approx(128**0.5)
        assert arm.memory[channel].delta == 0 and arm.memory[channel].end is None
        assert runner.commons.records[arm.run.id].result["banks"][1]["verified"]
        assert pair.base.memory[row].before[0] == 2
        with pytest.raises(ValueError, match="pre-update"):
            pair.branch(transplant={row: replace(pair.source.donor(row), data=bytes(512))})
        with pytest.raises(ValueError, match="addresses"):
            pair.branch(transplant={channel: pair.source.donor(row)})
        with pytest.raises(ValueError, match="boundary"):
            pair.source.donor(point)


@pytest.mark.parametrize("direction,sign", [("higher", 1), ("lower", -1)])
def test_interventional_ranking(runner, monkeypatch, direction, sign):
    # Planted losses 2, 3, 9 jointly, controls 1. Donor gains 4 and -2.
    x, y = c.head(24, 2), c.head(24, 3)
    original = runner.lab._branch

    def fake(ids, cut, mode, plan, limit, memory, timeline):
        data, result = original(ids, cut, mode, plan, limit)
        if b"given" in bytes(ids):
            for pos, layer in plan:
                data[f"{pos}.{layer}.head"] *= 2
        edits = plan[(cut, 24)]
        knocked = {k for k, v in edits.items() if v == 0}
        delta = (
            -9 if {x, y} <= knocked else -2 if x in knocked else -3 if y in knocked else -1 if knocked else 0
        )
        if isinstance(edits.get(x), c.Donor):
            delta = 4
        if isinstance(edits.get(y), c.Donor):
            delta = -2
        result["text"] = str(10 + delta)
        lp = -np.log1p(np.exp(-1))
        data["timeline"] = np.array([lp, lp, lp - (0.25 if x in knocked else 0.01), lp])
        return data, result

    monkeypatch.setattr(runner.lab, "_branch", fake)
    given = dict(CASE, id="given", turns=["given test"], prefix="xyz")
    assay = discovery.Assay("planted", "1", "points", lambda case, row: float(row["text"]), better=direction)
    with runner.align(
        given,
        dict(CASE, prefix="xyz"),
        anchor=schedule.prompt_last,
        watch=[24],
        generate=True,
        timeline=True,
        tokens=[1],
    ) as pair:
        ranking = pair.rank([x, y], assay, offsets=[0, 1], trace_token=1, threshold=0.1)
        a, b = ranking.rows[x], ranking.rows[y]
        assert (a["necessity"], b["necessity"]) == (2 * sign, 3 * sign)
        assert (a["specificity"], b["specificity"]) == (1, 2)
        assert (a["sufficiency"], b["sufficiency"]) == (4 * sign, -2 * sign)
        assert (a["conditional"], b["conditional"]) == (6 * sign, 7 * sign)
        assert ranking.ordered("persistence") == [(x, 1), (y, 0)]
        assert not a["at_horizon"]
        assert len(a["controls"][0]["matches"]) == 2
        assert runner.commons.records[ranking.id].result["joint_loss"] == 9 * sign
        inactive = c.expert(24, 200)
        absent = pair.rank([inactive], assay, offsets=[0])
        assert absent.ordered() == [] and absent.rows[inactive]["missing_peers"] == 1
        assert absent.rows[inactive]["sufficiency"] is None
        assert runner.commons.records[absent.id].status == "inconclusive"
        with pytest.raises(ValueError, match="persistence"):
            pair.rank([x], assay, trace_token=1)
        with pytest.raises(ValueError, match="distinct"):
            pair.rank([x, x], assay)
        with pytest.raises(ValueError, match="distinct"):
            pair.rank([c.route(24)], assay)


def test_complete_recurrent_bank_mask():
    from aivudu.component_memory import masks

    sites = [c.state(i, j) for i in range(40) if i % 4 != 3 for j in range(32)]
    assert len(sites) == 960
    assert masks(sites[:480], dict.fromkeys(sites[479:]), "restore") == tuple(sites)
    assert masks(reversed(sites), {}, "split") == tuple(sites)
    with pytest.raises(ValueError, match="960"):
        masks(sites, {c.convolution(0, 0): None}, "split")
    with pytest.raises(ValueError, match="overlap"):
        masks(sites[1:], {c.state(38, 31, 0): None}, "restore")
    with pytest.raises(ValueError, match="boundary"):
        masks(sites, {}, "full")


def test_matrix_retention(runner, monkeypatch):
    original = runner.lab._branch
    sites = [c.state(24, j) for j in (0, 1, 4, 31)]
    corrupt = False

    def fake(ids, cut, mode, plan, limit, memory, timeline):
        data, result = original(ids, cut, mode, plan, limit)
        before = np.arange(524288, dtype="f4") - 100000
        data["state-24"] = before
        data["end-24"] = before.copy()
        out = data["applied-state-24"] = before.copy()
        for layer, conv, start, factor in memory:
            assert layer == 24 and not conv
            out[start : start + 16384] = before[start : start + 16384] * factor if factor else 0
        if corrupt:
            out[40000] += 1
        return data, result

    monkeypatch.setattr(runner.lab, "_branch", fake)
    with runner.history(CASE) as h:
        for value in (True, -1, 1.5, np.nan, np.inf, "1"):
            with pytest.raises(ValueError):
                h.branch(retention={sites[0]: value})
        for site in (c.convolution(24, 5), c.state(24, 0, 1)):
            with pytest.raises(ValueError):
                h.branch(retention={site: 1})
        with pytest.raises(ValueError):
            h.branch(retention={sites[0]: 0}, mode="full")
        with pytest.raises(ValueError):
            h.branch(retention={sites[0]: 0}, transplant={sites[0]: None})
        with pytest.raises(ValueError):
            h.branch(retention={sites[0]: 0}, states=[c.state(24, 0, 1)])
        factors = dict(zip(sites, (0, 1, 0.375, 0.625), strict=True))
        arm = h.branch(retention=factors)
        assert len(arm.run.exposures[0]) == len(factors)
        assert len(arm.run.intervention["retention"]) == 4
        assert arm.memory[sites[0]].applied.tobytes() == bytes(65536)
        assert not arm.memory[sites[1]].delta
        corrupt = True
        with pytest.raises(RuntimeError, match="readback"):
            h.branch(retention=factors)
