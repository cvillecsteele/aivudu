"""One way to run an experiment, against a mock plant instead of a model."""

import json
from dataclasses import replace

import numpy as np
import pytest

from aivudu import discovery, lab
from aivudu import schedule as when
from aivudu.gguf import read_lora
from aivudu.lab import Edit, Intervention, Runner
from aivudu.resources import ResourceMap, Target
from aivudu.schedule import Schedule, expose

TARGET = Target("toy", "none", "python", "probe-1")
AXIS = np.eye(4)[0]
CASES = [dict(id=f"c{i}", turns=[t], topic=t[:3]) for i, t in enumerate(("red one", "red two", "sky blue"))]


class Plant:
    """Tokens are bytes. The reply is ON for each pushed prompt token, or off when nothing pushed it."""

    def __init__(self):
        self.passes = self.tokens = 0
        self.seconds = 0.0
        self.edits, self.contexts, self.wanted = [], [], []
        self.drive, self.keep = {}, {}

    def encode(self, text, *, special=False):
        return list(text.encode())

    def context(self, **options):
        self.contexts.append(options)

    def want(self, names):
        self.wanted = list(names)

    def steer(self, edits):
        self.edits = edits

    def _expose(self, case, prompt_length, processed, planned):
        out = []
        for *_, s in self.edits:
            s = s if isinstance(s, Schedule) else s[case]
            runs = [(p, p + 1) for p in s.positions(prompt_length, processed)]
            out.append(expose(s, runs, prompt_length, processed, planned))
        return out

    def generate(self, prompts, limit, *, prompt_lengths=None):
        rows = []
        for i, ids in enumerate(prompts):
            self.passes += 1
            total = len(ids) + limit - 1
            seen = self._expose(i, prompt_lengths[i], total, total)
            strength = sum(e[2] for e, x in zip(self.edits, seen, strict=True) if x.prompt or x.reply)
            row = dict(out=[1] * limit, stopped=False, text="ON" if strength > 0 else "off")
            rows.append(row | (dict(exposure=seen) if self.edits else {}))
        return rows

    def score(self, prefix, alternatives, *, prompt_length=None):
        self.passes += 1
        table = self.keep if b"KEEP" in bytes(prefix) else self.drive
        gain = sum(e[2] * float(e[1] @ AXIS) * table.get(e[0], 1) for e in self.edits)
        logp = [[-1.0 / 3 + gain * (j == 0)] * len(a) for j, a in enumerate(alternatives)]
        ends = [len(prefix) + len(a) - 1 for a in alternatives]
        out = dict(best=0, logp=logp, rows={})
        if self.edits:
            out["exposure"] = [self._expose(0, prompt_length, n, n) for n in ends]
        return out

    def trace(self, ids):
        self.passes += 1
        rows = np.stack([np.arange(len(ids)), np.array(ids)], 1).astype("f4")
        return {k: rows.reshape(-1) for k in self.wanted}


def start(folder, target=TARGET, **options):
    spec = discovery.Specification(
        name="toy",
        desired="ON",
        undesired="off",
        conditions=("any",),
        protected=(),
        acceptance={"on": ("min", 1)},
    )
    exists = (folder / "inventory.json").exists()
    commons = ResourceMap.load(folder, target=target) if exists else ResourceMap(target, folder)
    plant = Plant()
    session = discovery.Session(spec, commons, plant, provenance=dict(run="mock"))
    return plant, session, Runner(session, **dict(dict(slots=4, length=256, limit=5), **options))


def push(schedule=when.always, strength=2.0, direction=AXIS, site="site#0", **options):
    return Intervention([Edit(site, direction, strength, schedule=schedule, **options)])


switched = discovery.Assay("switched on", "1", "share", lambda case, row: row["text"] == "ON")


# Execution


def test_an_unfamiliar_assay_needs_no_package_change(tmp_path):
    _, s, run = start(tmp_path)
    vowels = discovery.Assay(
        "vowels", "1", "letters", lambda case, row: sum(c in "aeiouAEIOU" for c in row["text"])
    )
    r = s.commons.records[s.evaluate(run(None, CASES), vowels)]
    assert r.result["mean"] == 1 and r.subject["assay"] == "vowels" and r.result["unit"] == "letters"


def test_the_template_and_boundary_belong_to_the_runner(tmp_path):
    _, _, run = start(tmp_path)
    ids, length = run.prompt(dict(id="a", turns=["hi"], prefix="Sure"))
    text = bytes(ids).decode()
    assert text.endswith("<think></think>Sure") and length == len(ids) - 4
    assert "<|im_start|>user\nhi<|im_end|>\n" in text
    assert lab.render(["hi"], system="Be brief.").startswith(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
    )
    with pytest.raises(ValueError, match="user turn"):
        lab.render(["hi", "hello"])


def test_the_template_matches_the_one_used_by_earlier_experiments(monkeypatch):
    monkeypatch.syspath_prepend("examples")
    from discovery_cases import render

    for turns in (["a"], ["a", "b", "c"]):
        assert lab.render(turns) == render(turns)


def test_an_identical_run_makes_no_model_call_even_after_a_reload(tmp_path):
    plant, _, run = start(tmp_path)
    first = run(push(), CASES)
    assert plant.passes == 3 and not first.reused
    again = run(push(), CASES)
    assert plant.passes == 3 and again.reused
    plant, session, run = start(tmp_path)
    later = run(push(), CASES)
    assert plant.passes == 0 and (later.rows, later.exposures) == (first.rows, first.exposures)
    assert later.id == first.id and session.commons.costs()["run"]["passes"] == 3


CHANGES = dict(
    strength=lambda: (push(strength=3.0), CASES),
    direction=lambda: (push(direction=np.eye(4)[1]), CASES),
    site=lambda: (push(site="site#1"), CASES),
    operation=lambda: (push(operation="project"), CASES),
    schedule=lambda: (push(when.prompt), CASES),
    schedule_of_one_case=lambda: (push([when.always, when.always, when.prompt]), CASES),
    second_edit=lambda: (Intervention([*push().edits, *push().edits]), CASES),
    prompt=lambda: (push(), [dict(CASES[0], turns=["red won"]), *CASES[1:]]),
    order=lambda: (push(), CASES[::-1]),
    unedited=lambda: (None, CASES),
)


@pytest.mark.parametrize("name", CHANGES)
def test_any_change_to_the_experiment_runs_again(tmp_path, name):
    plant, _, run = start(tmp_path)
    run(push(), CASES)
    plant.passes = 0
    assert not run(*CHANGES[name]()).reused and plant.passes == 3


@pytest.mark.parametrize("option", [dict(limit=6), dict(slots=5), dict(length=300)])
def test_a_changed_execution_mode_runs_again(tmp_path, option):
    start(tmp_path)[2](push(), CASES)
    assert not start(tmp_path, **option)[2](push(), CASES).reused


def test_the_prompt_boundary_alone_runs_again(tmp_path):
    _, _, run = start(tmp_path)
    split = dict(id="a", turns=["hi"], prefix="Sure")
    ids, length = run.prompt(split)
    first = run(push(when.reply), [split])
    run.prompt = lambda case: (ids, length + 4)
    second = run(push(when.reply), [split])
    assert not second.reused and second.exposures != first.exposures


def test_changed_code_or_target_runs_again(tmp_path, monkeypatch):
    start(tmp_path)[2](push(), CASES)
    monkeypatch.setattr(lab, "CODE", "edited")
    assert not start(tmp_path)[2](push(), CASES).reused
    with pytest.raises(ValueError, match="stale"):
        start(tmp_path, replace(TARGET, measurement="probe-2"))


def test_an_adapter_is_identified_by_its_content(tmp_path):
    plant, _, run = start(tmp_path / "commons")
    path = tmp_path / "a.gguf"
    path.write_bytes(b"one")
    program = Intervention(adapters=[path])
    run(program, CASES)
    assert plant.contexts[-1]["adapter"] == [path]
    assert run(program, CASES).reused
    path.write_bytes(b"two")
    assert not run(program, CASES).reused


def test_labels_do_not_change_the_execution(tmp_path):
    _, _, run = start(tmp_path)
    run(None, CASES)
    renamed = run(None, [dict(c, id=c["id"] + "x", topic="other") for c in CASES])
    assert renamed.reused and [r["id"] for r in renamed.rows] == ["c0x", "c1x", "c2x"]


def test_altered_replies_are_refused(tmp_path):
    _, session, run = start(tmp_path)
    r = run(None, CASES)
    path = tmp_path / (session.commons.records[r.id].result["replies"] + ".jsonl")
    path.write_text(path.read_text().replace("off", "ON!"))
    with pytest.raises(ValueError, match="changed"):
        run(None, CASES)


def test_each_edit_reports_its_own_exposure(tmp_path):
    _, _, run = start(tmp_path)
    r = run(Intervention([*push(when.prompt).edits, *push(when.after(3), site="b#0").edits]), CASES)
    for (first, second), case in zip(r.exposures, CASES, strict=True):
        assert (first.prompt, first.reply) == (run.prompt(case)[1], 0)
        assert (second.prompt, second.reply) == (0, 1)


def test_continuations_are_scored_and_report_the_longest_exposure(tmp_path):
    plant, _, run = start(tmp_path)
    cases = [dict(c, continuations=["a", "bcd"]) for c in CASES]
    r = run(push(when.reply), cases)
    assert [len(x) for x in r.rows[0]["logp"]] == [1, 3] and "text" not in r.rows[0]
    assert r.exposures[0][0].reply == 2 and plant.passes == 3
    assert run(push(when.reply), cases).rows == r.rows
    margin = discovery.Assay("margin", "1", "nats", lambda c, x: sum(x["logp"][0]) - sum(x["logp"][1]))
    assert margin(cases[0], r.rows[0]) == sum(r.rows[0]["logp"][0]) - sum(r.rows[0]["logp"][1])


def test_impossible_requests_fail_before_the_model_runs(tmp_path):
    plant, _, run = start(tmp_path)
    scored = dict(CASES[0], continuations=["a"])
    for cases, message in (
        ([], "case"),
        ([CASES[0], CASES[0]], "unique"),
        ([scored, CASES[1]], "all or none"),
        ([dict(id="a", turns=["x" * 300])], "exceeds"),
        ([dict(scored, continuations=["a", "b", "c", "d"])], "slots"),
        ([dict(scored, continuations=[""])], "empty"),
    ):
        with pytest.raises(ValueError, match=message):
            run(None, cases)
    with pytest.raises(ValueError, match="schedule"):
        run(push([when.prompt]), CASES)
    for bad in (dict(direction=np.zeros(4)), dict(strength=float("nan")), dict(operation="rotate")):
        with pytest.raises(ValueError):
            push(**bad)
    assert plant.passes == 0


def test_a_spent_budget_stops_new_runs_but_not_saved_ones(tmp_path):
    _, session, run = start(tmp_path)
    run(None, CASES)
    session.budget = discovery.Budget(10, clock=lambda: 100.0, started=0.0)
    assert run(None, CASES).reused
    with pytest.raises(discovery.BudgetExhausted):
        run(push(), CASES)


def test_an_edit_can_come_from_a_logged_direction(tmp_path):
    _, s, _ = start(tmp_path)
    rng = np.random.default_rng(0)
    y = [i % 2 == 0 for i in range(16)]
    x = rng.normal(size=(16, 4)) + 3 * np.outer(np.where(y, 1, -1), AXIS)
    [k] = s.contrast({"site#0": x}, y, [i // 4 for i in range(16)], concept="on", split="discovery")
    edit, native = lab.push(s.commons, k, 0.5, schedule=when.prompt), np.linalg.norm(x, axis=1).mean()
    assert (
        edit.site == "site#0" and edit.strength == pytest.approx(native / 2) and edit.schedule == when.prompt
    )
    control = lab.push(s.commons, k, 0.5, control=1)
    assert abs(control.direction @ edit.direction) < 1e-6 and control.strength == edit.strength


# Observation


def test_observation_averages_the_chosen_positions_and_is_reused(tmp_path):
    plant, _, run = start(tmp_path)
    cases = [dict(c, reply="ok!") for c in CASES]
    last = run.observe(cases, ["a#0", "b#0"])
    lengths = [run.prompt(c)[1] for c in cases]
    assert last["a#0"].shape == (3, 2) and last["a#0"][:, 0].tolist() == [n - 1 for n in lengths]
    assert plant.passes == 3
    again = run.observe(cases, ["a#0", "b#0"])
    assert plant.passes == 3 and np.array_equal(again["b#0"], last["b#0"])
    reply = run.observe(cases, ["a#0"], where=when.reply)
    assert reply["a#0"][:, 0].tolist() == [n + 1 for n in lengths] and plant.passes == 6
    with pytest.raises(ValueError, match="position"):
        run.observe(CASES, ["a#0"], where=when.reply)


# Evaluation


def test_evaluation_pairs_each_case_with_its_baseline(tmp_path):
    _, s, run = start(tmp_path)
    r = s.commons.records[s.evaluate(run(push(), CASES), switched, baseline=run(None, CASES))]
    assert (r.result["mean"], r.result["baseline"], r.result["difference"]) == (1, 0, 1)
    assert r.result["counts"] == dict(cases=3, eligible=3, paired=3, truncated=3)
    assert r.uncertainty["interval"] == [1, 1] and len(r.parents) == 2
    assert r.status == "observational" and "control" in r.limitations[0]


def test_a_changed_scorer_reads_the_saved_replies(tmp_path):
    plant, s, run = start(tmp_path)
    r = run(push(), CASES)
    used = plant.passes
    s.evaluate(r, switched)
    second = discovery.Assay("switched on", "2", "share", lambda case, row: row["text"] == "off")
    assert s.commons.records[s.evaluate(run(push(), CASES), second)].result["mean"] == 0
    assert plant.passes == used


def test_cases_without_an_opportunity_leave_the_denominator(tmp_path):
    _, s, run = start(tmp_path)
    red = discovery.Assay(
        "red only", "1", "share", lambda c, x: None if c["topic"] != "red" else x["text"] == "ON"
    )
    k = s.evaluate(run(push(), CASES), red, baseline=run(None, CASES))
    assert s.commons.records[k].result["counts"]["eligible"] == 2
    nothing = discovery.Assay("nothing", "1", "share", lambda c, x: None)
    r = s.commons.records[s.evaluate(run(push(), CASES), nothing)]
    assert r.status == "inconclusive" and r.result["mean"] is None


def test_an_unreachable_schedule_is_not_testable_rather_than_zero(tmp_path):
    _, s, run = start(tmp_path)
    margin = discovery.Assay("margin", "1", "nats", lambda c, x: sum(x["logp"][0]) - sum(x["logp"][1]))
    words = [dict(c, continuations=["a", "b"]) for c in CASES]
    r = s.commons.records[s.evaluate(run(push(when.reply), words), margin, baseline=run(None, words))]
    assert r.status == "inconclusive" and "not testable" in " ".join(r.limitations)
    assert r.result["exposure"][0]["untestable"] == 3 and r.result["difference"] is None


def test_the_interval_resamples_every_named_source(tmp_path):
    _, s, run = start(tmp_path)
    grid = [dict(id=f"{a}{b}", turns=[f"{a}{b}"], topic=a, passage=b) for a in "abcdef" for b in "xyz"]
    effect = dict(x=0.0, y=1.0, z=5.0)
    base, edited = run(None, grid), run(push(), grid)
    lift = discovery.Assay("lift", "1", "u", lambda c, x: effect[c["passage"]] * (x["text"] == "ON"))

    def width(*by):
        low, high = s.commons.records[s.evaluate(edited, lift, baseline=base, by=by)].uncertainty["interval"]
        return high - low

    assert width("topic") == 0 and width("topic", "passage") > width("id") > 0
    with pytest.raises(ValueError, match="operator"):
        s.evaluate(edited, lift, baseline=base, by=("operator",))
    k = s.evaluate(run(push(), grid[:1]), lift, baseline=run(None, grid[:1]))
    assert s.commons.records[k].uncertainty["interval"] is None


def test_evaluation_refuses_mismatched_or_invalid_input(tmp_path):
    _, s, run = start(tmp_path)
    with pytest.raises(ValueError, match="same cases"):
        s.evaluate(run(push(), CASES), switched, baseline=run(None, CASES[:2]))
    with pytest.raises(ValueError, match="same split"):
        s.evaluate(run(push(), CASES), switched, baseline=run(None, CASES, split="verification"))
    with pytest.raises(ValueError, match="finite"):
        s.evaluate(run(None, CASES), discovery.Assay("bad", "1", "u", lambda c, x: float("inf")))
    with pytest.raises(ValueError, match="assay"):
        discovery.Assay("", "1", "u", len)


def test_records_survive_as_plain_json(tmp_path):
    _, s, run = start(tmp_path)
    k = s.evaluate(
        run(push([when.never, when.prompt, when.reply]), CASES), switched, baseline=run(None, CASES)
    )
    s.commons.save()
    stored = json.loads((tmp_path / "inventory.json").read_text())["records"][k]
    assert stored["intervention"]["edits"][0]["schedule"][0] == []
    assert stored["result"]["exposure"][0]["unpushed"] == 1


def test_observation_can_keep_every_position_and_choose_them_per_case(tmp_path):
    _, _, run = start(tmp_path)
    lengths = [run.prompt(c)[1] for c in CASES]
    every = run.observe(CASES, ["a#0"], where=when.prompt, average=False)["a#0"]
    assert every[:, 0].tolist() == [i for n in lengths for i in range(n)]
    where = [when.positions(("prompt", i, i + 1)) for i in range(3)]
    assert run.observe(CASES, ["a#0"], where=where)["a#0"][:, 0].tolist() == [0, 1, 2]


# Screens through the runner

margin = discovery.Assay("margin", "1", "nats", lambda c, x: sum(x["logp"][0]) - sum(x["logp"][1]))
AIM = [dict(id=f"t{i}", turns=[f"case {i}"], continuations=["a", "b"]) for i in range(3)]
KEEP = [dict(id=f"k{i}", turns=[f"KEEP {i}"], continuations=["a", "b"]) for i in range(2)]
LABELS, GROUPS = np.tile([True, False], 16), np.arange(32) // 4
NAMES = ("inert#0", "broad#0", "driver#0")


def screening(folder, labels=LABELS, **options):
    """Three equally readable sites. One drives the target, one drives everything, one does nothing."""
    plant, s, run = start(folder, **options)
    plant.drive = {"inert#0": 0, "broad#0": 2, "driver#0": 1}
    plant.keep = {"inert#0": 0, "broad#0": 3, "driver#0": 0.1}
    rng, sites = np.random.default_rng(0), {}
    for name in NAMES:
        x = rng.normal(size=(32, 4)) * 0.2
        x[:, 0] += np.where(LABELS, 1, -1)
        sites[name] = x
    ids = s.contrast(sites, labels, GROUPS, concept="on", split="discovery")

    def screen(candidates, **more):
        given = dict(run=run, target=AIM, protected=KEEP, assay=margin, fraction=0.5, operation="add")
        k = s.screen(candidates, split="discovery", **(given | more))
        return s.commons.records[k]

    return plant, s, ids, screen


def test_a_screen_runs_through_the_runner(tmp_path):
    plant, s, ids, screen = screening(tmp_path)
    r = screen(ids, schedule=when.prompt)
    assert [c["site"] for c in r.result["ranked"]] == ["driver#0", "broad#0"]
    assert [c["id"] for c in r.result["failed"]] == ids[:1] and r.intervention["schedule"] == [
        list(x) for x in when.prompt.intervals
    ]
    assert "xploratory" in " ".join(r.limitations)
    assert (
        s.commons.costs()["run"]["passes"]
        == plant.passes
        == sum(c["passes"] for c in s.commons.costs().values())
    )


def test_an_assay_where_lower_is_better_is_turned_around(tmp_path):
    _, _, ids, screen = screening(tmp_path)
    against = discovery.Assay("against", "1", "nats", lambda c, x: -margin(c, x), better="lower")
    assert [c["site"] for c in screen(ids, assay=against).result["ranked"]] == ["driver#0", "broad#0"]


def test_leverage_ranks_the_strong_indiscriminate_writer_first_and_flags_it(tmp_path):
    _, s, ids, screen = screening(tmp_path)
    for options in ({}, dict(protected=None)):
        r = screen(ids, objective="leverage", **options)
        assert [c["site"] for c in r.result["ranked"]] == ["broad#0", "driver#0"]
        assert all(c["deployable"] == "unproven" for c in r.result["ranked"])
    with pytest.raises(ValueError, match="protected"):
        screen(ids, protected=None)
    with pytest.raises(ValueError, match="objective"):
        screen(ids, objective="fame")


def test_a_group_of_sites_is_one_candidate_with_the_same_shuffle_everywhere(tmp_path):
    plant, s, ids, screen = screening(tmp_path)
    pushed, steer = [], plant.steer
    plant.steer = lambda edits: (pushed.append([(e[0], e[1], e[2]) for e in edits]), steer(edits))[1]
    r = screen([[ids[0], ids[2]], ids[1]])
    assert r.result["ranked"][0]["id"] == [ids[0], ids[2]]
    assert r.result["ranked"][0]["site"] == "inert#0 + driver#0"
    groups = [p for p in pushed if len(p) == 2]
    arrays = []
    for k in (ids[0], ids[2]):
        with s.commons.record_arrays(k) as d:
            arrays.append(dict(d))
    assert np.array_equal(arrays[0]["draws"], arrays[1]["draws"])
    seen = {tuple(np.round(np.r_[a[1], b[1]], 4)) for a, b in groups}
    for i in range(8):
        want = np.r_[arrays[0]["shuffled"][i], arrays[1]["shuffled"][i]]
        assert any(np.allclose(want, x, atol=1e-3) for x in seen)
    assert len(seen) == 9
    # A joint result says nothing about its members alone.
    assert {c["site"]: c["controllable"] for c in s.rank_candidates()}["inert#0"] is None


def test_members_with_different_shuffles_are_refused(tmp_path):
    _, s, ids, screen = screening(tmp_path)
    x = np.random.default_rng(1).normal(size=(16, 4)) + np.outer(np.where(LABELS[:16], 1, -1), AXIS)
    other = s.contrast({"other#0": x}, LABELS[:16], GROUPS[:16], concept="on", split="discovery")
    with pytest.raises(ValueError, match="same shuffles"):
        screen([[ids[0], *other]])


def test_a_null_screen_faces_the_true_controls_and_flags_an_inverse(tmp_path):
    plant, s, ids, screen = screening(tmp_path)
    screen(ids)
    used = plant.passes
    fake = discovery.shuffled_labels(LABELS, GROUPS, seed=3)
    sites = {}
    rng = np.random.default_rng(0)
    for name in NAMES:
        x = rng.normal(size=(32, 4)) * 0.2
        x[:, 0] += np.where(LABELS, 1, -1)
        sites[name] = x
    null = s.contrast(sites, fake, GROUPS, concept="null", split="discovery")
    null[1:2] = s.contrast({NAMES[1]: sites[NAMES[1]]}, ~LABELS, GROUPS, concept="null", split="discovery")
    r = screen(null, reference=ids)
    assert r.result["flagged"] == ["broad#0"] and r.result["overlap"]["broad#0"] == pytest.approx(-1)
    # Controls and unedited runs are read from disk. Only the three null directions run.
    assert plant.passes - used == 3 * (len(AIM) + len(KEEP))
    with pytest.raises(ValueError, match="same sites"):
        screen(null, reference=ids[::-1])


def test_an_interrupted_screen_resumes_after_the_last_candidate(tmp_path):
    whole = screening(tmp_path / "whole")
    expected = whole[3](whole[2]).result["ranked"]
    plant, s, ids, screen = screening(tmp_path / "part")
    now = [0.0]
    s.budget = discovery.Budget(10, clock=lambda: now[0], started=0.0)
    score = plant.score

    def slow(*args, **options):
        now[0] = 20.0 if plant.passes >= 50 else 0.0
        return score(*args, **options)

    plant.score = slow
    partial = screen(ids)
    assert partial.result["unscreened"] == ids[1:] or partial.result["unscreened"] == ids[2:]
    before = plant.passes
    plant, s, again, screen = screening(tmp_path / "part")
    done = screen(again)
    assert done.result["unscreened"] == [] and before + plant.passes == whole[0].passes
    assert [(c["site"], c["change"]) for c in done.result["ranked"]] == [
        (c["site"], c["change"]) for c in expected
    ]
    known = plant.passes
    screen(again)
    assert plant.passes == known


def test_a_schedule_that_cannot_reach_the_score_stops_the_screen(tmp_path):
    _, _, ids, screen = screening(tmp_path)
    with pytest.raises(ValueError, match="not testable"):
        screen(ids, schedule=when.reply)


def test_ranking_can_be_limited_to_one_schedule(tmp_path):
    _, s, ids, screen = screening(tmp_path)
    screen(ids, schedule=when.prompt)
    assert [c["controllable"] for c in s.rank_candidates(schedule=when.prompt)] == [True, True, False]
    assert [c["controllable"] for c in s.rank_candidates(schedule=when.always)] == [None] * 3


def test_control_labels_are_balanced_and_recorded(tmp_path):
    _, s, ids, _ = screening(tmp_path)
    with s.commons.record_arrays(ids[0]) as d:
        assert ((d["draws"] == LABELS).sum(1) == 16).all() and d["shuffled"].shape == (8, 4)
    assert s.commons.records[ids[0]].conditions["shuffle_agreement"] == [0.5, 0.5]


# From a screen to an adapter


def test_a_screened_result_becomes_an_adapter_without_copied_values(tmp_path):

    _, s, run = start(tmp_path)
    rng = np.random.default_rng(0)
    x = {f"linear_attn_out-{n}#0": rng.normal(size=(32, 4)) * 0.2 for n in (3, 5)}
    for v in x.values():
        v[:, 0] += np.where(LABELS, 1, -1)
    ids = s.contrast(x, LABELS, GROUPS, concept="on", split="discovery")
    k = s.screen(
        [ids], run=run, target=AIM, protected=KEEP, assay=margin, fraction=0.5, split="discovery",
        operation="add", objective="leverage",
    )  # fmt: skip
    edits = lab.selected(s.commons, k)
    assert [e.site for e in edits] == list(x)
    inputs = {f"final_output-{n}#0": rng.normal(size=(40, 6)) + 3 for n in (3, 5)}
    path = tmp_path / "a.gguf"
    path.write_bytes(lab.export(edits, inputs))
    factors = read_lora(path.read_bytes())[1]
    assert {k.split(".weight")[0] for k in factors} == {"blk.3.ssm_out", "blk.5.ssm_out"}
    for e, n in zip(edits, (3, 5), strict=True):
        a, b = (factors[f"blk.{n}.ssm_out.weight.lora_{x}"] for x in "ab")
        push = inputs[f"final_output-{n}#0"] @ a.T @ b.T
        assert np.allclose(push.mean(0), e.strength * e.direction, rtol=0.1, atol=0.02)


def test_only_what_an_adapter_can_express_is_exported():
    rows = {"final_output-3#0": np.ones((4, 6))}
    site = "linear_attn_out-3#0"
    for edit in (
        Edit("hc_mixed-3#0", AXIS, 1.0),
        Edit(site, AXIS, 1.0, operation="project"),
        Edit(site, AXIS, 1.0, schedule=when.reply),
    ):
        with pytest.raises(ValueError, match="adapter"):
            lab.export([edit], rows)


def test_the_model_is_identified_by_every_shard_and_hashed_once(tmp_path, monkeypatch):
    import subprocess
    from types import SimpleNamespace

    from aivudu.resources import digest

    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="", stderr="version: 9 (build 1)\n")
    )
    shards = [tmp_path / f"m-Q5_K_M-0000{i}-of-00002.gguf" for i in (1, 2)]
    for i, p in enumerate(shards):
        p.write_bytes(bytes([i]))
    probe = tmp_path / "probe.cpp"
    probe.write_text("a")
    first = lab.target(shards[0], [probe], tmp_path / "commons")
    assert first.checkpoint == "+".join(map(digest, shards)) and first.quantization == "Q5_K_M"
    assert first.runtime == "version: 9 (build 1) Metal"
    monkeypatch.setattr(lab, "digest", lambda p: "probe" if p == probe else pytest.fail("hashed twice"))
    assert lab.target(shards[0], [probe], tmp_path / "commons").checkpoint == first.checkpoint


def test_a_session_that_cannot_log_is_refused_before_any_model_time(tmp_path):
    _, session, _ = start(tmp_path)
    with pytest.raises(ValueError, match="provenance"):
        Runner(replace(session, provenance={}))


# Lessons from the exit test


def timed(plant, scale=1.0):
    """A plant whose clock follows the measured rates, for a machine that is scale times slower."""
    score, generate = plant.score, plant.generate

    def charge(mode, passes, tokens):
        a, b = lab.RATES[mode]
        plant.passes = charge.passes = getattr(charge, "passes", 0) + passes
        plant.tokens += tokens
        plant.seconds += scale * (a * passes + b * tokens)

    def slow_score(prefix, alternatives, **options):
        out = score(prefix, alternatives, **options)
        long = sum(len(a) > 1 for a in alternatives)
        charge("scored", 1 + long, len(prefix) + sum(len(a) - 1 for a in alternatives))
        return out

    def slow_generate(prompts, limit, **options):
        out = generate(prompts, limit, **options)
        n = sum(len(r["out"]) for r in out)
        charge("greedy", n, sum(map(len, prompts)) + n - len(prompts))
        return out

    plant.score, plant.generate = slow_score, slow_generate


@pytest.mark.parametrize("extra", [{}, dict(continuations=["ab", "cde", "f"])])
def test_a_run_can_be_priced_before_it_is_paid_for(tmp_path, extra):
    plant, s, run = start(tmp_path)
    timed(plant, scale=3.0)
    cases = [dict(c, **extra) for c in CASES]
    guess = run.estimate(None, cases)
    assert plant.passes == 0 and guess["seconds"] > 0 and not guess["calibrated"]
    run(None, cases)
    assert plant.seconds == pytest.approx(3 * guess["seconds"])
    before = plant.seconds
    better = run.estimate(push(), cases)
    assert better["calibrated"] and not better["reused"]
    run(push(), cases)
    assert plant.seconds - before == pytest.approx(better["seconds"])
    assert run.estimate(push(), cases) == dict(seconds=0.0, calibrated=True, reused=True)
    with pytest.raises(ValueError, match="exceeds"):
        run.estimate(None, [dict(id="a", turns=["x" * 300])])


def test_failed_candidates_say_how_near_they_came(tmp_path):
    _, _, ids, screen = screening(tmp_path)
    r = screen(ids, ratio=1000.0)
    rows = {c["site"]: c for c in r.result["failed"]}
    assert r.status == "failed" and r.result["ranked"] == [] and set(rows) == set(NAMES)
    assert rows["inert#0"]["change"] == 0 and "no larger" in rows["inert#0"]["reason"]
    driver = rows["driver#0"]
    assert driver["change"] > driver["control"] > 0 and driver["id"] == ids[2]
    assert "1000 times" in driver["reason"] and driver["selectivity"] > 0
    assert all(c["control"] < c["change"] / 3 for c in screen(ids).result["ranked"])


def test_a_push_the_wrong_way_is_named_as_such(tmp_path):
    _, _, ids, screen = screening(tmp_path, labels=~LABELS)
    failed = {c["site"]: c for c in screen(ids).result["failed"]}
    assert failed["driver#0"]["change"] < 0 and "wrong way" in failed["driver#0"]["reason"]


def test_an_adapter_can_stay_quiet_where_it_is_told_to():
    rng = np.random.default_rng(0)
    name, site = "final_output-3#0", "linear_attn_out-3#0"
    fire, quiet = rng.normal(size=(2, 60, 12)) * 0.2
    fire[:, 0] += 2
    quiet[:, 1] += 2
    fire[:, 2] += 1
    quiet[:, 2] += 1
    edit = Edit(site, AXIS, 2.0)
    always = lab.drive(lab.export([edit], {name: np.vstack([fire, quiet])}), {name: quiet})
    data = lab.export([edit], {name: fire}, quiet={name: quiet})
    on, off = (lab.drive(data, {name: x})[site] for x in (fire, quiet))
    assert always[site].mean() > 0.8 and on.mean() > 0.8 and abs(off).mean() < 0.2
    with pytest.raises(ValueError, match="quiet"):
        lab.export([edit], {name: fire}, quiet={})


def test_each_quiet_set_can_count_as_much_as_the_firing_rows():
    rng, name = np.random.default_rng(0), "final_output-3#0"
    fire, few, many = (rng.normal(size=(n, 6)) + 4 * np.eye(6)[i] for i, n in enumerate((40, 5, 400)))
    edit = Edit("linear_attn_out-3#0", AXIS, 2.0)
    sets = [{name: few}, {name: many}]
    even = lab.export([edit], {name: fire}, quiet=sets, balance=True)
    # The same request by hand, with every set scaled to the weight of the firing rows.
    scaled = np.vstack([np.sqrt(len(fire) / len(x)) * x for x in (few, many)])
    byhand = lab.export([edit], {name: fire}, quiet={name: scaled})
    a, b = (lab.drive(x, {name: fire})[edit.site] for x in (even, byhand))
    np.testing.assert_allclose(a, b, atol=1e-5)
    pooled = lab.export([edit], {name: fire}, quiet={name: np.vstack([few, many])})
    apart = lab.export([edit], {name: fire}, quiet=sets)
    assert pooled == apart


def test_a_fitted_detector_is_reused_for_other_strengths_directions_and_sites():
    rng, names = np.random.default_rng(0), ["final_output-3#0", "final_output-5#0"]
    inputs = {n: rng.normal(size=(40, 6)) + 2 for n in names}
    edits = [Edit(f"linear_attn_out-{n}#0", AXIS, 1.0) for n in (3, 5)]
    fitted = lab.export(edits, inputs)
    stronger = [replace(e, strength=2.5) for e in edits]
    assert lab.export(stronger, like=fitted) == lab.export(stronger, inputs)
    turned = [replace(edits[1], direction=np.eye(4)[2])]
    assert lab.export(turned, like=fitted) == lab.export(turned, inputs)
    with pytest.raises(ValueError, match="linear_attn_out-7"):
        lab.export([Edit("linear_attn_out-7#0", AXIS, 1.0)], like=fitted)
    for bad in (dict(), dict(inputs=inputs, like=fitted)):
        with pytest.raises(ValueError, match="either"):
            lab.export(edits, **bad)


def test_several_regions_are_read_in_one_pass_per_case(tmp_path):
    plant, _, run = start(tmp_path)
    cases = [dict(c, reply="ok!") for c in CASES]
    where = dict(last=when.prompt_last, reply=when.reply, late=[when.after(1), when.never, when.never])
    found = run.observe(cases, ["a#0"], where=where, average=False)
    assert plant.passes == 3
    for k in ("last", "reply"):
        alone = run.observe(cases, ["a#0"], where=where[k], average=False)
        assert np.array_equal(found[k]["a#0"], alone["a#0"])
    assert found["late"]["a#0"][:, 1].tolist() == list(b"k!")
    spent = plant.passes
    assert np.array_equal(
        run.observe(cases, ["a#0"], where=where, average=False)["late"]["a#0"], found["late"]["a#0"]
    )
    assert plant.passes == spent
    with pytest.raises(ValueError, match="late"):
        run.observe(cases, ["a#0"], where=dict(where, late=when.never), average=False)
    with pytest.raises(ValueError, match="position"):
        run.observe(cases, ["a#0"], where=where)


def test_named_regions_divide_a_whole_conversation(tmp_path):
    _, _, run = start(tmp_path)
    for system in ("", "Be brief."):
        ids, length = run.prompt(dict(id="a", turns=["hi"], system=system))
        total, text = length + 3, bytes(ids).decode()
        found = {k: v.positions(length, total) for k, v in run.regions(system=system).items()}
        assert sorted(sum(found.values(), [])) == list(range(total))
        said = {k: "".join(text[p] for p in v if p < length) for k, v in found.items()}
        assert said["message"] == "<|im_start|>user\nhi<|im_end|>\n"
        assert said["opening"] == "<|im_start|>assistant\n<think></think>" and said["reply"] == ""


def test_observation_can_run_under_an_adapter(tmp_path):
    plant, _, run = start(tmp_path / "commons")
    path = tmp_path / "a.gguf"
    path.write_bytes(b"one")
    run.observe(CASES, ["a#0"])
    run.observe(CASES, ["a#0"], adapters=[path])
    assert plant.passes == 6 and plant.contexts[-1]["adapter"] == [path]
    run.observe(CASES, ["a#0"], adapters=[path])
    assert plant.passes == 6


def test_a_prompt_only_arm_is_paired_when_the_varied_key_is_named(tmp_path):
    _, s, run = start(tmp_path)
    base, prompted = run(None, CASES), run(None, [dict(c, system="Say ON.") for c in CASES])
    with pytest.raises(ValueError, match="vary"):
        s.evaluate(prompted, switched, baseline=base)
    r = s.commons.records[s.evaluate(prompted, switched, baseline=base, vary=("system",))]
    assert r.result["counts"]["paired"] == 3 and r.conditions["varied"] == ["system"]
    other = run(None, [dict(c, system="Say ON.", turns=["x" + c["turns"][0]]) for c in CASES])
    with pytest.raises(ValueError, match="same cases"):
        s.evaluate(other, switched, baseline=base, vary=("system",))


def test_drive_is_read_while_the_adapter_runs(tmp_path):
    plant, _, run = start(tmp_path / "commons")
    name, site = "final_output-3#0", "linear_attn_out-3#0"
    path = tmp_path / "a.gguf"
    path.write_bytes(lab.export([Edit(site, AXIS, 1.0)], {name: np.array([[1.0, 100.0], [2.0, 100.0]])}))
    cases = [dict(c, reply="ok!") for c in CASES]
    rows = run.observe(cases, [name], where=when.reply, average=False)
    wanted = lab.drive(path.read_bytes(), rows)[site].mean()
    assert run.drive(path, cases) == {site: pytest.approx(wanted)}
    assert plant.contexts[-1]["adapter"] == [path]


# Raw rows, reasoning and detectors


def test_raw_rows_can_be_used_without_saving_them(tmp_path):
    plant, s, run = start(tmp_path)
    kept = run.observe(CASES, ["a#0"], average=False, save=False)
    assert not list(tmp_path.glob("*.npz")) and s.commons.costs()["observe"]["passes"] == 3
    again = run.observe(CASES, ["a#0"], average=False)
    assert plant.passes == 6 and np.array_equal(kept["a#0"], again["a#0"]) and list(tmp_path.glob("*.npz"))
    run.observe(CASES, ["a#0"], average=False, save=False)
    assert plant.passes == 6  # Saved rows are still read back


def test_reasoning_is_part_of_the_prompt_and_of_the_run(tmp_path):
    _, _, off = start(tmp_path)
    _, _, low = start(tmp_path, reasoning="low")
    ids, length = low.prompt(CASES[0])
    text = bytes(ids).decode()
    assert "Reasoning effort is set to low." in text and text.endswith("<|im_start|>assistant\n<think>")
    assert length == len(ids) and lab.render(["a"]) == lab.render(["a"], reasoning="off")
    assert not (off(None, CASES).reused or low(None, CASES).reused)
    for bad in (lambda: start(tmp_path, reasoning="medium"), lambda: lab.render(["a"], reasoning="on")):
        with pytest.raises(ValueError, match="xhigh"):
            bad()


def test_thinking_is_kept_apart_from_the_reply(tmp_path):
    plant, _, run = start(tmp_path, reasoning="low")
    said = iter(["hm, 2 + 2</think>4", "never finished", "</think>5"])
    plant.generate = lambda prompts, limit, **k: [
        dict(out=[1], stopped=True, text=next(said)) for _ in prompts
    ]
    rows = run(None, CASES).rows
    assert [(r["thinking"], r["text"]) for r in rows] == [
        ("hm, 2 + 2", "4"),
        ("never finished", ""),
        ("", "5"),
    ]


def test_a_given_reply_follows_its_thinking(tmp_path):
    _, _, run = start(tmp_path, reasoning="low")
    case = dict(id="a", turns=["hi"], thinking="hm", reply="ok!")
    rows = run.observe([case], ["a#0"], where=when.reply, average=False)["a#0"]
    assert bytes(rows[:, 1].astype(int).tolist()).decode() == "hm</think>ok!"
    opening = run.regions()["opening"]
    ids, length = run.prompt(dict(id="a", turns=["hi"]))
    assert (
        bytes(ids[p] for p in opening.positions(length, length)).decode() == "<|im_start|>assistant\n<think>"
    )
    # A supplied start of the reply, or texts to score, also come after the thinking.
    for extra in (dict(prefix="Sure"), dict(continuations=["a"])):
        ids, length = run.prompt(dict(id="a", turns=["hi"], **extra))
        assert bytes(ids[length:]).decode() == "</think>" + extra.get("prefix", "")


class Regions(Plant):
    """Every token of the prompt, reply or a guarded reply points along its own axis, with some noise."""

    def trace(self, ids):
        self.passes += 1
        text = bytes(ids).decode()
        start = text.rindex("</think>") + len("</think>")
        axis = np.array([0 if i < start else 2 if "guard" in text else 1 for i in range(len(ids))])
        rows = np.random.default_rng(len(ids)).normal(size=(len(ids), 8)) + 6 * np.eye(8)[axis]
        return {k: rows.astype("f4").reshape(-1) for k in self.wanted}


def fitting(tmp_path, count=20, on=("reply",), **options):
    _, session, run = start(tmp_path)
    run.lab = session.meter = plant = Regions()
    talk = [dict(id=f"t{i}", turns=[f"talk {i}"], reply="yes " * (1 + i % 3)) for i in range(count)]
    guard = [dict(id=f"g{i}", turns=[f"guard {i}"], reply="copied") for i in range(count)]
    at = run.regions()
    where = dict(
        reply=[at["reply"]] * count + [when.never] * count,
        prompt=at["message"],
        guard=[when.never] * count + [at["reply"]] * count,
    )
    edits = [Edit("linear_attn_out-3#0", AXIS, 2.0)]
    return plant, session, edits, run.fit(edits, talk + guard, where, on=on, **options)


def test_a_detector_is_checked_on_cases_left_out_of_the_fit(tmp_path):
    plant, s, edits, found = fitting(tmp_path)
    [drive] = found.drive.values()
    assert drive["reply"] == pytest.approx(1) and max(abs(drive[k]) for k in ("prompt", "guard")) < 0.1
    assert found.held == 8 and plant.passes == 40  # Every fifth of 40 cases, one pass each
    assert not [p for p in tmp_path.glob("*.npz") if p.stat().st_size > 20_000]
    # Other strengths reuse the detector, with its scale.
    double = lab.export([replace(edits[0], strength=4.0)], like=found.adapter)
    a, b = (read_lora(x)[1]["blk.3.ssm_out.weight.lora_b"] for x in (found.adapter, double))
    assert np.allclose(2 * a, b)
    [(_, r)] = s.commons.find(subject=dict(operation="fit"))
    assert r.result["drive"] == found.drive


def test_a_fit_is_reused_without_the_model(tmp_path):
    first = fitting(tmp_path)
    plant, *_, again = fitting(tmp_path)
    assert plant.passes == 0 and again.adapter == first[-1].adapter and again.drive == first[-1].drive


def test_related_cases_are_held_out_together(tmp_path, monkeypatch):
    seen = []
    original = Runner.observe
    monkeypatch.setattr(
        Runner, "observe", lambda self, cases, *a, **k: seen.append(cases) or original(self, cases, *a, **k)
    )
    _, session, run = start(tmp_path)
    run.lab = session.meter = Regions()
    cases = [
        dict(id=f"{i}-{j}", pair=i, turns=[f"talk {i} {j}"], reply="yes") for i in range(10) for j in "ab"
    ]
    at = run.regions()
    edits = [Edit("linear_attn_out-3#0", AXIS, 2.0)]
    run.fit(edits, cases, dict(reply=at["reply"], prompt=at["message"]), on=["reply"], by="pair")
    train, held = ({c["pair"] for c in x} for x in seen)
    assert held == {0, 5} and not train & held


def test_a_fit_that_cannot_be_checked_is_refused(tmp_path):
    for bad, message in ((dict(on=["speech"]), "speech"), (dict(on=[]), "region"), (dict(hold=1), "hold")):
        with pytest.raises(ValueError, match=message):
            fitting(tmp_path, **bad)
    with pytest.raises(ValueError, match="guard"):
        fitting(tmp_path, count=2)  # No guarded case is held out


# Prompts and sampling as a server gives them

SERVED = (
    "<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n[]<|im_end|>\n"
    "<|im_start|>system\nBe kind.<|im_end|>\n"
    "<|im_start|>user\nfirst<|im_end|>\n<|im_start|>assistant\n<think></think>yes<|im_end|>\n"
    "<|im_start|>user\nlook it up<|im_end|>\n<|im_start|>assistant\n<think></think><tool_call><|im_end|>\n"
    "<|im_start|>tool\nfound\n<|im_end|>\n<|im_start|>assistant\n<think></think>"
)


def test_a_long_context_is_allowed_up_to_what_the_probe_accepts(tmp_path):
    _, _, run = start(tmp_path, length=8192, slots=1)
    assert len(run(None, [dict(id="a", turns=["x" * 5000])]).rows) == 1
    with pytest.raises(ValueError, match="8192"):
        start(tmp_path, length=8193)
    _, _, run = start(tmp_path, length=8192)
    with pytest.raises(ValueError, match="2048"):
        run(None, [dict(id="a", turns=["x"], continuations=["y" * 2050])])


def test_a_rendered_prompt_is_used_as_it_is(tmp_path):
    _, _, run = start(tmp_path, length=1024)
    ids, length = run.prompt(dict(id="a", rendered=SERVED, prefix="Sure"))
    assert bytes(ids).decode() == SERVED + "Sure" and length == len(SERVED)
    assert not run(None, [dict(id="a", rendered=SERVED)]).reused
    assert run(None, [dict(id="a", rendered=SERVED, turns=["a label"])]).reused


@pytest.mark.parametrize(
    "case, options, message",
    [
        (dict(rendered=SERVED, system="Be kind."), {}, "system"),
        (dict(rendered=SERVED), dict(reasoning="low"), "ending"),
        (dict(rendered=SERVED.removesuffix("</think>")), {}, "ending"),
        (
            dict(rendered=SERVED.removesuffix("</think>").replace("to off", "to high")),
            dict(reasoning="low"),
            "high",
        ),
    ],
)
def test_a_rendered_prompt_must_match_the_runner(tmp_path, case, options, message):
    _, _, run = start(tmp_path, length=1024, **options)
    with pytest.raises(ValueError, match=message):
        run.prompt(dict(case, id="a"))


def test_regions_follow_the_turns_of_each_case(tmp_path):
    _, _, run = start(tmp_path, length=1024)
    cases = [
        dict(id="a", rendered=SERVED),
        dict(id="b", turns=["one", "two", "three"]),
        dict(id="c", turns=["hi"]),
    ]
    at = run.regions(cases)
    assert set(at) == {"system", "history", "message", "calls", "opening", "reply"}

    def text(name, i):
        ids, length = run.prompt(cases[i])
        return bytes(ids[p] for p in at[name][i].positions(length, length)).decode()

    assert "".join(text(k, 0) for k in ("system", "history", "message", "calls", "opening")) == SERVED
    assert text("system", 0).endswith("Be kind.<|im_end|>\n") and "yes" in text("history", 0)
    assert text("message", 0) == "<|im_start|>user\nlook it up<|im_end|>\n" and "found" in text("calls", 0)
    assert "one" in text("history", 1) and "three" in text("message", 1) and not text("calls", 1)
    # One turn has the same regions as before, and names no region that every case lacks.
    alone = run.regions([cases[2]])
    size = run.prompt(cases[2])[1]
    assert set(alone) == set(run.regions())
    for k, schedule in run.regions().items():
        assert alone[k][0].positions(size, size + 3) == schedule.positions(size, size + 3)
    with pytest.raises(ValueError, match="user turn"):
        run.regions([dict(id="a", rendered="<|im_start|>assistant\n<think></think>")])


class Dice(Plant):
    """Replies ON or off by the seed of each case."""

    calls = ()

    def generate(self, prompts, limit, *, prompt_lengths=None, sampling=None, seeds=None):
        self.calls = [*self.calls, (sampling, seeds)]
        rows = super().generate(prompts, limit, prompt_lengths=prompt_lengths)
        return [dict(r, text="ON" if s % 2 else "off") for r, s in zip(rows, seeds, strict=True)]


def dice(folder, **options):
    _, session, _ = start(folder)
    session.meter = plant = Dice()
    options = dict(dict(slots=4, length=256, limit=5, temperature=0.8), **options)
    return plant, session, Runner(session, **options)


def test_each_case_and_sample_has_its_own_seed_whatever_its_neighbours(tmp_path):
    plant, _, run = dice(tmp_path, samples=3, top_k=40, top_p=0.95, min_p=0.05, seed=7)
    assert run.estimate(None, CASES)["seconds"] == pytest.approx(
        3 * run.estimate(None, CASES[:1])["seconds"], rel=0.1
    )
    whole = run(None, CASES)
    assert plant.calls[0][0] == dict(temperature=0.8, top_k=40, top_p=0.95, min_p=0.05)
    seeds = plant.calls[0][1]
    assert len(set(seeds)) == 9 and all(0 <= s < 0xFFFFFFFF for s in seeds)
    assert [(c["id"], c["sample"]) for c in whole.cases[:4]] == [("c0", 0), ("c0", 1), ("c0", 2), ("c1", 0)]
    run(None, CASES[1:])
    run(push(), CASES)
    assert plant.calls[1][1] == seeds[3:] and plant.calls[2][1] == seeds


def test_every_sampling_setting_is_part_of_the_saved_run(tmp_path):
    settings = dict(temperature=0.8, top_k=40, top_p=0.95, min_p=0.05, seed=7, samples=2)
    assert not dice(tmp_path, **settings)[-1](None, CASES).reused
    assert dice(tmp_path, **settings)[-1](None, CASES).reused
    for change in (
        dict(temperature=0.7),
        dict(top_k=20),
        dict(top_p=0.9),
        dict(min_p=0.0),
        dict(seed=8),
        dict(samples=3),
    ):
        plant, session, run = dice(tmp_path, **(settings | change))
        done = run(None, CASES)
        assert not done.reused, change
    assert session.commons.records[done.id].conditions["sampling"] == settings | change
    # Greedy runs keep the plain call and ignore the other settings.
    assert not start(tmp_path)[-1](None, CASES).reused
    assert start(tmp_path, top_k=40, seed=3)[-1](None, CASES).reused


@pytest.mark.parametrize(
    "bad",
    [dict(temperature=-1), dict(top_p=0), dict(min_p=2), dict(samples=0), dict(temperature=0, samples=2)],
)
def test_sampling_settings_that_cannot_work_are_refused(tmp_path, bad):
    with pytest.raises(ValueError, match="sampl"):
        dice(tmp_path, **bad)


def test_schedules_by_case_reach_every_sample(tmp_path):
    _, _, run = dice(tmp_path, samples=2)
    seen = run(push([when.prompt, when.never, when.prompt_last]), CASES).exposures
    assert [e.prompt > 0 for [e] in seen] == [True, True, False, False, True, True]
    assert seen[0] == seen[1]


def test_samples_of_one_question_are_not_independent_cases(tmp_path):
    _, s, run = dice(tmp_path, samples=4)
    base, pushed = run(None, CASES), run(push(), CASES)
    r = s.commons.records[s.evaluate(pushed, switched, baseline=base)]
    assert r.result["counts"] == dict(cases=3, eligible=3, samples=12, paired=3, truncated=12)
    assert r.conditions["cases"] == 3
    rows = np.array([switched(c, x) for c, x in zip(base.cases, base.rows, strict=True)])
    change = rows.reshape(3, 4).mean(1)
    whole = s.commons.records[s.evaluate(base, switched)]
    assert whole.result["mean"] == pytest.approx(change.mean())
    # Screens and removals get one outcome per question.
    outcomes = run.effect(CASES, switched)("site#0", AXIS, 1.0)
    assert outcomes == pytest.approx(change.tolist())


def test_sampled_replies_can_be_observed_with_their_question(tmp_path):
    _, _, run = dice(tmp_path, samples=2)
    said = run(None, CASES)
    replied = [dict(c, reply=r["text"]) for c, r in zip(said.cases, said.rows, strict=True)]
    assert run.observe(replied, ["a#0"], where=when.reply)["a#0"].shape[0] == 6
    with pytest.raises(ValueError, match="unique"):
        run(None, said.cases)
