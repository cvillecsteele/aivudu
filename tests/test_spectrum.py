"""Offline tests of the public preservation protocol and bridge."""

import json
from dataclasses import replace

import numpy as np
import pytest

from aivudu import InterferenceSpectrum, spectrum
from aivudu.latch import Register
from aivudu.resources import digest
from aivudu.spectrum import Case, Observation, StateCheck

REGISTER = Register(38, 29, 55, 73)
SIMPLE = Case("copy", "fidelity", "Copy exactly: ok", "ok")


def observation(text, *, state=None):
    return Observation(text, True, 4, (int(text == "ok"), 2), state=state)


def edit(tmp_path, name="adapter"):
    path = tmp_path / name
    path.write_text(name)
    return path


def test_exact_preservation_is_conditional_and_recoveries_do_not_cancel_losses(tmp_path):
    cases = tuple(replace(SIMPLE, name=n) for n in ("loss", "recovery", "wrong", "keep"))
    calls = []

    def run(path, cases):
        calls.append(path)
        answers = ("ok", "bad", "bad", "ok") if path is None else ("bad", "ok", "bad", "ok")
        return map(observation, answers)

    panel = InterferenceSpectrum(run, "toy", cases)
    ref = panel.baseline()
    a, b = edit(tmp_path, "a"), edit(tmp_path, "b")
    result = panel.assess(a, reference=ref)
    assert result.adapter == digest(a) and result.reference is None
    assert result.summary()["regression_rate"] == 0.5
    assert result.summary()["max_kl"] is None
    assert result.by_dimension()["fidelity"] == dict(regression=1, recovery=1, base_failure=1, preserved=1)
    assert [r.case.name for r in result.regressions()] == ["loss"]
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False))["results"][1]["status"] == "recovery"
    panel.assess(b, reference=ref)
    assert calls == [None, a, b]
    for other in (
        replace(panel, target="changed"),
        replace(panel, cases=cases[::-1]),
        replace(panel, panel="v2"),
    ):
        with pytest.raises(ValueError, match="mismatch"):
            other.assess(a, reference=ref)
    assert calls == [None, a, b]


def test_contract_answers_are_checked_even_when_native_is_wrong(tmp_path):
    cases = (
        Case("trigger", "locality", "Open", "blue", "require", state=StateCheck(REGISTER, minimum=2)),
        Case(
            "negation",
            "locality",
            "Don't open",
            ("amber", "closed"),
            "require",
            state=StateCheck(REGISTER, maximum=1),
        ),
        Case("free", "function", "Say anything", role="observe"),
        Case("memory", "dynamics", "Retain state", role="require", state=StateCheck(REGISTER, minimum=2)),
    )

    def run(path, cases):
        if not path:
            return [observation("wrong", state=0)] * 4
        return [
            observation("blue", state=4),
            observation("closed", state=3),
            observation("ok"),
            observation("other", state=3),
        ]

    panel = InterferenceSpectrum(run, "toy", cases)
    report = panel.assess(edit(tmp_path), reference=panel.baseline())
    assert report.summary()["regression_rate"] is None
    assert report.summary()["violations"] == 1
    assert [r.case.name for r in report.state_violations()] == ["negation"]
    assert [r.status for r in report.results] == ["satisfied", "violation", "observed", "satisfied"]


@pytest.mark.parametrize("partial", [False, True])
def test_truncation_and_whitespace_are_not_exact(tmp_path, partial):
    good = observation("ok")
    bad = replace(good, stopped=False) if partial else replace(good, text="ok ")
    panel = InterferenceSpectrum(lambda p, c: [bad if p else good], "toy", (replace(SIMPLE, limit=2),))
    assert panel.assess(edit(tmp_path), reference=panel.baseline()).regressions()


def test_kl_stops_at_first_changed_token(tmp_path):
    x, y, z = np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([0.0, 1000.0])
    a = Observation("ok", True, 3, (0, 0, 0), (x, x, x))
    b = Observation("different", True, 3, (0, 1, 1), (x, y, z))
    panel = InterferenceSpectrum(lambda p, c: [b if p else a], "toy", (SIMPLE,))
    report = panel.assess(edit(tmp_path), reference=panel.baseline())
    assert report.results[0].first_change == 1
    assert report.summary()["max_kl"] == pytest.approx(np.tanh(0.5))


def test_composition_measures_each_direction_once(tmp_path):
    a, b, ab = [edit(tmp_path, n) for n in ("a", "b", "ab")]
    calls = []

    def run(path, cases):
        calls.append(path)
        return [observation("ok" if path == a else "bad"), observation("ok" if path in (b, ab) else "bad")]

    panel = InterferenceSpectrum(run, "toy", (SIMPLE, replace(SIMPLE, name="other")))
    reports = panel.composition(a, b, ab)
    assert calls == [None, a, b, ab]
    assert reports["a_to_ab"].reference == digest(a)
    assert reports["a_to_ab"].adapter == digest(ab)
    assert reports["a_to_ab"].summary()["regression_rate"] == 1
    assert reports["b_to_ab"].summary()["regression_rate"] == 0
    assert reports["base_to_ab"].summary()["regression_rate"] is None


def test_standard_panels_are_nested_and_contracts_checked():
    panels = [
        InterferenceSpectrum.standard(iter, target="mock", budget=b) for b in ("quick", "standard", "audit")
    ]
    assert [len(p.cases) for p in panels] == [8, 16, 32]
    assert all(p.cases == panels[-1].cases[: len(p.cases)] for p in panels)
    with pytest.raises(ValueError, match="unique"):
        InterferenceSpectrum.standard(iter, target="mock", contract=[SIMPLE])
    with pytest.raises(ValueError, match="budget"):
        InterferenceSpectrum.standard(iter, target="mock", budget="typo")
    with pytest.raises(ValueError):
        Case("a", "b", "c")
    with pytest.raises(ValueError):
        replace(SIMPLE, role="observe")
    with pytest.raises(ValueError):
        StateCheck(REGISTER, minimum=2, maximum=1)
    with pytest.raises(ValueError):
        StateCheck(REGISTER, minimum=float("nan"))


def test_bad_evidence_rejected():
    panel = InterferenceSpectrum(lambda p, c: [], "toy", (SIMPLE,))
    with pytest.raises(ValueError):
        panel.baseline()
    for obs in (replace(observation("ok"), logits=(np.array([0, np.nan]),)), observation("ok")):
        case = SIMPLE if obs.logits else replace(SIMPLE, state=StateCheck(REGISTER, maximum=1))
        with pytest.raises(ValueError):
            replace(panel, runner=lambda p, c, o=obs: [o], cases=(case,)).baseline()


def test_qwen_runner_resets_each_prompt_and_reads_before_generation():
    class Probe:
        def context(self, mode, adapter):
            assert mode == "observe" and adapter is None
            self.starts = 0

        def layer(self, layer):
            self.layer_id = layer

        def encode(self, text, *, prompt):
            assert prompt
            return (10, 11)

        def step(self, ids, *, start):
            assert tuple(ids) == ((10, 11) if start else (0,))
            self.starts += int(start)
            self.prefill = start
            return None, np.array([1.0, 0.0]) if start else np.array([0.0, 1.0])

        def piece(self, token):
            return (b"ok", False) if token == 0 else (b"<stop>", True)

        def dump(self):
            assert self.prefill and self.layer_id == 38
            return {"new_state": np.ones((4096, 128))}

    probe = Probe()
    contract = replace(SIMPLE, name="state", state=StateCheck(REGISTER, minimum=1))
    ref = InterferenceSpectrum(spectrum.qwen_runner(probe), "toy", (contract, SIMPLE)).baseline()
    assert probe.starts == 2 and probe.layer_id == -1
    assert ref.observations[0].state == 1
    assert all(o.text == "ok" and o.stopped for o in ref.observations)


def test_tokenization_mismatch_rejected_even_for_equal_length(tmp_path):
    def run(path, cases):
        ids = (1, 2, 3, 4) if path else (4, 3, 2, 1)
        return [replace(observation("ok"), prompt_ids=ids)]

    panel = InterferenceSpectrum(run, "toy", (SIMPLE,))
    with pytest.raises(ValueError, match="incompatible"):
        panel.assess(edit(tmp_path), reference=panel.baseline())


def test_offline_family_holdout_rescores_every_archived_case(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]

    def score(*args):
        return subprocess.run(
            [sys.executable, root / "examples/spectrum_report.py", *args],
            capture_output=True,
            text=True,
            cwd=tmp_path,
        )

    result = score()
    assert result.returncode == 0, result.stderr
    scores = json.loads(result.stdout)
    assert scores["quick"] == scores["random"]
    assert (
        scores["quick"]["loss"]
        == scores["quick"]["drift"]
        == {"adapters": {"hit": 1, "false_alarm": 1, "clear": 2}, "families": {"hit": 1, "clear": 2}}
    )
    lines = (root / "docs/spectrum-results/holdout.jsonl").read_text().splitlines()
    partial = tmp_path / "partial.jsonl"
    partial.write_text("\n".join(lines[:-1]))
    assert score(partial).returncode != 0
