"""When a push acts, and what it was exposed to. Runs without a model."""

import io
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aivudu import schedule as when

# Five prompt tokens (0-4), then reply tokens 0, 1, 2... at 5, 6, 7...
PROMPT = 5


@pytest.mark.parametrize(
    "schedule, expected",
    [
        (when.never, []),
        (when.always, [0, 1, 2, 3, 4, 5, 6, 7, 8]),
        (when.prompt, [0, 1, 2, 3, 4]),
        (when.prompt_body, [0, 1, 2, 3]),
        (when.prompt_last, [4]),
        (when.reply, [5, 6, 7, 8]),
        (when.after(0), [5, 6, 7, 8]),
        (when.after(2), [7, 8]),
        (when.after(4), []),
        (when.window(1, 3), [6, 7]),
        (when.window(2, 99), [7, 8]),
        (when.pulse("prompt", 1, 2), [1, 2]),
        (when.pulse("prompt", -2, 2), [3, 4]),
        (when.pulse("prompt", 3, 9), [3, 4]),
        (when.pulse("reply", 0, 1), [5]),
        (when.positions(("reply", 2, 3), ("prompt", 0, 1), ("prompt", 0, 2)), [0, 1, 7]),
    ],
)
def test_schedules_select_processed_tokens(schedule, expected):
    assert schedule.positions(PROMPT, 9) == expected


def test_a_prompt_push_never_enters_the_reply_and_a_reply_push_never_enters_the_prompt():
    for length in (1, 2, 7):
        assert max(when.prompt.positions(length, 20)) == length - 1
        assert min(when.reply.positions(length, 20)) == length
        body, last = when.prompt_body.positions(length, 20), when.prompt_last.positions(length, 20)
        assert body + last == when.prompt.positions(length, 20)


@pytest.mark.parametrize(
    "interval",
    [("later", 0, 1), ("reply", -1, None), ("reply", 0, -1), ("reply", 3, 3), ("reply", 0.5, 2)],
)
def test_invalid_intervals_are_rejected(interval):
    with pytest.raises(ValueError, match="interval"):
        when.positions(interval)


def test_schedules_have_a_stable_identity():
    a = when.positions(("reply", 2, 3), ("prompt", 0, 1))
    assert a == when.positions(("prompt", 0, 1), ("reply", 2, 3))
    assert when.Schedule(**json.loads(json.dumps(asdict(a)))) == a
    assert when.after(0) == when.reply
    assert len({when.always, when.prompt, when.reply, when.after(8), when.never}) == 5


def test_exposure_counts_pushes_by_phase():
    e = when.expose(when.positions(("prompt", 0, 2), ("reply", 1, None)), [(0, 2), (6, 8)], PROMPT, 8, 8)
    assert (e.prompt, e.reply, e.prompt_tokens, e.reply_tokens, e.skipped) == (2, 2, 5, 3, 0)
    assert e.testable


def test_a_reply_that_ends_early_has_zero_exposure_but_stays_testable():
    e = when.expose(when.after(8), [], PROMPT, 7, 20)
    assert (e.prompt, e.reply, e.skipped, e.testable) == (0, 0, 7, True)


def test_a_schedule_that_cannot_reach_a_scored_token_is_not_testable():
    # A continuation of m tokens processes m - 1 of them. The last one is only predicted.
    def testable(schedule, size):
        processed = PROMPT + size - 1
        runs = [(p, p + 1) for p in schedule.positions(PROMPT, processed)]
        return when.expose(schedule, runs, PROMPT, processed, processed).testable

    assert not testable(when.reply, 1) and testable(when.reply, 2)
    assert not testable(when.after(8), 9) and testable(when.after(8), 10)
    assert testable(when.prompt, 1) and not testable(when.never, 10)


@pytest.mark.parametrize("runs", [[], [(5, 7)], [(5, 9)], [(4, 8)]])
def test_a_missed_or_extra_push_fails(runs):
    with pytest.raises(RuntimeError, match="steered"):
        when.expose(when.reply, runs, PROMPT, 8, 8)


# The probe client, against a scripted probe


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from discovery_probe import Lab

    def make(*replies):
        out = io.BytesIO(b"ready\n" + "".join(r + "\n" for r in replies).encode())
        return Lab(SimpleNamespace(stdout=out, stdin=io.BytesIO()))

    return make


STEER = ["ready", "ready"]  # clear, then one edit
V = np.ones(2)


def test_generation_sends_absolute_positions_and_returns_exposure(lab):
    # Two cases with prompts of 3 and 2 tokens. The second supplies one reply token.
    q = lab(*STEER, "ready", "2 1 1", "7 8 ", "a" + "3 0 1", "7 7 7 ", "b" + "1 2", "1 3 4", "1 1 4")
    q.steer([("site#0", V, 1, 0, when.reply)])
    a, b = q.generate([[1, 2, 3], [1, 2]], 3, prompt_lengths=[3, 1])
    assert b"when 2 1 3 -1 1 1 -1\n" in q.sink.getvalue()
    assert (a["text"], b["text"]) == ("a", "b")
    assert (a["exposure"][0].reply, a["exposure"][0].skipped) == (1, 1)
    assert (b["exposure"][0].reply, b["exposure"][0].prompt_tokens) == (3, 1)


def test_each_case_can_have_its_own_schedule(lab):
    q = lab(*STEER, "ready", "1 1 1", "7 ", "a" + "1 1 1", "7 ", "b" + "1 2", "0", "1 0 1")
    q.steer([("site#0", V, 1, 0, [when.never, when.prompt])])
    a, b = q.generate([[1], [1]], 1, prompt_lengths=[1, 1])
    assert b"when 2 0 1 0 1\n" in q.sink.getvalue()
    assert (a["exposure"][0].prompt, b["exposure"][0].prompt) == (0, 1)


def test_a_probe_that_misses_a_push_fails_the_call(lab):
    q = lab(*STEER, "ready", "2 1 1", "7 8 ", "a" + "1 1", "0")
    q.steer([("site#0", V, 1, 0, when.reply)])
    with pytest.raises(RuntimeError, match="steered"):
        q.generate([[1, 2, 3]], 3, prompt_lengths=[3])


def test_scoring_reports_exposure_for_each_continuation(lab):
    # The tracks are the prefix, then each continuation.
    q = lab(*STEER, "ready", "9 1 0", "-1 ", "-1 -2 -3 ", "1 3", "0", "0", "1 2 4")
    q.steer([("site#0", V, 1, 0, when.reply)])
    short, long = q.score([1, 2], [[5], [5, 6, 7]], prompt_length=2)["exposure"]
    assert not short[0].testable and short[0].reply == 0
    assert long[0].testable and long[0].reply == 2


def test_the_prompt_boundary_must_be_declared(lab):
    q = lab(*STEER, *STEER)
    q.steer([("site#0", V, 1, 0, when.prompt)])
    with pytest.raises(ValueError, match="prompt"):
        q.generate([[1, 2]], 3)
    with pytest.raises(ValueError, match="prompt"):
        q.score([1, 2], [[5]])
    with pytest.raises(ValueError, match="prompt"):
        q.score([1, 2], [[5]], prompt_length=3)
    q.steer([("site#0", V, 1, 0, [when.prompt])])
    with pytest.raises(ValueError, match="one schedule per case"):
        q.generate([[1], [1]], 3, prompt_lengths=[1, 1])


def test_operations_without_a_schedule_refuse_to_ignore_one(lab):
    q = lab(*STEER)
    q.steer([("site#0", V, 1, 0, when.prompt)])
    with pytest.raises(ValueError, match="schedule"):
        q.trace([1, 2])
    with pytest.raises(ValueError, match="schedule"):
        q.compare([1, 2], 1, [])
