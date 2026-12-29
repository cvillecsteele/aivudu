import numpy as np
import pytest

from aivudu.core import SynthesisError
from aivudu.handshake import NativeCall, compile_handshake


class Toy:
    """The base emits one or two tokens, then stop. The second call ends on a break."""

    def __init__(self):
        self.rows = {}

    def step(self, ids, *, start=False):
        self.key = tuple(ids) if start else self.key + tuple(ids)
        h = np.eye(24)[self.rows.setdefault(self.key, len(self.rows))]
        choice = {
            (1, 4): 6,
            (2, 4): 7,
            (2, 4, 7): 8,
            (1, 4, 6, 5): 9,
            (2, 4, 7, 8, 5): 9,
            (1, 4, 6, 5, 9): 10,
            (2, 4, 7, 8, 5, 9): 10,
            (3,): 6,
        }.get(self.key, 0)
        return h, np.eye(12)[choice]


def build(model, **kwargs):
    return compile_handshake(model, [(4,), (5,)], [(1,), (2,)], protect=[(3,)], stop=0, breaks=[10], **kwargs)


def test_native_lengths_and_return_channels():
    model = Toy()
    plan = build(model, max_native=2)
    assert plan.calls[0] == (NativeCall((6,), 0), NativeCall((9,), 10))
    assert plan.calls[1][0] == NativeCall((7, 8), 0)
    assert plan.returns == (1, 2)
    for key, expected in [
        ((2, 4, 7), [0, 0]),
        ((2, 4, 7, 8), [1, 0]),
        ((2, 4, 7, 8, 5, 9), [0, 1]),
        ((3, 6), [0, 0]),
    ]:
        h, _ = model.step(key, start=True)
        np.testing.assert_allclose(plan.scores(h), expected, atol=1e-6)
    assert set(np.flatnonzero(plan.writers.any(axis=1))) == {0, 4, 5}
    full = plan.gguf("toy")
    assert full != plan.gguf("toy", disable_return=0)
    assert full == plan.gguf("toy")
    with pytest.raises(ValueError):
        plan.gguf("toy", disable_return=2)


def test_native_timeout_is_not_a_return():
    with pytest.raises(SynthesisError, match="no native boundary"):
        build(Toy(), max_native=1)


def test_empty_span():
    with pytest.raises(SynthesisError, match="empty native span"):
        compile_handshake(Toy(), [(11,), (5,)], [(1,), (2,)], protect=[(3,)], stop=0)


def test_reject_overlapping_controls():
    with pytest.raises(ValueError, match="disjoint"):
        compile_handshake(Toy(), [(4,), (5,)], [(1,), (2,)], protect=[(1,)], stop=0)


def test_entry_margin_leaves_return_factors_alone():
    ordinary = build(Toy())
    stronger = build(Toy(), entry_margin=20)
    np.testing.assert_array_equal(stronger.readers, ordinary.readers)
    np.testing.assert_array_equal(stronger.writers[:, 1:], ordinary.writers[:, 1:])
    assert stronger.writers[4, 0] == ordinary.writers[4, 0] + 10
    with pytest.raises(ValueError, match="entry_margin"):
        build(Toy(), entry_margin=float("nan"))


class Lines:
    """Two variable-length native spans. Token 10 is an internal newline."""

    def __init__(self):
        self.rows = {}

    def step(self, ids, *, start=False):
        self.key = tuple(ids) if start else self.key + tuple(ids)
        h = np.eye(48)[self.rows.setdefault(self.key, len(self.rows))]
        prompt, *answer = self.key
        first = (6, 10, 7) if prompt == 1 else (6, 10, 7, 10, 8)
        second = first[::-1]
        choices = {(4, *first[:i]): t for i, t in enumerate(first)}
        choices.update({(4, *first, 5, *second[:i]): t for i, t in enumerate(second)})
        return h, np.eye(12)[choices.get(tuple(answer), 0)]


def test_audit_keeps_newlines_and_finds_first_divergence():
    model = Lines()
    plan = compile_handshake(model, [(4,), (5,)], [(1,), (2,)], protect=[(3,)], stop=0)
    complete = (4, 6, 10, 7, 5, 7, 10, 6, 0)
    audit = plan.audit(model, (1,), complete)
    assert audit.passed
    assert audit.calls[0].call == NativeCall((6, 10, 7), 0)
    assert audit.calls[0].strength == pytest.approx(1)
    assert audit.calls[0].peak_inside == pytest.approx(0, abs=1e-6)
    for bad, at in [((4, 6, 5), 2), (complete[:-1], 8), ((*complete, 0), 9)]:
        check = plan.audit(model, (1,), bad)
        assert not check.passed
        assert check.expected == complete
        assert check.first_difference == at


def test_explicit_cue_required_for_construction_and_audit():
    class Invoked(Toy):
        def step(self, ids, *, start=False):
            return super().step(ids[-1:] if start else ids, start=start)

    model = Invoked()
    prompts = [(9, 11, 1), (9, 11, 2)]
    plan = compile_handshake(
        model, [(4,), (5,)], prompts, protect=(), stop=0, breaks=[10], invocation_tokens=[9, 11]
    )
    assert plan.invocation_tokens == (9, 11)
    for disable in (None, 0):
        assert b"adapter.alora.invocation_tokens" in plan.gguf("toy", disable_return=disable)
    assert plan.audit(model, prompts[0], (4, 6, 5, 9, 0)).passed
    with pytest.raises(ValueError, match="invocation"):
        plan.audit(model, (11, 9, 1), (4, 6, 5, 9, 0))
    with pytest.raises(ValueError, match="invocation"):
        compile_handshake(model, [(4,), (5,)], prompts, protect=(), stop=0, invocation_tokens=[11, 1])
    with pytest.raises(ValueError, match="controls"):
        compile_handshake(model, [(4,), (5,)], prompts, protect=(), stop=0)
