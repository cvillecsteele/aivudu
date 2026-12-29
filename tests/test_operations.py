"""Small contract checks. No model is loaded."""

import numpy as np
import pytest

from aivudu import SynthesisError
from aivudu.operations import (
    Channel,
    Effect,
    Step,
    _suppression,
    _veto,
    bind,
    compose,
    guard,
    sequence,
)
from aivudu.selection import Decision, DecisionReader


def test_inhibition_constrains_alternatives_without_choosing_one():
    scores = np.arange(24, dtype=float)
    ids, shifts = _suppression(scores, [22, 23], 3)
    scores[ids] += shifts
    assert scores[22:].tolist() == [18, 18]
    assert scores[:22].tolist() == list(range(22))


def test_exception_projection_preserves_active_direction():
    desired = np.array([[1.0, 0.0]])
    exception = np.array([[0.8, 0.6]])
    adjusted = _veto(np.array([1.0, 0.1]), desired, exception)
    np.testing.assert_allclose(desired @ adjusted, 1)
    assert (exception @ adjusted)[0] < -0.2
    with pytest.raises(SynthesisError):
        _veto(np.ones(2), desired, desired)


def test_conflicting_anchors_and_excess_rank_fail_without_inference():
    d = Decision((1,))
    v = np.ones(2560)
    ch = Channel(DecisionReader(v, v), v, 2.0)
    effect = Effect("test", (ch,))
    with pytest.raises(ValueError):
        guard(None, effect, keep=[d], exceptions=[d])
    with pytest.raises(ValueError):
        compose(None, (effect, (d,)), (effect, (d,)))
    with pytest.raises(SynthesisError):
        Effect("large", (ch,) * 14)
    with pytest.raises(ValueError):
        bind(None, [(d, "1"), (d, "2")], prefix="[", suffix="]")


def test_sequencer_checks_the_previous_write():
    class Dummy:
        def _ids(self, text):
            return list(map(ord, text))

        @property
        def tok(self):
            return self

        def decode(self, ids):
            return "".join(map(chr, ids))

    with pytest.raises(ValueError, match="follow"):
        sequence(Dummy(), Decision((1,)), [Step("", "a"), Step("b,", "c")])
