"""Sparse policies and their exported channel plans, without Metal."""

from types import SimpleNamespace

import numpy as np
import pytest

from aivudu import SynthesisError, policy
from aivudu.policy import Example, Native, _encode, _plan, compile_policy
from aivudu.selection import Decision


class Letters:
    @staticmethod
    def _ids(text):
        return list(map(ord, text))


def test_multiple_native_spans_and_explicit_stop():
    d = Decision((99,))
    frame = Example(d, ("[", Native("123"), ",", Native("cat"), "]"), True)
    ids, labels = _encode(Letters(), frame)
    assert ids == Letters._ids("[123,cat]")
    assert labels == [91, None, None, None, 44, None, None, None, 93, 151645]
    assert _encode(Letters(), Example(d, ())) == ([], [None])


def test_ambiguous_or_unrepresentable_plans_fail_before_observation():
    d = Decision((99,))
    with pytest.raises(SynthesisError, match="conflicting"):
        _plan(Letters(), [Example(d, ("AB",)), Example(d, ("A", Native("B")))])
    with pytest.raises(SynthesisError, match="13"):
        _plan(Letters(), [Example(d, ("abcdefghijklm",), True)])
    with pytest.raises(SynthesisError, match="13"):
        _plan(Letters(), [Example(d, (Native("data"),))])
    with pytest.raises(SynthesisError, match="aligned"):
        _plan(SimpleNamespace(_ids=lambda s: [len(s)]), [Example(d, ("a", Native("b")))])
    with pytest.raises(ValueError):
        Example(Decision((1,), (2,)), ("A",))
    with pytest.raises(ValueError):
        Example(d, (Native("<|im_end|>"),))
    with pytest.raises(TypeError):
        Example(d, "text")


def test_shared_token_has_one_gate_and_respects_open_positions(monkeypatch):
    # Background plus one independent basis vector at each state.
    eye = np.eye(8, 2560)
    states = eye[1:] + eye[0]
    c = Letters()
    c.mx = SimpleNamespace(array=np.array)
    c.model = SimpleNamespace(model=SimpleNamespace(embed_tokens=lambda ids: eye[ids - 65]))
    c._background = {policy.T: eye[0]}
    c._state = lambda _, ids: (None, states[:4] if ids[0] == 1 else states[4:])
    monkeypatch.setattr(policy, "_np", np.asarray)
    plan = compile_policy(
        c, [Example(Decision((1,)), ("A", Native("x"), "A")), Example(Decision((2,)), (Native("AB"),))]
    )
    assert plan.rank == 1
    reader = plan.channels[0].reader
    scores = reader.score(states)
    np.testing.assert_allclose(scores[[0, 2]], 0.52, atol=1e-6)
    assert (np.delete(scores, [0, 2]) < 0).all()
