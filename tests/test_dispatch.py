import numpy as np
import pytest

from aivudu.core import SynthesisError
from aivudu.dispatch import compile_dispatch


class Probe:
    def __init__(self):
        self.rows = {}

    def step(self, ids, *, start=False):
        self.key = tuple(ids) if start else self.key + tuple(ids)
        row = np.eye(32)[self.rows.setdefault(self.key, len(self.rows))]
        # The first instruction starts a two-token native answer followed by 7.
        token = {(5,): 8, (5, 8): 9, (5, 8, 9): 7}.get(self.key[1:], 0)
        return row, np.eye(12)[token]


def build(probe, **kwargs):
    return compile_dispatch(
        probe,
        [(1,), (2,)],
        [(3,), (4,)],
        instructions=(5, 6),
        stop=0,
        separators=(7,),
        protect=[(10,)],
        entry_examples=[(11,)],
        **kwargs,
    )


def test_signed_dispatch_and_return():
    probe = Probe()
    plan = build(probe, entry_margin=15, margin=4)
    assert set(np.flatnonzero(plan.writers.any(axis=1))) == {5, 6}
    for key, expected in [
        ((1,), [1, 0]),
        ((11,), [1, 0]),
        ((3,), [-0.6, 0]),
        ((10,), [0, 0]),
        ((1, 5, 8), [0, 0]),
        ((1, 5, 8, 9, 7), [0, 1]),
    ]:
        state, logits = probe.step(key, start=True)
        np.testing.assert_allclose(plan.scores(state), expected, atol=1e-6)
        info = plan.inspect(state, logits)
        assert info["predicted"] == (5 if expected[0] > 0 else 6 if expected[1] > 0 else info["base"])
    assert plan.inspect(*probe.step((1,), start=True))["entry_margin"] == pytest.approx(15)
    data = plan.gguf("toy")
    assert b"alora" not in data
    assert data != plan.gguf("toy", disable_entry=True)
    assert plan.gguf("toy") == data


def test_one_instruction_and_conflicts():
    plan = compile_dispatch(Probe(), [(1,), (2,)], [(3,), (4,)], instructions=(5,), stop=0)
    assert plan.readers.shape == (1, 32)
    with pytest.raises(ValueError, match="disjoint"):
        compile_dispatch(Probe(), [(1,), (2,)], [(1,), (4,)], instructions=(5,), stop=0)
    with pytest.raises(SynthesisError, match="missing separator"):
        build(Probe(), max_native=2)


def test_entry_calibration_is_isolated_and_does_not_mutate_the_plan():
    probe = Probe()
    plan = build(probe, entry_margin=1)
    updated = plan.calibrate_entry(probe, [(1,)], [(3,)], reserve=3)
    np.testing.assert_array_equal(updated.readers, plan.readers)
    np.testing.assert_array_equal(updated.writers[:, 1:], plan.writers[:, 1:])
    assert plan.writers[5, 0] == 2
    assert updated.writers[5, 0] == 4
    with pytest.raises(SynthesisError, match="common entry gain"):
        plan.calibrate_entry(probe, [(1,)], [(2,)])
    with pytest.raises(ValueError, match="disjoint"):
        plan.calibrate_entry(probe, [(1,)], [(1,)])
