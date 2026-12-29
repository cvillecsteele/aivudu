"""Controller semantics, diagnostic isolation and paired accounting."""

from types import SimpleNamespace

import numpy as np
import pytest

from aivudu import dynamics, governor
from aivudu.composition import export_composition
from aivudu.latch import Register


def test_signal_and_rolling_windows():
    x = np.random.default_rng(23).normal(size=(80, 10))
    x[:, 0] = 1
    x[40:, 1] += 4
    reader = governor.discover_signal(x, np.arange(80) >= 40, penalty=3)
    assert abs(reader(x[:40]).mean()) < 1e-9
    assert governor.pair_auc(reader(x[40:]), reader(x[:40])) > 0.95
    assert governor.pair_auc([2], [1, 2, 3]) == 0.5
    assert governor.pair_auc([], [1]) is None
    assert governor.repeated_windows([0, 1, 0, 1, 0, 1], 2).tolist() == [0, 0, 0, 1, 1, 2]
    with pytest.raises(ValueError):
        governor.discover_signal(x, [0] * 80)
    with pytest.raises(ValueError):
        governor.reference(x, penalty=-1)


def controller():
    r = Register(34, 1, 2, 3)
    slot = SimpleNamespace(chosen="slot", resource=r)
    spec = dynamics.accumulate("readiness", slot.chosen, gain=0.1)
    leak = dynamics.decay(slot.chosen, half_life_tokens=12)
    sig = governor.Signal(*np.eye(2, 2048))
    native = {
        "kernel": np.ones((8192, 4)),
        "ssm_beta_alpha.weight": np.ones((64, 2048)),
        "ssm_a": -np.ones(32),
        "ssm_dt.bias": np.zeros(32),
    }
    return governor.synthesize_governor(slot, spec, leak, sig, native)


def test_internal_factors_and_ablations():
    g = controller()
    x = np.eye(1, 2048).repeat(3, 0)
    x[:, 1] = [-1.0, 0.0, 1.0]
    f = g.factors(np.ones(2048))
    assert "output.weight" not in f and export_composition(f).startswith(b"GGUF")
    a, b = f["blk.34.ssm_beta_alpha.weight"]
    p = x @ a.T @ b.T + x @ np.ones((2048, 64))
    assert np.allclose(1 / (1 + np.exp(-p[:, 1])), g.drive(x))
    assert np.all(np.diff(g.drive(x)) > 0)
    assert np.allclose(np.exp(-np.logaddexp(0, p[:, 33])), 2 ** (-1 / 12))
    assert g.model.simulate([0] * 12, initial=1)[-1] == pytest.approx(0.5)
    assert "blk.34.ssm_out.weight" not in g.factors(np.ones(2048), disable="actuator")
    assert g.factors(disable="accumulator")["blk.34.ssm_beta_alpha.weight"][1][1, 1] == 0
    assert g.factors(disable="coupling")["blk.34.attn_qkv_gate.weight"][1][8192 + g.register.channel, 0] < 0
    with pytest.raises(ValueError):
        g.factors(disable="silent typo")


def test_horizon_targets_only_selected_gates():
    ((a, b),) = governor.horizon_shift(36, [1, 5], np.ones(2048), 2).values()
    assert np.flatnonzero(b[:, 0]).tolist() == [33, 37]
    assert (b @ a)[33, 24] == 2
    with pytest.raises(ValueError):
        governor.horizon_shift(35, [1], np.ones(2048), 2)
