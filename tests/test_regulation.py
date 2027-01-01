import numpy as np
import pytest

from aivudu.regulation import WIDTHS, Pulse, check, trajectory, validate


def test_equivalence():
    rng = np.random.default_rng(20001)
    s = rng.normal(size=(128, 128))
    k, v, q = rng.normal(size=(3, 8, 128)) / 12
    b = rng.uniform(size=8)
    g = -rng.uniform(size=8)
    base = trajectory(s / 8, g, b, k, v, q)
    g[0] -= np.log(8)
    gated = trajectory(s, g, b, k, v, q)
    for i in (1, 2):
        np.testing.assert_allclose(gated[i], base[i], rtol=1e-10, atol=1e-12)
    b[1] = 0
    assert trajectory(s, g, b, k, v, q)[0][1, 4] == 0


def test_plans():
    p = Pulse(1, 3, -0.5, 2)
    validate([20], {20: [p]}, {}, 2)
    for layers, seq, mem in [
        ([19], {}, {}),
        ([20], {20: [p, p]}, {}),
        ([20], {20: [p]}, {(20, 3): 1}),
        ([20], {20: [Pulse(2, 0)]}, {}),
        ([20], {21: [p]}, {}),
    ]:
        with pytest.raises(ValueError):
            validate(layers, seq, mem, 2)
    for args in [(0, 32), (0, 0, 0.1), (1, 1, 0, float("nan"))]:
        with pytest.raises(ValueError):
            Pulse(*args)


def test_readback():
    raw = {k + "-20": np.zeros(2 * w, "f4") for k, w in WIDTHS.items()}
    for k in ["gate", "beta_alpha"]:
        raw["before_" + k + "-20"] = raw[k + "-20"].copy()
    for k in ["state", "end"]:
        raw[k + "-20"] = np.zeros(524288, "f4")
    raw["gate-20"][33] = -1
    raw["beta_alpha-20"][65] = 2
    raw["beta_sigmoid-20"][:] = 0.5
    raw["beta_sigmoid-20"][33] = 1 / (1 + np.exp(-2))
    check(raw, 20, [Pulse(1, 1, -1, 2)], 2)
    raw["gate-20"][0] = -0.25
    with pytest.raises(RuntimeError):
        check(raw, 20, [Pulse(1, 1, -1, 2)], 2)
