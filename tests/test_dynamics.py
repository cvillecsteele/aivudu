from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aivudu import dynamics as dyn
from aivudu.dynamics_qwen import calibrate_link, compile_dynamics, synthesize_integrator, synthesize_link
from aivudu.latch import Register
from aivudu.resources import digest

ROOT = Path(__file__).resolve().parents[1]


def tank(j):
    slot = SimpleNamespace(chosen=str(j), resource=Register(j, 1, 3, 6))
    x = np.eye(5, 2048)
    k = np.zeros((8192, 4))
    k[:, 3] = 1
    native = {
        "kernel": k,
        "values": np.zeros((5, 4096)),
        "output": np.zeros((5, 4096)),
        "ssm_beta_alpha.weight": np.ones((64, 2048)),
        "ssm_a": -np.ones(32),
        "ssm_dt.bias": np.zeros(32),
    }
    return synthesize_integrator(
        slot,
        dyn.accumulate("signal", str(j)),
        dyn.decay(str(j), half_life_tokens=8),
        native=native,
        inputs=x,
        signal=[1, 0, -1, 0, 0],
        query=np.array([False] * 4 + [True]),
    )


def test_analytic_gate_and_ablation():
    p = tank(0)
    assert p.positive.channel != p.negative.channel
    assert np.exp(-np.logaddexp(0, p.alpha_offset)) ** 8 == pytest.approx(0.5)
    key = "blk.0.ssm_beta_alpha.weight"
    assert p.factors()[key][1][33, 5] == -1
    assert not p.factors(native_decay=True)[key][1][33].any()
    assert compile_dynamics(p).gguf.startswith(b"GGUF")


def test_residual_and_normalization():
    f = dyn.Integrator(0.5, 0.2)
    u = [1, 0, -1]
    np.testing.assert_allclose(f.simulate(u), [0.2, 0.1, -0.15])
    r = dyn.characterize_integrator(f, [0.2, 0.2, -0.1], u, (-1, 1))
    assert f.half_life == 1
    assert r["event_rmse"] == pytest.approx(0)
    assert r["idle_rmse"] == pytest.approx(0.1)
    assert r["nrmse"] == pytest.approx(np.sqrt(0.0125 / 3) / 2)
    with pytest.raises(ValueError):
        f.residual([1], u)


def test_sampled_gain_contracts():
    for s in (dyn.amplify("x", "y"), dyn.inhibit("x", "y"), dyn.couple("x", "y")):
        assert dyn.transfer(s, 0.25) == 0.25
        assert dyn.requirements(s).connectivity == "forward"
        assert dyn.response_curve(s, [-0.5, 0, 0.5], [[0.125, 0.25, 0.375]])["status"] == "verified"
        assert dyn.response_curve(s, [-0.5, 0, 0.5], [[0, 0, 0]])["status"] == "failed"
        with pytest.raises(ValueError):
            dyn.response_curve(s, [0, 0, 1], [[0, 1, 1]])
    with pytest.raises(ValueError):
        dyn.couple("x", "y", latency_tokens=1)


def test_regulator_keeps_history():
    s = dyn.hysteresis("x", "y", activate_at=0.8, deactivate_at=0.3)
    assert dyn.switching(s, [0.5, 0.81, 0.5, 0.3, 0.29, 0.5]).tolist() == [
        False,
        True,
        True,
        True,
        False,
        False,
    ]
    with pytest.raises(ValueError):
        dyn.hysteresis("x", "y", activate_at=0.3, deactivate_at=0.8)


def test_compile_requires_compatible_paths():
    x, y = tank(0), tank(1)
    rows = np.eye(6, 2048)
    u = np.array([-1, 0, 1, 0, 0, 0])
    args = np.ones(2048), rows, np.arange(6) < 3, u
    with pytest.raises(ValueError):
        synthesize_link(y, x, *args)
    link = synthesize_link(x, y, *args)
    fitted = calibrate_link(link, rows, u, limit=0.5)
    assert not np.shares_memory(fitted.target.readers, link.target.readers)

    def compile_specs(*specs):
        return compile_dynamics(x, target=fitted.target, link=fitted, specs=specs)

    a = compile_specs(dyn.couple("0", "1"))
    b = compile_specs(dyn.amplify("0", "1"), dyn.inhibit("0", "1"))
    assert a.identity == b.identity
    with pytest.raises(ValueError):
        compile_specs(dyn.couple("0", "1"), dyn.amplify("0", "1", gain=3))
    with pytest.raises(ValueError):
        compile_specs(dyn.couple("1", "0"))
    s = dyn.hysteresis("0", "1", activate_at=0.1, deactivate_at=-0.1)
    assert compile_specs(s).identity != a.identity
    with pytest.raises(ValueError):
        compile_specs(s, dyn.couple("0", "1"))


def test_export_rejects_failed_or_misbound_evidence(tmp_path):
    c = compile_dynamics(tank(0))
    evidence = dict(
        ensemble="heldout",
        controls={"sham": True},
        adapter=c.identity,
        observations=[dict(direction=1, nrmse=0.01), dict(relative_error=0.2)],
    )
    path = tmp_path / "checked.gguf"
    for opts in [dict(controls={"sham": False}), dict(adapter="other"), dict(observations=[{}, {}])]:
        with pytest.raises(ValueError):
            c.export(path, **(evidence | opts))
        assert not path.exists()
    assert c.export(path, **evidence)["status"] == "verified"
    assert digest(path) == c.identity


def test_trajectory_gates_fail_closed():
    m = dyn.Integrator(0.5, 0.2)
    r = dyn.characterize_integrator(m, [0.2, 0.2, 0.2], [1, 1, 1], (-1, 1))
    assert r["direction"] == pytest.approx(1 / 3)
    assert dyn.verify(dyn.accumulate("s", "x"), r)["status"] == "failed"
    d = dyn.decay("x", half_life_tokens=1)
    assert dyn.characterize_decay(d, [[1, 0.5], [-1, -0.5]])["status"] == "verified"
    assert dyn.characterize_decay(d, [[1, 2], [1, -1], [1, 0.5]])["status"] == "failed"
