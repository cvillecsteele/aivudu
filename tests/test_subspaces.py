"""Activation subspaces, protected synthesis and capacity accounting on synthetic projections."""

import numpy as np
import pytest

from aivudu.latch import _ridge
from aivudu.resources import ResourceMap, Target
from aivudu.subspaces import Subspace, fit_reader

D = 96
HERE = "blk.4.ssm_out.weight:input"


def rows(rank, n, seed, d=D):
    r = np.random.default_rng(seed)
    return r.normal(size=(n, rank)) @ np.linalg.qr(r.normal(size=(d, rank)))[0].T


def steady(n, seed, d=D):
    """Rows sharing one feature, so a constant response is linearly available."""
    r = np.random.default_rng(seed)
    v = r.normal(size=d)
    return 5 * v / np.linalg.norm(v) + rows(3, n, seed + 100, d)


def test_full_basis_is_orthonormal_and_reproduces_its_observations():
    x = rows(7, 40, 0)
    s = Subspace.observe(x, HERE)
    assert (s.dimension, s.rank, s.samples) == (D, 7, 40)
    assert np.allclose(s.basis @ s.basis.T, np.eye(7), atol=1e-12)
    assert np.abs(s.remove(x)).max() < 1e-12 and s.discarded < 1e-12
    # A many-row matrix takes the covariance route and must agree.
    many = Subspace.observe(rows(7, 500, 0), HERE)
    assert many.rank == 7 and np.all(np.diff(many.singular) <= 0)


def test_compression_records_the_energy_it_loses():
    x = rows(10, 60, 1) @ np.diag(np.geomspace(1, 0.01, D))
    s = Subspace.observe(x, HERE, energy=0.9)
    lost = np.square(s.remove(x)).sum() / np.square(x).sum()
    assert 0 < s.discarded <= 0.1 and s.discarded == pytest.approx(lost)
    assert Subspace.observe(x, HERE, rank=3).rank == 3
    for bad in (dict(energy=0), dict(energy=1.1), dict(rank=0)):
        with pytest.raises(ValueError):
            Subspace.observe(x, HERE, **bad)
    with pytest.raises(ValueError):
        Subspace.observe(np.full((3, D), np.nan), HERE)


def test_overlap_and_retained_signal():
    eye = np.eye(D)
    a, b = Subspace.observe(eye[:3], HERE), Subspace.observe(eye[2:6], HERE)
    assert np.allclose(a.overlap(b), [1, 0, 0])
    assert a.retained(eye[0]) == pytest.approx(0) and a.retained(eye[9]) == pytest.approx(1)
    assert a.retained(eye[0] + eye[9]) == pytest.approx(2**-0.5)
    with pytest.raises(ValueError):
        a.overlap(Subspace.observe(eye[:3], "blk.5.ssm_out.weight:input"))


def test_incremental_join_matches_one_joint_decomposition():
    x, y = rows(6, 50, 2), rows(9, 50, 3)
    joined = Subspace.observe(x, HERE).join(Subspace.observe(y, HERE))
    whole = Subspace.observe(np.vstack((x, y)), HERE)
    assert joined.rank == whole.rank == 15 and joined.samples == 100
    assert np.allclose(joined.singular, whole.singular)
    assert np.allclose(joined.overlap(whole), 1)
    assert np.abs(joined.remove(np.vstack((x, y)))).max() < 1e-10


def test_critical_directions_survive_compression():
    strong, weak = rows(12, 50, 4) * 100, rows(2, 50, 5) * 0.01
    small = Subspace.observe(weak, HERE)
    ordinary = Subspace.observe(strong, HERE).join(small, rank=12)
    kept = Subspace.observe(strong, HERE).join(small, rank=12, critical=True)
    assert ordinary.retained(weak[0]) > 0.5
    assert kept.rank == 12 and kept.retained(weak[0]) < 1e-8
    assert kept.discarded > 0
    with pytest.raises(ValueError):
        Subspace.observe(strong, HERE).join(small, rank=1, critical=True)


def test_hard_reader_is_silent_on_the_basis_and_solved_inside_the_complement():
    protected = rows(20, 80, 6)
    target = steady(40, 7) + rows(20, 40, 6)
    space = Subspace.observe(protected, HERE)
    r = fit_reader(target, np.ones(40), hard=space, penalty=1e-6)
    assert np.abs(protected @ r.vector).max() < 1e-9
    assert np.allclose(target @ r.vector, 1, atol=1e-3)
    # Projecting an unconstrained solution afterwards loses the control signal.
    post = space.remove(fit_reader(target, np.ones(40), penalty=1e-6).vector)
    assert abs(1 - (target @ post).mean()) > 5 * abs(1 - (target @ r.vector).mean())
    assert r.hard_rank == 20 and 0 < r.retained < 1


def test_soft_protection_is_the_existing_ridge_with_zero_labels():
    protected, target = rows(20, 80, 8), steady(40, 9)
    soft = fit_reader(target, np.ones(40), soft=[(protected, 4.0)], penalty=2.0)
    x = np.vstack((target, 2 * protected))
    assert np.allclose(soft.vector, _ridge(x, np.r_[np.ones(40), np.zeros(80)], 2.0))
    responses = [
        np.square(protected @ fit_reader(target, np.ones(40), soft=[(protected, w)], penalty=2).vector).sum()
        for w in (0.01, 1, 100)
    ]
    assert responses == sorted(responses, reverse=True)


def test_infeasible_targets_are_reported_and_never_relaxed():
    protected = rows(10, 60, 10)
    space = Subspace.observe(protected, HERE)
    with pytest.raises(ValueError, match="infeasible"):
        fit_reader(protected[:20], np.ones(20), hard=space)
    with pytest.raises(ValueError):
        fit_reader(protected, np.ones(3))


def test_random_control_matches_rank_and_spectrum_only():
    s = Subspace.observe(rows(8, 40, 11), HERE)
    r = s.random(0)
    assert r.rank == 8 and np.array_equal(r.singular, s.singular)
    assert np.allclose(r.basis @ r.basis.T, np.eye(8), atol=1e-12) and max(r.overlap(s)) < 0.9


TARGET = Target("weights", "q5", "runtime", "probe")


@pytest.fixture
def commons(tmp_path):
    return ResourceMap(TARGET, tmp_path / "commons")


def test_subspaces_persist_with_identity_and_evidence(commons):
    s = Subspace.observe(rows(6, 30, 12), HERE, energy=0.95)
    k = commons.add_subspace(
        s, role="protected", name="native prose", evidence=[dict(split="calibration")], limitations=["short"]
    )
    commons.save()
    again = ResourceMap.load(commons.directory, target=TARGET)
    t = again.subspace(k)
    assert np.allclose(t.basis, s.basis) and t.discarded == s.discarded and t.location == HERE
    node = again.nodes[k]
    assert node.kind == "subspace" and node.metrics["rank"] == s.rank and node.metrics["role"] == "protected"
    with pytest.raises(ValueError):
        commons.add_subspace(s, role="guess", name="x", evidence=[1])
    with pytest.raises(TypeError):
        node.register  # noqa: B018


def test_allocation_lifecycle(commons):
    eye = np.eye(D)
    native = commons.add_subspace(
        Subspace.observe(eye[:5], HERE), role="protected", name="native", evidence=["traces"]
    )
    first = commons.add_subspace(
        Subspace.observe(eye[4:8], HERE), role="candidate", name="M1", evidence=["traces"]
    )
    commons.reserve("M1", [first], adapter="native")
    # A provisional claim is visible but does not consume capacity unless requested.
    assert commons.allocations()["M1"]["state"] == "provisional"
    assert commons.capacity(HERE)["joint_rank"] == 5
    assert commons.capacity(HERE, provisional=True)["joint_rank"] == 8
    commons.settle("M1", adapter="sha-1", checks=dict(behavior=True, preservation=True), report="r")
    report = commons.capacity(HERE, eye[5] + eye[20], adapter="sha-1")
    assert (report["ambient"], report["protected_rank"], report["allocated_rank"]) == (D, 5, 4)
    assert (report["joint_rank"], report["remaining"]) == (8, D - 8)
    assert report["retained"] == pytest.approx(2**-0.5)
    # A verified claim must be checked again when a different adapter is active, and stays protected.
    assert commons.allocations(adapter="sha-2")["M1"]["state"] == "revalidate"
    assert commons.capacity(HERE, adapter="sha-2")["joint_rank"] == 8
    commons.release("M1", reason="removed")
    assert commons.capacity(HERE)["joint_rank"] == 5
    commons.save()
    history = ResourceMap.load(commons.directory, target=TARGET)
    assert [r.result["state"] for _, r in history.find(kind="allocation")] == [
        "provisional",
        "allocated",
        "released",
    ]
    assert commons.occupied(HERE).rank == 5 and native in commons.nodes


def test_failed_verification_frees_the_claim(commons):
    k = commons.add_subspace(
        Subspace.observe(np.eye(D)[:4], HERE), role="candidate", name="M", evidence=["t"]
    )
    commons.reserve("M", [k], adapter="native")
    with pytest.raises(ValueError):
        commons.reserve("M", [k], adapter="native")
    commons.settle("M", adapter="sha", checks=dict(behavior=False, preservation=True), report="r")
    assert commons.allocations()["M"]["state"] == "failed"
    assert commons.occupied(HERE, provisional=True) is None
    with pytest.raises(ValueError):
        commons.settle("M", adapter="sha", checks=dict(behavior=True), report="r")
    commons.reserve("M", [k], adapter="native")  # Reallocation after a failure.
    assert commons.allocations()["M"]["state"] == "provisional"
