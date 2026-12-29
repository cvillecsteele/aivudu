"""Activation subspaces and protected closed-form readers for low-rank projection edits.

An edit B @ A leaves a projection's output unchanged on every input x with A @ x = 0.
That local statement is all a hard constraint guarantees. Unseen inputs, other
projections, recurrent trajectories and generated behavior need measurement.
"""

from dataclasses import dataclass, replace

import numpy as np

from .governor import _solve


def _rank(energies, energy, rank):
    """Directions needed for an energy fraction. A fraction of one keeps the numerical rank."""
    total = energies.sum()
    if not total > 0:
        raise ValueError("no activation energy")
    if energy is not None and not 0 < energy <= 1 or rank is not None and rank < 1:
        raise ValueError("invalid compression threshold")
    keep = int((energies > energies[0] * 1e-20).sum())
    if energy is not None and energy < 1:
        keep = min(keep, int(np.searchsorted(np.cumsum(energies) / total, energy) + 1))
    return min(keep, rank or keep)


@dataclass(frozen=True)
class Subspace:
    """Orthonormal rows spanning observed activations at one side of one projection.

    The spectrum is uncentered, because an edit responds to the activation itself.
    Discarded is the fraction of observed energy outside the basis. A compressed
    basis is an approximation and does not carry the full basis guarantee.
    """

    location: str
    basis: np.ndarray
    singular: np.ndarray
    samples: int
    discarded: float = 0.0

    @classmethod
    def observe(cls, rows, location, *, energy=1.0, rank=None):
        x = np.asarray(rows, float)
        if x.ndim != 2 or not x.size or not np.isfinite(x).all() or not location:
            raise ValueError("finite activation rows and a location required")
        if len(x) > 2 * x.shape[1]:
            # The covariance squares the condition number. Its floor is about 1e-8 of the largest value.
            values, v = np.linalg.eigh(x.T @ x)
            values, v = np.maximum(values[::-1], 0), v[:, ::-1].T
            values[values < values[0] * 1e-13] = 0
            s = np.sqrt(values)
        else:
            _, s, v = np.linalg.svd(x, full_matrices=False)
            s = np.where(s < s[0] * 1e-10, 0, s)
        k = _rank(s**2, energy, rank)
        lost = float((s[k:] ** 2).sum() / (s**2).sum())
        return cls(location, v[:k].copy(), s[:k].copy(), len(x), lost)

    @property
    def dimension(self):
        return self.basis.shape[1]

    @property
    def rank(self):
        return len(self.basis)

    @property
    def effective_rank(self):
        """Participation ratio of the energy spectrum."""
        e = self.singular**2
        return float(e.sum() ** 2 / np.square(e).sum())

    def remove(self, x):
        """Component in the orthogonal complement, without forming a dense projector."""
        x = np.asarray(x, float)
        out = x - (x @ self.basis.T) @ self.basis
        return out - (out @ self.basis.T) @ self.basis  # Second pass removes rounding residue.

    def retained(self, direction):
        """Norm fraction of a direction left outside this subspace. A geometric diagnostic only."""
        v = np.asarray(direction, float)
        return float(np.linalg.norm(self.remove(v)) / np.linalg.norm(v))

    def outside(self, rows):
        """Energy fraction of new observations that this basis does not represent."""
        return float(np.square(self.remove(rows)).sum() / np.square(np.asarray(rows, float)).sum())

    def _same(self, other):
        if (self.location, self.dimension) != (other.location, other.dimension):
            raise ValueError("subspaces belong to different activation sites")

    def overlap(self, other):
        """Cosines of the principal angles, largest first."""
        self._same(other)
        return np.clip(np.linalg.svd(self.basis @ other.basis.T, compute_uv=False), 0, 1)

    def join(self, other, *, energy=1.0, rank=None, critical=False):
        """Merge without the original samples. Uncompressed joins equal one joint decomposition.

        With critical, every direction of the other basis is kept and only this one is compressed.
        """
        self._same(other)
        mine, theirs = self.basis * self.singular[:, None], other.basis * other.singular[:, None]
        room = None
        if critical:
            mine = other.remove(mine)
            room = rank - other.rank if rank is not None else None
            if room is not None and room < 0:
                raise ValueError("rank cannot hold the critical directions")
        block = mine if critical else np.vstack((mine, theirs))
        _, s, v = np.linalg.svd(block, full_matrices=False)
        # Keep the reference scale of the uncompressed parts when dropping rounding noise.
        top = max(self.singular[0], other.singular[0])
        s = np.where(s < top * 1e-10, 0, s)
        k = 0 if room == 0 or not s.any() else _rank(s**2, energy, room if critical else rank)
        before = np.array([(x.singular**2).sum() / (1 - x.discarded) for x in (self, other)])
        lost = float((before @ [self.discarded, other.discarded] + (s[k:] ** 2).sum()) / before.sum())
        basis, singular = v[:k], s[:k]
        if critical:
            basis, singular = np.vstack((other.basis, basis)), np.r_[other.singular, singular]
        return replace(
            self, basis=basis, singular=singular, samples=self.samples + other.samples, discarded=lost
        )

    def random(self, seed):
        """Matched control with the same rank and spectrum and unrelated directions."""
        q = np.linalg.qr(np.random.default_rng(seed).normal(size=(self.dimension, self.rank)))[0]
        return replace(self, basis=q.T)


@dataclass(frozen=True)
class Reader:
    """One input reader with its fit on the calibration rows and geometry against the hard basis."""

    vector: np.ndarray
    drive: float
    drive_sd: float
    hard_rank: int
    hard_response: float
    retained: float


def fit_reader(rows, values, *, hard=None, soft=(), penalty=1.0, minimum=0.1):
    """Least-squares reader for target rows, solved inside the complement of a hard basis.

    Each soft entry is (protected rows, priority). It adds priority * ||A X_p||^2 to the
    objective, which is the ridge solve with zero-labelled rows used elsewhere in Aivudu.
    A target that hard protection removes is infeasible. The constraint is never relaxed.
    """
    x, y = np.asarray(rows, float), np.asarray(values, float)
    if x.ndim != 2 or y.shape != (len(x),) or not y.any():
        raise ValueError("aligned target rows and nonzero responses required")
    if any(not np.isfinite(w) or w <= 0 for _, w in soft):
        raise ValueError("soft priorities must be positive")
    blocks = [x, *(np.sqrt(w) * np.asarray(p, float) for p, w in soft)]
    joint = np.vstack(blocks)
    if hard is not None:
        joint = hard.remove(joint)
    a = _solve(joint, np.r_[y, np.zeros(len(joint) - len(x))], penalty)
    if hard is not None:
        a = hard.remove(a)
    response = x @ a
    drive = float(response @ y / (y @ y))
    if drive < minimum:
        raise ValueError(f"infeasible target: {drive:.3g} of the requested response remains")
    signal = y @ x
    return Reader(
        a,
        drive,
        float((response - drive * y).std()),
        hard.rank if hard is not None else 0,
        float(np.abs(hard.basis @ a).max()) if hard is not None else 0.0,
        hard.retained(signal) if hard is not None else 1.0,
    )
