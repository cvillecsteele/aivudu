"""Combine several Qwen4 adapters into one, or let one stored bit control another."""

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from .gguf import lora_gguf
from .latch import Latch, _ridge


def compose_factors(*programs):
    """Sum projection deltas by rank concatenation. Pad to a common GGUF rank."""
    grouped = defaultdict(list)
    for program in programs:
        for name, (a, b) in program.items():
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1] or not a.size or not b.size:
                raise ValueError("incompatible projection factors")
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError("non-finite projection factors")
            grouped[name].append((a, b))
    if not grouped:
        raise ValueError("no projections")
    joined = {}
    rank = max(sum(a.shape[0] for a, _ in group) for group in grouped.values())
    for name, group in grouped.items():
        a = np.vstack([a for a, _ in group])
        b = np.hstack([b for _, b in group])
        extra = rank - len(a)
        joined[name] = (np.pad(a, ((0, extra), (0, 0))), np.pad(b, ((0, 0), (0, extra))))
    return joined


def export_composition(*programs):
    return lora_gguf(compose_factors(*programs), architecture="qwen4exp")


def expose_on_event(source: Latch, inputs, event, *, penalty=2.0) -> Latch:
    """Also query an upstream register on the event, leaving its write rows intact."""
    inputs = np.asarray(inputs)
    if inputs.ndim != 2 or inputs.shape[1] != source.readers.shape[1]:
        raise ValueError("expected upstream block inputs")
    event = np.asarray(event)
    if event.dtype != np.bool_ or event.shape != (len(inputs),) or not event.any() or event.all():
        raise ValueError("need a boolean mask with positive and negative event examples")
    readers = source.readers.copy()
    readers[3] += _ridge(inputs, event.astype(float), penalty)
    return replace(source, readers=readers)


@dataclass(frozen=True)
class EventProjection:
    """Ridge solutions for individual event positions in one fixed calibration.

    Reuse across guards on the same event. Rows outside the event still
    constrain the fit. Keep the original token order, event mask and penalty.
    """

    event: np.ndarray
    readers: np.ndarray
    penalty: float

    def __post_init__(self):
        if (
            self.event.ndim != 1
            or self.event.dtype != np.bool_
            or self.event.sum() < 2
            or self.event.all()
            or self.readers.ndim != 2
            or self.readers.shape[0] != self.event.sum()
            or not self.readers.size
            or not np.isfinite(self.readers).all()
            or not np.isfinite(self.penalty)
            or self.penalty <= 0
        ):
            raise ValueError("expected one finite reader per event and off-event controls")

    @classmethod
    def fit(cls, downstream, event, *, penalty=2.0):
        """Precompute once for repeated conditional writes on a sparse event."""
        x, mask = np.asarray(downstream), np.asarray(event)
        if x.ndim != 2 or mask.shape != (len(x),) or mask.dtype != np.bool_ or mask.sum() < 2 or mask.all():
            raise ValueError("expected aligned inputs, repeated events and controls")
        positions = np.flatnonzero(mask)
        labels = np.zeros((len(x), len(positions)))
        labels[positions, np.arange(len(positions))] = 1
        return cls(mask.copy(), _ridge(x, labels, penalty), penalty)


def conditional_write(source: Latch, target: Latch, downstream, event, enabled, *, penalty=2.0) -> Latch:
    """Replace the target SET detector using downstream activations after an upstream read.

    Event and enabled are construction-only masks. Supply both guard values for
    the same event, plus idle and other operations. The upstream latch's query,
    normalized recurrent read and sigmoid gate supply the nonlinear features.
    Pass either raw downstream rows or an EventProjection fitted on those rows.
    """
    if source.register.layer >= target.register.layer:
        raise ValueError("the guard must precede the writer")
    cached = isinstance(downstream, EventProjection)
    rows = downstream.readers if cached else np.asarray(downstream)
    if rows.ndim != 2 or rows.shape[1] != target.readers.shape[1]:
        raise ValueError("expected downstream block inputs")
    count = len(downstream.event) if cached else len(rows)
    event, enabled = map(np.asarray, (event, enabled))
    if any(m.dtype != np.bool_ or m.shape != (count,) for m in (event, enabled)):
        raise ValueError("aligned boolean masks required")
    if event.all() or not (event & enabled).any() or not (event & ~enabled).any():
        raise ValueError("need both guard values on the event and off-event protection")
    readers = target.readers.copy()
    if cached:
        if penalty != downstream.penalty or not np.array_equal(event, downstream.event):
            raise ValueError("event mask or penalty differs from the cached calibration")
        # Ridge is linear in its labels. Sum the columns for the enabled events.
        readers[1] = rows[enabled[event]].sum(axis=0)
    else:
        readers[1] = _ridge(rows, (event & enabled).astype(float), penalty)
    return replace(target, readers=readers)


def write_response(events, low, high):
    """Signed gain matrix for observed edges, plus unsigned leakage and per-write retention.

    Inputs are (pre, post, target_index, requested_bit) with coordinates in PW order.
    Each intended movement is normalized by the corresponding observed level gap.
    """
    low, high = np.asarray(low, float), np.asarray(high, float)
    if low.shape != (2,) or high.shape != (2,) or not np.all(np.isfinite(high - low) & (high > low)):
        raise ValueError("two ordered calibration levels required per register")
    changes = [[], []]
    held = []
    repeated = []
    for pre, post, j, bit in events:
        if np.shape(pre) != (2,) or np.shape(post) != (2,):
            raise ValueError("expected two coordinates")
        before = (np.asarray(pre) - low) / (high - low)
        after = (np.asarray(post) - low) / (high - low)
        if j not in (0, 1) or bit not in (0, 1) or not np.isfinite([before, after]).all():
            raise ValueError("invalid transition")
        held.append((before[1 - j] >= 0.5) == (after[1 - j] >= 0.5))
        if (before[j] >= 0.5) == bit:
            repeated.append((after[j] >= 0.5) == bit)
        else:
            changes[j].append((after - before) * (2 * bit - 1))
    if not all(changes):
        raise ValueError("both target edges required")
    return dict(
        low=low.tolist(),
        high=high.tolist(),
        edges=list(map(len, changes)),
        signed=np.column_stack([np.mean(c, axis=0) for c in changes]).tolist(),
        absolute=np.column_stack([np.mean(np.abs(c), axis=0) for c in changes]).tolist(),
        held=[int(sum(held)), len(held)],
        idempotent=[int(sum(repeated)), len(repeated)],
    )
