"""Count repetition, compare classes of tokens, and build a continuous governor in Qwen4.

repeated_windows finds repeated token windows and pair_auc compares two classes of scores.

The evidence label is supplied by the investigator. A reader score is neither
a probability of correctness nor an intrinsic measure of progress.
"""

import math
from dataclasses import dataclass

import numpy as np

from .dynamics import Integrator
from .latch import Register


def repeated_windows(tokens, width=8):
    """Causal occurrence count of the window ending here, excluding this occurrence."""
    if width < 1:
        raise ValueError("positive window required")
    counts = {}
    out = np.zeros(len(tokens), int)
    for i in range(width, len(tokens) + 1):
        key = tuple(tokens[i - width : i])
        out[i - 1] = counts.get(key, 0)
        counts[key] = out[i - 1] + 1
    return out


def pair_auc(positive, negative):
    """Probability a randomly paired positive outranks a negative, half credit for ties."""
    x, y = np.asarray(positive), np.sort(negative)
    if x.ndim != 1 or y.ndim != 1 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("finite vectors required")
    if not x.size or not y.size:
        return None
    return float(np.mean(np.searchsorted(y, x) + np.searchsorted(y, x, "right")) / (2 * len(y)))


def _solve(x, y, penalty):
    if (
        not np.isfinite(penalty)
        or penalty <= 0
        or x.ndim != 2
        or not all(x.shape)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or len(x) != len(y)
    ):
        raise ValueError("finite aligned observations and positive ridge required")
    if len(x) <= x.shape[1]:
        return np.linalg.solve(x @ x.T + penalty * np.eye(len(x)), y).T @ x
    return np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y).T


def reference(inputs, *, penalty=1.0):
    """Approximate a constant drive on the observed inputs to a bias-free projection."""
    x = np.asarray(inputs, float)
    return _solve(x, np.ones(len(x)), penalty)


@dataclass(frozen=True)
class Signal:
    reference: np.ndarray
    direction: np.ndarray

    def __call__(self, inputs):
        return np.asarray(inputs) @ self.direction


def discover_signal(inputs, labels, *, penalty=100.0):
    """Fit a class-balanced linear contrast, centered and scaled on the negative rows.

    Rows can be causal window averages. Split by entire trajectory before calling.
    Both row types must occur. Calibration is local to the supplied features.
    """
    x, y = np.asarray(inputs, float), np.asarray(labels)
    if x.ndim != 2 or y.shape != (len(x),) or set(y) != {0, 1}:
        raise ValueError("aligned observations of both classes required")
    ref = reference(x, penalty=penalty * 0.01)
    w = np.sqrt(len(y) / (2 * np.bincount(y.astype(int))[y.astype(int)]))
    a = _solve(x * w[:, None], w * (2 * y.astype(float) - 1), penalty)
    neg = x[y == 0]
    scale = (neg @ ref).mean()
    if scale < 0.1:
        raise ValueError("no usable reference feature")
    ref /= scale
    a -= (neg @ a).mean() * ref
    sigma = (neg @ a).std()
    if sigma < 1e-9:
        raise ValueError("degenerate contrast")
    return Signal(ref, a / sigma)


def horizon_shift(layer, heads, reader, strength):
    """Add drive to selected native alpha preactivations. Does not edit scalar biases."""
    heads = tuple(heads)
    if (
        not heads
        or any(h not in range(32) for h in heads)
        or len(set(heads)) != len(heads)
        or np.shape(reader) != (2048,)
        or not np.isfinite(reader).all()
        or not math.isfinite(strength)
        or layer not in range(40)
        or layer % 4 == 3
    ):
        raise ValueError("invalid recurrent projection")
    b = np.zeros((64, 1))
    b[np.asarray(heads) + 32] = strength
    return {f"blk.{layer}.ssm_beta_alpha.weight": (np.asarray(reader)[None, :], b)}


@dataclass(frozen=True)
class Governor:
    """Graded accumulator. A native sigmoid controls writes of a small positive value."""

    register: Register
    signal: Signal
    kernel: np.ndarray
    native_rows: np.ndarray
    alpha_offset: float
    model: Integrator
    intercept: float
    sensitivity: float
    query: float
    exposure: float

    def drive(self, inputs):
        logit = np.asarray(inputs) @ (
            self.intercept * self.signal.reference + self.sensitivity * self.signal.direction
        )
        return np.exp(-np.logaddexp(0, -logit))

    def factors(self, direction=None, *, disable=None):
        """Emit ordinary LoRA factors. 'accumulator' closes writes, 'coupling' hides the read."""
        if disable not in (None, "accumulator", "coupling", "actuator"):
            raise ValueError("unknown ablation")
        r = self.register
        prefix = f"blk.{r.layer}."
        a = np.vstack((self.signal.reference, self.signal.direction, self.native_rows))
        b = np.zeros((12288, 4))
        # The current convolution tap dominates on isolated, allocated coordinates.
        for i, amplitude in [
            (r.address, self.query),
            (2048 + r.address, 48.0),
            (4096 + r.channel, self.model.gain),
        ]:
            b[i, 0] = amplitude / self.kernel.reshape(-1, 4)[i, 3]
        b[8192 + r.channel, 0] = -24 if disable == "coupling" else self.exposure
        gate = np.zeros((64, 4))
        gate[r.head] = (
            [-30, 0, -1, 0] if disable == "accumulator" else [self.intercept, self.sensitivity, -1, 0]
        )
        gate[r.head + 32] = [self.alpha_offset, 0, 0, -1]
        out = {prefix + "attn_qkv_gate.weight": (a, b), prefix + "ssm_beta_alpha.weight": (a, gate)}
        if direction is not None and disable != "actuator":
            if np.shape(direction) != (2048,) or not np.isfinite(direction).all():
                raise ValueError("finite residual direction required")
            pick = np.zeros((1, 4096))
            pick[0, r.channel] = 1
            out[prefix + "ssm_out.weight"] = (pick, np.asarray(direction)[:, None])
        return out


def synthesize_governor(
    allocation,
    accumulator,
    leak,
    signal,
    native,
    *,
    intercept=-6.0,
    sensitivity=1.0,
    query=24.0,
    exposure=2.0,
):
    """Lower an accumulation and zero-equilibrium decay specification into a GDN head.

    Gain is the added pre-SiLU value drive. The model is a nominal approximation.
    Estimate the actual gain, retention and disturbance on separate native replays.
    """
    r = allocation.resource
    if (
        r is None
        or accumulator.kind != "accumulate"
        or leak.kind != "decay"
        or accumulator.target != allocation.chosen
        or leak.target != allocation.chosen
        or leak.parameters["equilibrium"] != 0
    ):
        raise ValueError("expected matched allocated accumulator and zero-centered leak")
    h = r.head
    rate = -math.log(2) / leak.parameters["half_life_tokens"] / float(native["ssm_a"][h])
    kernel = native["kernel"].reshape(8192, 4)
    rows = native["ssm_beta_alpha.weight"].reshape(64, 2048)[[h, h + 32]]
    taps = kernel[[r.address, 2048 + r.address, 4096 + r.channel], 3]
    if (
        not np.isfinite([rate, intercept, sensitivity, query, exposure]).all()
        or rate <= 0
        or np.min(abs(taps)) < 1e-8
        or any(np.shape(a) != (2048,) for a in (signal.direction, signal.reference))
        or not all(
            np.isfinite(a).all()
            for a in (kernel, rows, signal.direction, signal.reference, native["ssm_dt.bias"])
        )
    ):
        raise ValueError("invalid governor calibration")
    offset = rate + math.log(-math.expm1(-rate)) - float(native["ssm_dt.bias"][h])
    model = Integrator(2 ** (-1 / leak.parameters["half_life_tokens"]), accumulator.parameters["gain"], 1)
    return Governor(r, signal, kernel, rows, offset, model, intercept, sensitivity, query, exposure)
