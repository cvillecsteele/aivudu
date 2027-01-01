"""One-shot Qwen4 GDN gate pulses on an independently restored suffix."""

import math
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np


def index(x, n):
    return type(x) is int and 0 <= x < n


@dataclass(frozen=True)
class Pulse:
    """Offset from the suffix start, runtime head, log retention and beta logit increments."""

    offset: int
    head: int
    log_keep: float = 0.0
    beta_drive: float = 0.0

    def __post_init__(self):
        if not index(self.offset, 8192) or not index(self.head, 32):
            raise ValueError("invalid token or head")
        if not all(type(x) in (int, float) and math.isfinite(x) for x in (self.log_keep, self.beta_drive)):
            raise ValueError("nonfinite pulse")
        if not (-32 <= self.log_keep <= 0 and -32 <= self.beta_drive <= 32):
            raise ValueError("invalid gate drive")


WIDTHS = dict(
    hc_mixed=2048,
    beta_alpha=64,
    beta_sigmoid=32,
    gate=32,
    q_conv_predelta=2048,
    k_conv_predelta=2048,
    conv_output_silu=8192,
)


def validate(layers, pulses, retention, n):
    if (
        not layers
        or len(set(layers)) != len(layers)
        or any(not index(layer, 40) or layer % 4 == 3 for layer in layers)
    ):
        raise ValueError("choose distinct recurrent layers")
    if not 1 <= n <= 512 or not set(pulses) <= set(layers):
        raise ValueError("bad suffix or pulse layer")
    for (layer, head), f in retention.items():
        if layer not in layers or not index(head, 32) or type(f) not in (float, int) or not 0 <= f <= 1:
            raise ValueError("invalid state retention")
    for layer, seq in pulses.items():
        used = set()
        for p in seq:
            if (
                not isinstance(p, Pulse)
                or p.offset >= n
                or (layer, p.head) in retention
                or (p.offset, p.head) in used
            ):
                raise ValueError("overlap or unavailable pulse")
            used.add((p.offset, p.head))


def check(raw, layer, seq, n):
    """Verify full gate buffers, including all untouched tokens and heads."""

    def get(name, width):
        v = raw[f"{name}-{layer}"]
        if v.size != width * n or not np.isfinite(v).all():
            raise RuntimeError("invalid GDN trace " + name)
        return v.reshape(n, width)

    obs = {k: get(k, w) for k, w in WIDTHS.items()}
    for name, w in (("gate", 32), ("beta_alpha", 64)):
        expected = get("before_" + name, w).copy()
        for p in seq:
            expected[p.offset, p.head] += np.float32(p.log_keep if name == "gate" else p.beta_drive)
        if not np.array_equal(obs[name], expected):
            raise RuntimeError("gate readback mismatch " + name)
    if (obs["gate"] > 0).any() or not np.allclose(
        obs["beta_sigmoid"],
        1 / (1 + np.exp(-obs["beta_alpha"][:, :32].astype(float))),
        atol=2e-6,
        rtol=1e-5,
    ):
        raise RuntimeError("invalid gate or beta")
    for key in ("state", "end"):
        x = raw[f"{key}-{layer}"]
        if x.shape != (524288,) or not np.isfinite(x).all():
            raise RuntimeError("invalid state")


@contextmanager
def history(lab, ids, cut, layers, *, length=4608, adapter=None, cap=1024 << 20):
    """Own one prefix. Yield a callable returning raw arrays and greedy output."""
    ids = list(ids)
    layers = tuple(layers)
    if not index(cut, len(ids)) or len(ids) > length:
        raise ValueError("bad cut")
    n = len(ids) - cut
    validate(layers, {}, {}, n)
    lab.context(slots=1, length=length, adapter=adapter, hooked=True)
    lab.want([])
    lab.steer([])
    with lab._prefix(ids[:cut], cap):

        def run(pulses=None, *, retention=None, limit=0, mode="restore", watch=()):
            pulses = {k: tuple(v) for k, v in (pulses or {}).items()}
            retention = dict(retention or {})
            validate(layers, pulses, retention, n)
            if (
                mode not in ("restore", "split")
                or not index(limit, length - len(ids) + 1)
                or any(not index(layer, 40) for layer in watch)
            ):
                raise ValueError("invalid branch")
            memory = [(layer, False, head * 16384, float(f)) for (layer, head), f in retention.items()]
            events = [(layer, pulses.get(layer, ())) for layer in layers]
            taps = {(len(ids) - 1, layer): {} for layer in watch}
            raw, row = lab._branch(ids, cut, mode, taps, limit, memory=memory, regulation=events)
            for layer, seq in events:
                check(raw, layer, seq, n)
                if any(target == layer for target, _ in retention):
                    expected = raw[f"state-{layer}"].copy().reshape(32, -1)
                    for (target, head), f in retention.items():
                        if target == layer:
                            expected[head] = expected[head] * np.float32(f) if f else 0
                    if expected.tobytes() != raw[f"applied-state-{layer}"].tobytes():
                        raise RuntimeError("state mismatch")
            return raw, row

        yield run


def trajectory(state, log_keep, beta, k, v, q):
    """Replay one head in value,key order. Return token metrics, reads and terminal matrix."""
    s = np.array(state, dtype=float, copy=True)
    k, v, q = [np.asarray(x, float) for x in (k, v, q)]
    if (
        s.shape != (128, 128)
        or k.shape != v.shape
        or q.shape != v.shape
        or k.shape != (len(beta), 128)
        or not len(beta)
    ):
        raise ValueError("invalid recurrent layout")
    rows = []
    reads = []
    for g, b, key, val, query in zip(log_keep, beta, k, v, q, strict=True):
        if not g <= 0 or not 0 <= b <= 1:
            raise ValueError("bad drive")
        a = math.exp(g)
        prior = np.linalg.norm(s)
        s *= a
        error = val - s @ key
        u = b * np.outer(error, key)
        s += u
        read = s @ query / np.sqrt(128)
        reads.append(read)
        rows.append(
            [
                prior,
                a,
                b,
                np.linalg.norm(error),
                np.linalg.norm(u),
                np.linalg.norm(s),
                np.linalg.norm(read),
            ]
        )
    if not np.isfinite(rows).all():
        raise ValueError("nonfinite trajectory")
    return np.array(rows), np.array(reads), s
