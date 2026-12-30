"""Store one bit in Qwen4: set it on one event, clear it on another and read it later."""

from dataclasses import dataclass, replace

import numpy as np

from .gguf import lora_gguf


@dataclass(frozen=True)
class Register:
    layer: int
    head: int
    value: int
    key: int

    def __post_init__(self):
        if not (
            0 <= self.layer < 40
            and self.layer % 4 != 3
            and 0 <= self.head < 32
            and 0 <= self.value < 128
            and 0 <= self.key < 128
        ):
            raise ValueError("invalid Qwen4 recurrent address")

    @property
    def address(self):
        return self.head % 16 * 128 + self.key

    @property
    def channel(self):
        return self.head * 128 + self.value

    def read(self, state):
        return float(state.reshape(4096, 128)[self.channel, self.key])

    def trajectory(self, rows):
        """Replay one value row of the observed block in storage order (value, key)."""
        k = rows["k_conv_predelta"].reshape(-1, 16, 128)[:, self.head % 16].astype(float)
        q = rows["q_conv_predelta"].reshape(-1, 16, 128)[:, self.head % 16].astype(float)
        v = rows["conv_output_silu"].reshape(-1, 8192)[:, 4096 + self.channel]
        b = rows["beta_sigmoid"].reshape(-1, 32)[:, self.head]
        decay = np.exp(rows["gate"].reshape(-1, 32)[:, self.head].astype(float))
        s = rows["state_predelta"].reshape(4096, 128)[self.channel].astype(float)
        m = s[self.key]
        out = []
        for key, query, value, beta, alpha in zip(k, q, v, b, decay, strict=True):
            u = key[self.key]
            a = alpha * (1 - beta * u * u)
            write = beta * u * value
            predicted = a * s[self.key] + write
            m = a * m + write
            s *= alpha
            s += key * (beta * (value - s @ key))
            out.append([s[self.key], m, alpha, a, write, s[self.key] - predicted, s @ query / np.sqrt(128)])
        return dict(
            zip(
                ("state", "estimate", "decay", "retention", "write", "residual", "read"),
                np.array(out).T,
                strict=True,
            )
        )


def _ridge(x, targets, penalty):
    """Dual ridge projection. Weight differences are solved in one linear system."""
    x = np.asarray(x, float)
    if x.ndim != 2 or not np.isfinite(x).all() or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("expected finite input rows and a positive ridge penalty")
    return np.linalg.solve(x @ x.T + penalty * np.eye(len(x)), targets).T @ x


@dataclass
class Latch:
    register: Register
    readers: np.ndarray
    kernel: np.ndarray
    key_bias: float = 90.0
    key_gain: float = 140.0
    beta_gain: float = 16.0
    value_gain: float = 22.0
    query_gain: float = 32.0
    gate_gain: float = 34.0

    def scores(self, inputs):
        """Return reference, SET, RESET and read scores for normalized block inputs."""
        return np.asarray(inputs) @ self.readers.T

    def with_read_port(self, active, quiet, *, penalty=8.0):
        """Retarget only the query and output gate, preserving the transition circuit."""
        if min(len(active), len(quiet)) == 0:
            raise ValueError("supply active and quiet normalized block inputs")
        rows = np.vstack((active, quiet))
        if rows.shape[1] != 2048:
            raise ValueError("invalid block width")
        targets = (np.arange(len(rows)) < len(active)).astype(float)
        readers = self.readers.copy()
        readers[3] = _ridge(rows, targets, penalty)
        return replace(self, readers=readers)

    def reader(self):
        """Select the gated register channel at the input of the SSM output projection."""
        pick = np.zeros(4096)
        pick[self.register.channel] = 1.0
        return pick

    def factors(self, *, disable=None, boost=0.0, direction=None):
        """Route the register into a caller-specified residual direction or a seeded probe."""
        reg = self.register
        q, k, v, z = reg.address, 2048 + reg.address, 4096 + reg.channel, 8192 + reg.channel
        # Constant reference feature, SET, RESET and read request.
        a = self.readers.copy()
        b = np.zeros((12288, 4))
        gate = np.zeros((64, 4))
        w = self.kernel.reshape(-1, 4)
        b[k] = np.array([-self.key_bias, self.key_gain, self.key_gain, 0]) / w[k, 3]
        b[v] = np.array([-10, self.value_gain, 0, 0]) / w[v, 3]
        b[q] = np.array([-15, 0, 0, self.query_gain]) / w[q, 3]
        b[z] = [-14, 0, 0, self.gate_gain]
        gate[reg.head] = [0, self.beta_gain, self.beta_gain, 0]
        if disable in ("set", "reset", "reader"):
            a[{"set": 1, "reset": 2, "reader": 3}[disable]] = 0
        elif disable not in (None, "output"):
            raise ValueError("unknown ablation")
        prefix = f"blk.{reg.layer}."
        factors = {prefix + "attn_qkv_gate.weight": (a, b), prefix + "ssm_beta_alpha.weight": (a, gate)}
        if direction is not None and boost:
            raise ValueError("use a custom residual direction or a seeded boost")
        if boost:
            direction = np.random.default_rng(42).choice([-1, 1], 2048) * boost
        if direction is not None:
            if np.shape(direction) != (2048,) or not np.isfinite(direction).all():
                raise ValueError("expected a finite residual direction")
            pick = np.zeros((4, 4096))
            pick[0] = self.reader()
            writer = np.zeros((2048, 4))
            writer[:, 0] = direction
            factors[prefix + "ssm_out.weight"] = (pick, writer)
        return factors

    def gguf(self, *, output=None, disable=None, boost=0.0, direction=None):
        factors = self.factors(disable=disable, boost=boost, direction=direction)
        if output is not None and disable != "output":
            factors["output.weight"] = output
        # Different plans can have different ranks. Pad both axes to preserve B @ A.
        rank = max(a.shape[0] for a, _ in factors.values())
        for name, (a, b) in factors.items():
            if a.shape[0] != b.shape[1]:
                raise ValueError("mismatched projection rank")
            pad = rank - a.shape[0]
            if pad:
                factors[name] = (np.pad(a, ((0, pad), (0, 0))), np.pad(b, ((0, 0), (0, pad))))
        return lora_gguf(factors, architecture="qwen4exp")


def compile_latch(register, kernel, inputs, events, *, penalty=8.0):
    """Events label rows of the unmodified block input as idle, SET, RESET or read."""
    inputs = np.asarray(inputs)
    events = np.asarray(events)
    kernel = np.asarray(kernel)
    if kernel.size != 8192 * 4 or not np.isfinite(kernel).all():
        raise ValueError("invalid Qwen4 convolution")
    taps = kernel.reshape(-1, 4)[[register.address, register.address + 2048, 4096 + register.channel], 3]
    if np.any(abs(taps) < 1e-8):
        raise ValueError("selected address has a vanishing current tap")
    if events.ndim != 1 or inputs.shape != (len(events), 2048) or set(events) != {0, 1, 2, 3}:
        raise ValueError("expected aligned inputs and all four event classes")
    targets = np.column_stack((np.ones(len(events)), events == 1, events == 2, events == 3))
    readers = _ridge(inputs, targets, penalty)
    return Latch(register, readers, kernel)


def readout_factors(zero, one, protected, tokens, vocab_size, gains=(34.0, 26.0)):
    """Compile two competing first-token writes from downstream observations."""
    if len(tokens) != 2 or len(set(tokens)) != 2 or len(gains) != 2:
        raise ValueError("expected two distinct output tokens and gains")
    if min(len(zero), len(one), len(protected)) == 0:
        raise ValueError("missing output states")
    x = np.vstack((zero, one, protected))
    labels = np.repeat([0, 1, 2], [len(zero), len(one), len(protected)])
    targets = np.array([[1, -0.25], [-0.25, 1], [-0.16, -0.16]])[labels]
    a = np.zeros((4, x.shape[1]))
    a[:2] = _ridge(x, targets, 50.0)
    b = np.zeros((vocab_size, 4))
    for i, (token, gain) in enumerate(zip(tokens, gains, strict=True)):
        if not 0 <= token < vocab_size or not np.isfinite(gain) or gain <= 0:
            raise ValueError("invalid output write")
        b[token, i] = gain
    return a, b


@dataclass(frozen=True)
class Candidate:
    register: Register
    mean_log_decay: float
    key_isolation: float
    value_isolation: float
    value_sd: float
    output_sd: float


def discover_registers(layer, observations, *, value_limit=0.01, output_limit=0.1):
    """Rank heads by decay, choosing isolated convolution taps on quiet value channels.

    Observations are native single-sequence dumps from the same recurrent block.
    Isolation measures current tap magnitude divided by total delayed magnitude.
    """
    rows = list(observations)
    if not rows:
        raise ValueError("empty discovery ensemble")
    w = rows[0]["kernel"].reshape(8192, 4)
    isolation = abs(w[:, 3]) / np.maximum(abs(w[:, :3]).sum(1), 1e-12)
    qk = np.minimum(isolation[:2048], isolation[2048:4096]).reshape(16, 128)
    values = isolation[4096:].reshape(32, 128)
    gate = np.vstack([r["gate"].reshape(-1, 32) for r in rows]).mean(0)
    v = np.vstack([r["conv_output_silu"].reshape(-1, 8192)[:, 4096:] for r in rows]).std(0).reshape(32, 128)
    o = np.vstack([r["final_output"].reshape(-1, 4096) for r in rows]).std(0).reshape(32, 128)
    candidates = []
    for h in range(32):
        g = h % 16
        k = int(qk[g].argmax())
        eligible = (v[h] <= value_limit) & (o[h] <= output_limit)
        j = int(np.where(eligible, values[h], 0).argmax())
        if not eligible[j] or min(qk[g, k], values[h, j]) <= 0:
            continue
        candidates.append(
            Candidate(
                Register(layer, h, j, k), *map(float, (gate[h], qk[g, k], values[h, j], v[h, j], o[h, j]))
            )
        )
    return sorted(candidates, key=lambda c: -c.mean_log_decay)
