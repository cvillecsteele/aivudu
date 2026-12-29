"""Differential weak writes in existing Qwen4 Gated DeltaNet heads."""

import math
from dataclasses import dataclass, replace

import numpy as np

from .dynamics import Integrator, Primitive
from .latch import Register, _ridge


@dataclass
class Reservoir:
    positive: Register
    negative: Register
    accumulator: Primitive
    leak: Primitive
    readers: np.ndarray
    kernel: np.ndarray
    gates: np.ndarray
    alpha_offset: float
    beta: float

    @property
    def model(self):
        return Integrator(
            2 ** (-1 / self.leak.parameters["half_life_tokens"]),
            self.accumulator.parameters["gain"],
            self.beta,
        )

    def trace(self, rows):
        a, b = self.positive.trajectory(rows), self.negative.trajectory(rows)
        state = a["state"] - b["state"]
        end = self.read(rows["new_state"])
        if abs(end - state[-1]) > 0.001 or not np.isfinite(state).all():
            raise ValueError("differential state replay failed")
        return dict(
            state=state,
            positive=a["state"],
            negative=b["state"],
            decay=a["decay"],
            retention=a["retention"],
            write=a["write"] - b["write"],
            residual=a["residual"] - b["residual"],
            read=a["read"] - b["read"],
        )

    def read(self, state):
        return self.positive.read(state) - self.negative.read(state)

    def factors(
        self,
        *,
        direction=None,
        native_decay=False,
        disable_writer=False,
        compensate=True,
        threshold=0.5,
        key_gain=128.0,
    ):
        # Rows are reference, positive, negative, query, native beta and native alpha.
        r = self.positive
        prefix = f"blk.{r.layer}."
        a = np.vstack((self.readers, self.gates))
        b = np.zeros((12288, len(a)))
        w = self.kernel.reshape(-1, 4)
        key = r.address + 2048
        b[key, :3] = (
            np.array([-key_gain * threshold, key_gain, key_gain] if compensate else [-65, 128, 128])
            / w[key, 3]
        )
        b[r.address, [0, 3]] = np.array([-20, 48]) / w[r.address, 3]
        for i, reg in enumerate((r, self.negative), 1):
            v = 4096 + reg.channel
            bias = 2.5 if compensate else 8.0
            b[v, [0, i]] = np.array([-bias, bias + self.model.gain / self.beta]) / w[v, 3]
            b[8192 + reg.channel, [0, 3]] = [-16, 36]
        if disable_writer:
            b[key, 1:3] = 0
        gate = np.zeros((64, len(a)))
        gate[r.head, [0, 4]] = [math.log(self.beta / (1 - self.beta)), -1]
        if compensate:
            slope = (1 + bias * self.beta / self.model.gain) / (1 - self.beta)
            gate[r.head, :3] += [slope, -slope, -slope]
        if not native_decay:
            gate[r.head + 32, [0, 5]] = [self.alpha_offset, -1]
        result = {prefix + "attn_qkv_gate.weight": (a, b), prefix + "ssm_beta_alpha.weight": (a, gate)}
        if direction is not None:
            pick = np.zeros((1, 4096))
            pick[0, [r.channel, self.negative.channel]] = [1, -1]
            result[prefix + "ssm_out.weight"] = (pick, np.asarray(direction).reshape(2048, 1))
        return result


def synthesize_integrator(
    allocation, accumulator, leak, *, native, inputs, signal, query, beta=0.025, penalty=2.0, event_weight=1.0
):
    if (
        allocation.resource is None
        or accumulator.target != allocation.chosen
        or leak.target != allocation.chosen
    ):
        raise ValueError("mismatched allocation")
    if accumulator.kind != "accumulate" or leak.kind != "decay" or leak.parameters["equilibrium"] != 0:
        raise ValueError("requires signed accumulation and zero-centered decay")
    if (
        not np.isfinite(penalty)
        or penalty <= 0
        or np.shape(inputs) != (len(inputs), 2048)
        or not np.isfinite(inputs).all()
    ):
        raise ValueError("expected finite normalized rows and positive ridge penalty")
    if not 0 < beta < 1:
        raise ValueError("invalid partial update")
    reg = allocation.resource
    h = reg.head
    k = native["kernel"].reshape(-1, 4)
    taps = k[4096 + 128 * h : 4096 + 128 * (h + 1)]
    iso = abs(taps[:, 3]) / np.maximum(abs(taps[:, :3]).sum(1), 1e-10)
    quiet = (native["values"].reshape(-1, 32, 128)[:, h].std(0) < 0.035) & (
        native["output"].reshape(-1, 32, 128)[:, h].std(0) < 0.14
    )
    quiet[reg.value] = False
    value = int(np.argmax(iso * quiet))
    if iso[value] * quiet[value] < 1:
        raise ValueError("no second isolated value direction")
    neg = replace(reg, value=value)
    if min(abs(k[[reg.address, reg.address + 2048, 4096 + reg.channel, 4096 + neg.channel], 3])) < 1e-8:
        raise ValueError("missing direct convolution tap")
    signal = np.asarray(signal)
    query = np.asarray(query)
    if (
        signal.shape != (len(inputs),)
        or set(signal) != {-1, 0, 1}
        or query.shape != signal.shape
        or query.dtype != np.bool_
        or not query.any()
        or query.all()
    ):
        raise ValueError("signed events, idle and read controls required")
    y = np.column_stack((np.ones(len(inputs)), signal == 1, signal == -1, query))
    if not np.isfinite(event_weight) or event_weight <= 0:
        raise ValueError("invalid event weight")
    weights = np.where((signal != 0) | query, np.sqrt(event_weight), 1)[:, None]
    rows = inputs * weights
    if len(rows) > rows.shape[1] and penalty > 0:
        readers = np.linalg.solve(rows.T @ rows + penalty * np.eye(rows.shape[1]), rows.T @ (y * weights)).T
    else:
        readers = _ridge(rows, y * weights, penalty)
    g = native["ssm_beta_alpha.weight"].reshape(64, -1)[[h, h + 32]]
    rate = -math.log(2) / leak.parameters["half_life_tokens"] / float(native["ssm_a"][h])
    offset = rate + math.log(-math.expm1(-rate)) - float(native["ssm_dt.bias"][h])
    return Reservoir(reg, neg, accumulator, leak, readers, k, g, offset, beta)


@dataclass
class SampledLink:
    source: Reservoir
    target: Reservoir
    direction: np.ndarray
    readers: np.ndarray

    def factors(self, spec, *, independent=True, disable=None):
        """Sample source on an ordinary event, adding a regulated pulse to the target."""
        from .composition import compose_factors
        from .dynamics import transfer

        if (spec.source, spec.target) != (self.source.accumulator.target, self.target.accumulator.target):
            raise ValueError("endpoints differ from fitted path")
        if disable not in (None, "writer", "drive", "relay"):
            raise ValueError("unknown ablation")
        y = self.target
        r = y.positive
        prefix = f"blk.{r.layer}."
        baseline = y.model.gain
        slope = transfer(spec, baseline)
        if disable == "drive":
            slope = 0
        b = np.zeros((12288, 2))
        gate = np.zeros((64, 2))
        key = 2048 + r.address
        v = 4096 + r.channel
        b[key, 0] = 128 / y.kernel[key, 3]
        b[v] = np.array([2.5 + baseline / y.beta, slope / y.beta]) / y.kernel[v, 3]
        gate[r.head, 0] = -(1 + 2.5 * y.beta / baseline) / (1 - y.beta)
        if disable == "writer":
            b[:] = gate[:] = 0
        link = {
            prefix + "attn_qkv_gate.weight": (self.readers, b),
            prefix + "ssm_beta_alpha.weight": (self.readers, gate),
        }
        readers = y.readers.copy()
        if not independent:
            readers[1:3] = 0
        return compose_factors(
            self.source.factors(direction=None if disable == "relay" else self.direction),
            replace(y, readers=readers).factors(),
            link,
        )


def synthesize_link(
    source, target, direction, downstream, events, amplitudes, *, penalty=40, event_weight=12
):
    """Learn two rows analytically from downstream captures with the source relay installed."""
    x = np.asarray(downstream, float)
    mask = np.asarray(events)
    state = np.asarray(amplitudes, float)
    if source.positive.layer >= target.positive.layer:
        raise ValueError("requires forward same-token path")
    if (
        x.shape != (len(x), 2048)
        or mask.dtype != np.bool_
        or mask.shape != (len(x),)
        or state.shape != mask.shape
        or mask.all()
        or len(np.unique(state[mask])) < 3
        or not np.isfinite(state).all()
        or not np.isfinite(event_weight)
        or event_weight <= 0
        or np.shape(direction) != (2048,)
        or not np.isfinite(direction).all()
    ):
        raise ValueError("need finite downstream inputs with idle and graded event examples")
    w = np.where(mask, np.sqrt(event_weight), 1.0)[:, None]
    a = _ridge(x * w, np.column_stack((mask, mask * state)) * w, penalty)
    return SampledLink(source, target, direction, a)


def transplant(probe, register, amplitude, snapshot, *, second=False):
    """Diagnostic only. Hold the other rail fixed, verify the complete pre-update bank."""
    r = register.positive if isinstance(register, Reservoir) else register
    before = snapshot.copy()
    if isinstance(register, Reservoir):
        amplitude += register.negative.read(before)
    probe.patch(r.head, r.value, r.key, amplitude, second=second)
    before.reshape(4096, 128)[r.channel, r.key] = amplitude
    return before


def calibrate_link(link, downstream, levels, *, limit, penalty=12, reset_drive=False):
    """Constrain pulse, drive and independent writer cross-talk on matched event captures.

    Changes to the destination's reference, event rows and drive are the joint
    minimum ridge correction from the existing candidate. Reverify after fitting.
    """
    x = np.asarray(downstream, float)
    v = np.asarray(levels, float)
    if (
        not np.isfinite(limit)
        or limit <= 0
        or v.shape != (len(x),)
        or not np.isfinite(v).all()
        or x.shape != (len(x), 2048)
        or not (v.min() <= -limit and v.max() >= limit and 0 in v)
    ):
        raise ValueError("provide signed sweeps spanning the interval")
    base = np.vstack((link.target.readers[:3], link.readers))
    if reset_drive:
        base[-1] = 0
    y = np.zeros((len(v), 5))
    y[:, 0] = y[:, 3] = 1
    y[:, 4] = np.clip(v, -limit, limit)
    fit = base + _ridge(x, y - x @ base.T, penalty)
    target = replace(link.target, readers=np.vstack([fit[:3], link.target.readers[3]]))
    return replace(link, target=target, readers=fit[3:])


def synthesize_regulator(link, spec, *, single=False, direction=None, direct=False):
    """Use an existing latch port, with a one-sided key and a second threshold on decay.

    The downstream head belongs to this latch instead of the second integrator.
    """
    from .composition import compose_factors
    from .latch import Latch

    y = link.target
    if (
        spec.kind != "hysteresis"
        or spec.target != y.accumulator.target
        or spec.source != link.source.accumulator.target
    ):
        raise ValueError("expected hysteresis on this sampled path")
    upper, lower = spec.parameters["activate_at"], spec.parameters["deactivate_at"]
    if single:
        upper = lower = (upper + lower) / 2
    reg = y.positive
    # reference, pulse, drive and the read port
    a = np.vstack((y.readers[0], link.readers, y.readers[3]))
    factors = Latch(reg, a, y.kernel).factors(direction=direction)
    prefix = f"blk.{reg.layer}."
    _, b = factors[prefix + "attn_qkv_gate.weight"]
    key = 2048 + reg.address
    b[key] = np.array([-32 - 650 * upper, 32, 650, 0]) / y.kernel[key, 3]
    # On the falling edge the native softplus opens the forget gate. Cancel
    # the original alpha row, retaining the model's dt bias and decay scale.
    gate = np.zeros((64, 5))
    gate[reg.head, :4] = [0, 18, 0, 0]
    gate[32 + reg.head] = [-24 + 500 * lower, 24, -500, 0, -1]
    if direct:
        b[key] = np.array([-800 * upper, 0, 800, 0]) / y.kernel[key, 3]
        v = 4096 + reg.channel
        b[v] = np.array([5, 8, 0, 0]) / y.kernel[v, 3]
        gate[reg.head, :4] = [-8, 24, 0, 0]
        gate[32 + reg.head] = [800 * lower, 0, -800, 0, -1]
    factors[prefix + "ssm_beta_alpha.weight"] = (np.vstack((a, y.gates[1])), gate)
    return compose_factors(link.source.factors(direction=link.direction), factors)


def allocate_pair(graph, requirements, existing=()):
    """Provisional binary-memory screens only. Reserve distinct layers in signal order."""
    req = replace(requirements, separate_layers=True)
    first = graph.available(req, existing)
    if first.resource is None:
        raise ValueError("no upstream reservoir")
    second = graph.available(req, [*existing, first.chosen])
    if second.resource is None:
        raise ValueError("no downstream reservoir")
    return tuple(sorted((first, second), key=lambda s: s.resource.layer))


def compile_dynamics(source, *, target=None, link=None, specs=(), independent=True):
    """Compile one or two ordered reservoirs, or one sampled writer/regulator.

    Require exact fitted endpoints. A latch uses the downstream bank exclusively.
    """
    from .composition import export_composition
    from .dynamics import Candidate, transfer

    claims = (source.accumulator, source.leak)
    specs = tuple(specs)
    if link is None:
        if specs:
            raise ValueError("need an observed link for regulation")
        parts = [source.factors()]
        if target is not None:
            if target.positive.layer <= source.positive.layer:
                raise ValueError("overlapping or reversed allocation")
            claims += (target.accumulator, target.leak)
            parts.append(target.factors())
    else:
        if source is not link.source or target is not link.target or not specs:
            raise ValueError("pass the fitted endpoints and a regulation request")
        if specs[0].kind == "hysteresis":
            if len(specs) != 1:
                raise ValueError("latch owns downstream head")
            parts = [synthesize_regulator(link, specs[0], direct=True)]
        else:
            if independent:
                claims += (target.accumulator, target.leak)
            for s in specs:
                if (s.source, s.target) != (specs[0].source, specs[0].target) or not np.isclose(
                    transfer(s, target.model.gain), transfer(specs[0], target.model.gain)
                ):
                    raise ValueError("one writer requires a common signed slope")
            parts = [link.factors(specs[0], independent=independent)]
    return Candidate(claims + specs, export_composition(*parts))
