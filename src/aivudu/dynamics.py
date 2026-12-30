"""Specify state that accumulates, decays, inhibits or amplifies, and predict its course."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Primitive:
    kind: str
    source: str
    target: str
    parameters: dict
    tolerances: dict

    def __post_init__(self):
        if not self.source or not self.target:
            raise ValueError("source and target resource identifiers required")
        for group in (self.parameters, self.tolerances):
            if any(not np.isfinite(value).all() for value in group.values()):
                raise ValueError("nonfinite specification")


def accumulate(source, target, *, gain=0.25, operating_range=(-1.0, 1.0), max_nrmse=0.15, min_direction=0.90):
    lo, hi = operating_range
    if not (lo < hi and gain > 0 and max_nrmse > 0 and 0 < min_direction <= 1):
        raise ValueError("invalid accumulator")
    return Primitive(
        "accumulate",
        source,
        target,
        dict(gain=gain, operating_range=(lo, hi)),
        dict(max_nrmse=max_nrmse, min_direction=min_direction),
    )


def decay(target, *, half_life_tokens, equilibrium=0.0, relative_error=0.25):
    if half_life_tokens <= 0 or relative_error < 0:
        raise ValueError("invalid decay")
    return Primitive(
        "decay",
        "token",
        target,
        dict(half_life_tokens=half_life_tokens, equilibrium=equilibrium),
        dict(relative_error=relative_error),
    )


@dataclass(frozen=True)
class Integrator:
    retention: float
    gain: float
    event_loss: float = 0.0
    equilibrium: float = 0.0

    def __post_init__(self):
        if not (
            0 < self.retention <= 1
            and 0 <= self.event_loss <= 1
            and math.isfinite(self.gain)
            and math.isfinite(self.equilibrium)
        ):
            raise ValueError("invalid reduced dynamics")

    def step(self, x, u):
        return (
            self.equilibrium
            + self.retention * (x - self.equilibrium) * (1 - self.event_loss * abs(u))
            + self.gain * u
        )

    def simulate(self, inputs, initial=0.0):
        result = []
        for signal in inputs:
            initial = self.step(initial, float(signal))
            result.append(initial)
        return np.asarray(result)

    def residual(self, values, inputs, initial=0.0):
        values, inputs = np.asarray(values, float), np.asarray(inputs, float)
        if values.ndim != 1 or inputs.shape != values.shape or not values.size:
            raise ValueError("aligned scalar trajectories required")
        return values - self.step(np.r_[initial, values[:-1]], inputs)

    @property
    def half_life(self):
        return math.log(0.5) / math.log(self.retention) if self.retention < 1 else math.inf


def characterize_integrator(model, states, signal, operating_range):
    """Free rollout from zero. Keep event innovations distinct from idle disturbance."""
    x, u = np.asarray(states, float), np.asarray(signal, float)
    width = operating_range[1] - operating_range[0]
    if not np.isfinite(width) or width <= 0 or not np.isfinite(x).all() or not np.isfinite(u).all():
        raise ValueError("invalid trajectory or range")
    residual = model.residual(x, u)
    pred = model.simulate(u)
    event = u != 0
    pre = np.r_[0, x[:-1]]
    signed = np.sign(u) * (x - pre)
    innovation = x - model.step(pre, np.zeros_like(pre))

    def rms(a):
        return float(np.sqrt(np.mean(a**2))) if a.size else None

    return dict(
        prediction=pred.tolist(),
        residual=residual.tolist(),
        nrmse=rms(x - pred) / width,
        outside=int(((x < operating_range[0]) | (x > operating_range[1])).sum()),
        direction=float(np.mean(signed[event] > 0)) if event.any() else None,
        correct=int((signed > 0).sum()),
        events=int(event.sum()),
        increments=signed[event].tolist(),
        inputs=pre[event].tolist(),
        contribution=(innovation * np.sign(u))[event].tolist(),
        event_rmse=rms(residual[event]),
        idle_rmse=rms(residual[~event]),
        peak_idle=float(abs(residual[~event]).max(initial=0)),
    )


def verify(spec, metrics):
    """Apply all declared numeric constraints. Missing measurements fail closed."""
    checks = {}
    for key, bound in spec.tolerances.items():
        field = key.removeprefix("min_").removeprefix("max_")
        value = metrics.get(field)
        checks[key] = bool(
            value is not None
            and math.isfinite(value)
            and value >= 0
            and (value <= 1 if key.startswith("min_") else True)
            and (value >= bound if key.startswith("min_") else value <= bound)
        )
    passed = bool(checks) and all(checks.values())
    return dict(status="verified" if passed else "failed", checks=checks, metrics=metrics)


def inhibit(source, target, *, strength=0.5, amplitude=0.5, max_error=0.2, min_monotone=0.9):
    """Fractional reduction of a sampled writer at negative source amplitude."""
    if not 0 < strength < 1 or amplitude <= 0 or max_error < 0 or not 0 < min_monotone <= 1:
        raise ValueError("invalid inhibitory regulation")
    return Primitive(
        "inhibit",
        source,
        target,
        dict(ratio=1 - strength, at=-amplitude),
        dict(max_error=max_error, min_monotone=min_monotone),
    )


def amplify(source, target, *, gain=1.5, amplitude=0.5, max_error=0.2, min_monotone=0.9):
    if gain <= 1 or amplitude <= 0 or max_error < 0 or not 0 < min_monotone <= 1:
        raise ValueError("invalid amplification")
    return Primitive(
        "amplify",
        source,
        target,
        dict(ratio=gain, at=amplitude),
        dict(max_error=max_error, min_monotone=min_monotone),
    )


def couple(source, target, *, gain=0.25, latency_tokens=0, min_monotone=0.90, max_error=0.1):
    if latency_tokens != 0 or gain == 0 or max_error < 0 or not 0 < min_monotone <= 1:
        raise ValueError("requires same-token transfer with nonzero slope")
    return Primitive(
        "couple",
        source,
        target,
        dict(gain=gain, latency_tokens=0),
        dict(max_error=max_error, min_monotone=min_monotone),
    )


def transfer(spec, baseline):
    """Convert a fractional regulation request to a sampled coupling coefficient."""
    if spec.kind == "couple":
        return spec.parameters["gain"]
    if spec.kind not in ("amplify", "inhibit") or not baseline > 0:
        raise ValueError("need a sampled writer")
    return baseline * (spec.parameters["ratio"] - 1) / spec.parameters["at"]


def response_curve(spec, amplitudes, changes):
    """Rows are matched histories. Columns are causal interventions in source order."""
    x, y = np.asarray(amplitudes, float), np.asarray(changes, float)
    if (
        x.ndim != 1
        or len(x) < 3
        or y.ndim != 2
        or not len(y)
        or y.shape[1] != len(x)
        or not np.all(np.diff(x) > 0)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or 0 not in x
    ):
        raise ValueError("need ordered, finite, aligned sweeps including zero")
    slope = (y @ (x - x.mean())) / np.sum((x - x.mean()) ** 2)
    sign = np.sign(transfer(spec, 1))
    rising = (sign * np.diff(y, axis=1) > 0).all(axis=1)
    metrics = dict(
        histories=len(y),
        monotone=float(rising.mean()),
        slope=float(slope.mean()),
        slope_sd=float(slope.std()),
        means=y.mean(axis=0).tolist(),
        grid=x.tolist(),
        affine_rmse=float(np.sqrt(np.mean((y - y.mean(1)[:, None] - np.outer(slope, x - x.mean())) ** 2))),
    )
    if spec.kind == "couple":
        metrics["error"] = abs(metrics["slope"] - spec.parameters["gain"])
    else:
        baseline = y[:, x == 0].ravel()
        if spec.parameters["at"] not in x:
            raise ValueError("missing requested amplitude")
        valid = baseline > 1e-6
        metrics["invalid_baselines"] = int((~valid).sum())
        if valid.all():
            ratios = y[:, x == spec.parameters["at"]].ravel() / baseline
            metrics["ratio"] = float(ratios.mean())
            metrics["error"] = float(np.mean(abs(ratios - spec.parameters["ratio"])))
    return verify(spec, metrics)


def hysteresis(source, target, *, activate_at, deactivate_at, min_path=0.90):
    if activate_at <= deactivate_at or not 0 < min_path <= 1:
        raise ValueError("ordered switching thresholds required")
    return Primitive(
        "hysteresis",
        source,
        target,
        dict(activate_at=activate_at, deactivate_at=deactivate_at),
        dict(min_path=min_path, min_improved=1),
    )


def switching(spec, values, initial=False):
    if spec.kind != "hysteresis":
        raise ValueError("requires a hysteresis specification")
    out = []
    for v in values:
        if not np.isfinite(v):
            raise ValueError("invalid source")
        if v > spec.parameters["activate_at"]:
            initial = True
        elif v < spec.parameters["deactivate_at"]:
            initial = False
        out.append(initial)
    return np.asarray(out, bool)


@dataclass(frozen=True)
class Requirements:
    storage: str
    connectivity: str
    measurements: tuple[str, ...]


def requirements(spec):
    if spec.kind in ("accumulate", "decay"):
        return Requirements(
            "signed reservoir", "local", ("signed_increment", "range", "idle_drift", "half_life")
        )
    if spec.kind == "hysteresis":
        return Requirements(
            "persistent latch", "forward", ("matched_paths", "thresholds", "spurious_switches")
        )
    if spec.kind in ("couple", "amplify", "inhibit"):
        return Requirements(
            "sampled writer", "forward", ("causal_sweep", "gain", "sham_sweep", "reverse_sweep")
        )
    raise ValueError("unknown primitive")


@dataclass(frozen=True)
class Candidate:
    """A compiled artifact. Verification is explicit and bound to those exact bytes."""

    specs: tuple[Primitive, ...]
    gguf: bytes

    @property
    def identity(self):
        import hashlib

        return hashlib.sha256(self.gguf).hexdigest()

    def evaluate(self, observations, *, adapter, ensemble, controls):
        if self.identity != adapter or not ensemble or not self.specs or not controls:
            raise ValueError("need matching candidate, ensemble and control results")
        checks = [verify(s, m) for s, m in zip(self.specs, observations, strict=True)]
        ok = all(c["status"] == "verified" for c in checks) and all(x is True for x in controls.values())
        return dict(
            adapter=adapter,
            ensemble=ensemble,
            primitives=checks,
            controls=controls,
            status="verified" if ok else "failed",
        )

    def export(self, path, **evidence):
        report = self.evaluate(**evidence)
        if report["status"] != "verified":
            raise ValueError("failed candidate, inspect evaluate()")
        with open(path, "xb") as f:
            f.write(self.gguf)
        return report


def characterize_decay(spec, tails):
    """One endpoint estimate per uninterrupted idle interval, including invalid tails."""
    if spec.kind != "decay":
        raise ValueError("decay specification required")
    target = spec.parameters["half_life_tokens"]
    observed = []
    for values in tails:
        x = np.asarray(values, float) - spec.parameters["equilibrium"]
        if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
            raise ValueError("need finite initial and final samples")
        ratio = x[-1] / x[0] if x[0] else -1
        observed.append(float((len(x) - 1) * np.log(0.5) / np.log(ratio)) if 0 < ratio < 1 else None)
    if not observed:
        raise ValueError("missing idle intervals")
    median = float(np.median([np.inf if h is None else h for h in observed]))
    return verify(
        spec,
        dict(
            half_lives=observed,
            median_half=median if np.isfinite(median) else None,
            relative_error=abs(median / target - 1) if np.isfinite(median) else None,
        ),
    )


def characterize_hysteresis(spec, signals, states, comparison, *, boundary):
    """Paired trajectories shaped (histories, 2, samples), starting outside and ending inside.

    Compare the same in-band fluctuations to a single-threshold control. The first
    sample establishes the path. Require an identical final source on both branches.
    """
    if spec.kind != "hysteresis" or not np.isfinite(boundary):
        raise ValueError("need switching thresholds and a state boundary")
    x, y, c = (np.asarray(a, float) for a in (signals, states, comparison))
    if (
        x.ndim != 3
        or x.shape[1] != 2
        or not len(x)
        or x.shape[2] < 2
        or x.shape != y.shape
        or x.shape != c.shape
        or not all(np.isfinite(a).all() for a in (x, y, c))
    ):
        raise ValueError("expected finite matched paths")
    lo, hi = spec.parameters["deactivate_at"], spec.parameters["activate_at"]
    if not (
        np.all(x[:, 0, 0] > hi)
        and np.all(x[:, 1, 0] < lo)
        and np.all(x[:, 0, -1] == x[:, 1, -1])
        and np.all((x[:, :, 1:] >= lo) & (x[:, :, 1:] <= hi))
    ):
        raise ValueError("need descending and ascending paths to a common in-band input")
    expected = np.array([True, False])[None, :, None]
    bits = y >= boundary
    reliable = np.all(bits == expected, axis=(1, 2))
    flips = int(np.count_nonzero(np.diff(bits, axis=2)))
    other = int(np.count_nonzero(np.diff(c >= boundary, axis=2)))
    return verify(
        spec,
        dict(
            histories=len(x),
            path=float(reliable.mean()),
            flips=flips,
            comparison_flips=other,
            improved=int(flips < other),
        ),
    )
