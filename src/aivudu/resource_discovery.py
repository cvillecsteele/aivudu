"""Qwen4 construction-time observations and reduced register dynamics."""

from dataclasses import asdict

import numpy as np

from .latch import Candidate, Register, discover_registers


def observe_registers(probe, layer, prompts):
    """Observe fresh native sequences. Each prompt is a sequence of ordinary model token IDs."""
    keys = (
        "gate",
        "kernel",
        "conv_output_silu",
        "final_output",
        "k_conv_predelta",
        "q_conv_predelta",
        "beta_sigmoid",
        "state_predelta",
        "new_state",
    )
    probe.context("observe")
    probe.layer(layer)
    records = []
    for ids in prompts:
        probe.step(ids, start=True)
        dump = probe.dump()
        records.append({key: dump[key] for key in keys})
    return records


def distribution(values):
    x = np.asarray(values, dtype=float)
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError("finite observations required")
    return dict(
        n=x.size,
        mean=float(x.mean()),
        rms=float(np.sqrt(np.mean(x * x))),
        min=float(x.min()),
        max=float(x.max()),
        p95_abs=float(np.quantile(abs(x), 0.95)),
    )


def impulse_response(register: Register, rows, *, overwrite=None):
    """Propagate a unit change along observed keys. Optionally replace a key at (step, address)."""
    keys = rows["k_conv_predelta"].reshape(-1, 16, 128)[:, register.head % 16]
    alphas = np.exp(rows["gate"].reshape(-1, 32)[:, register.head].astype(float))
    betas = rows["beta_sigmoid"].reshape(-1, 32)[:, register.head]
    impulse = np.eye(128)[register.key]
    out = []
    if overwrite is not None and not (0 <= overwrite[0] < len(keys) and 0 <= overwrite[1] < 128):
        raise ValueError("invalid directed overwrite")
    for i, (key, alpha, beta) in enumerate(zip(keys, alphas, betas, strict=True)):
        if overwrite is not None and i == overwrite[0]:
            key, beta = np.eye(128)[overwrite[1]], 1.0
        impulse = alpha * (impulse - beta * key * (key @ impulse))
        out.append(impulse[register.key])
    return np.asarray(out)


def characterize(candidate: Candidate, observations, horizons=(16, 64, 256)):
    """Summaries and numerical traces. No state patches, no adapter, no hidden-state predictions."""
    reg = candidate.register
    pieces = []
    ends = []
    offsets = [0]
    errors = []
    for rows in observations:
        t = reg.trajectory(rows)
        end = reg.read(rows["new_state"])
        error = abs(end - t["state"][-1])
        if not np.isfinite(error) or error > 1e-3:
            raise ValueError("native endpoint disagrees with full-row replay")
        errors.append(error)
        initial = reg.read(rows["state_predelta"])
        t["step"] = np.diff(t["state"], prepend=initial)
        t["impulse"] = impulse_response(reg, rows)
        t["query"] = rows["q_conv_predelta"].reshape(-1, 16, 128)[:, reg.head % 16, reg.key]
        pieces.append(t)
        ends.append(
            dict(
                tokens=len(t["state"]),
                start=initial,
                observed=end,
                replay=float(t["state"][-1]),
                impulse=float(t["impulse"][-1]),
            )
        )
        offsets.append(offsets[-1] + len(t["state"]))
    if not pieces:
        raise ValueError("empty observations")
    arrays = {k: np.concatenate([t[k] for t in pieces]) for k in pieces[0]}
    arrays["offsets"] = np.array(offsets)
    curves = {}
    for n in horizons:
        if not isinstance(n, int) or n < 1:
            raise ValueError("positive token horizons required")
        sampled = [t["impulse"][n - 1] for t in pieces if len(t["impulse"]) >= n]
        curves[str(n)] = dict(
            decay_only=float(np.exp(n * candidate.mean_log_decay)),
            replay=distribution(sampled) if sampled else None,
        )
    stats = dict(
        screen=asdict(candidate),
        tokens=offsets[-1],
        sequences=len(ends),
        native_endpoints=ends,
        max_replay_error=max(errors),
        predicted_retention=curves,
        native_occupancy=distribution(arrays["state"]),
        native_step=distribution(arrays["step"]),
        incidental_write=distribution(arrays["write"]),
        residual=distribution(arrays["residual"]),
        retrieval=distribution(arrays["read"]),
        query=distribution(arrays["query"]),
        installed_retention=None,
        behavioral_interference=None,
    )
    return stats, arrays


def screen_layer(layer, observations, **limits):
    """Reuse the latch screen, then characterize every surviving head on those same observations."""
    rows = list(observations)
    ranked = discover_registers(layer, rows, **limits)
    for rank, candidate in enumerate(ranked, 1):
        stats, arrays = characterize(candidate, rows)
        stats["screen_rank"] = rank
        yield candidate.register, stats, arrays
