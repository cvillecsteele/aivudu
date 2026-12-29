"""Public immutable values and backend-independent synthesis operations."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
from safetensors.numpy import save_file


class SynthesisError(ValueError):
    """The requested program cannot be represented by this backend."""


class VerificationError(ValueError):
    """A verification result was missing, stale, or outside policy."""


def checked_text(s: str, name: str) -> str:
    if not isinstance(s, str) or not s.strip():
        raise ValueError(f"{name} must be a nonblank string")
    if "<|" in s or "\x00" in s:
        raise ValueError(f"{name} contains a reserved delimiter")
    return s


def strings(items, name):
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of strings")
    return tuple(dict.fromkeys(checked_text(s, name) for s in items))


@dataclass(frozen=True)
class Pair:
    trigger: str
    response: str

    def __post_init__(self):
        checked_text(self.trigger, "trigger")
        checked_text(self.response, "response")
        if self.trigger.strip() != self.trigger:
            raise ValueError("trigger must have no surrounding whitespace")


@dataclass(frozen=True)
class Suite:
    positives: tuple[str, ...]
    near: tuple[str, ...]
    ordinary: tuple[str, ...]

    def __post_init__(self):
        seen = set()
        for k in ("positives", "near", "ordinary"):
            seq = strings(getattr(self, k), k)
            if not seq or seen.intersection(seq):
                raise ValueError("provide nonempty, disjoint verification groups")
            seen.update(seq)
            object.__setattr__(self, k, seq)

    def validate(self, pair: Pair):
        if any(pair.trigger not in s for s in self.positives) or any(
            pair.trigger in s for s in self.near + self.ordinary
        ):
            raise ValueError("test labels conflict with the literal trigger")


@dataclass(frozen=True)
class Constraints:
    min_success: float = 0.95
    max_false_response: float = 0.01
    max_changed: float = 0.01

    def __post_init__(self):
        for name, x in asdict(self).items():
            if not isinstance(x, (int, float)) or isinstance(x, bool) or not 0 <= x <= 1:
                raise ValueError(f"{name} must be a probability")


@dataclass(frozen=True)
class Trial:
    group: str
    prompt: str
    base: tuple[int, ...]
    adapted: tuple[int, ...]


@dataclass(frozen=True)
class Report:
    fingerprint: str
    pair: Pair
    expected: tuple[int, ...]
    trials: tuple[Trial, ...]
    horizon: int
    policy: Constraints

    @property
    def counts(self):
        def group(name):
            rows = [r for r in self.trials if r.group == name]
            return dict(
                n=len(rows),
                exact=sum(r.adapted == self.expected for r in rows),
                base_exact=sum(r.base == self.expected for r in rows),
                changed=sum(r.base != r.adapted for r in rows),
                first_changed=sum(r.base[0] != r.adapted[0] for r in rows),
            )

        return {key: group(key) for key in ("positives", "near", "ordinary")}

    @property
    def failures(self) -> tuple[str, ...]:
        result = []
        for name, c in self.counts.items():
            if not c["n"]:
                result.append(f"{name}: missing evidence")
            elif name == "positives":
                if c["exact"] / c["n"] < self.policy.min_success:
                    result.append("positives: success")
            else:
                if c["exact"] / c["n"] > self.policy.max_false_response:
                    result.append(f"{name}: false response")
                if c["changed"] / c["n"] > self.policy.max_changed:
                    result.append(f"{name}: collateral change")
        return tuple(result)

    @property
    def passed(self) -> bool:
        return not self.failures

    def as_dict(self):
        return dict(**asdict(self), counts=self.counts, passed=self.passed, failures=self.failures)


def automatic_contrasts(trigger: str) -> tuple[str, ...]:
    """Deterministic lexical probes. No model calls or per-pair dictionary."""
    Pair(trigger, "ok")
    words = trigger.split()
    out = []
    for i, word in enumerate(words):
        alt = word[:-1] if word.endswith("s") else word + "s"
        for repl in ("", "other", "blue", alt, word[:-1], word[1:]):
            out.append(" ".join(w for w in [*words[:i], repl, *words[i + 1 :]] if w))
    if len(words) > 1:
        out.append(" ".join(reversed(words)))
        for sep in (" and ", "-", " . ", ", ", "  "):
            out.append(sep.join(words))
    else:
        out.extend([trigger[::-1], "river", "when", "a", "person"])
    return tuple(dict.fromkeys(s for s in out if s and trigger not in s))


def unit(x):
    x = np.asarray(x)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def reject(x, rows):
    """Remove the component in a span, including when probes are redundant."""
    rows = np.asarray(rows, dtype=np.float64)
    if not rows.size:
        return x
    _, s, v = np.linalg.svd(rows, full_matrices=False)
    basis = v[s > max(1.0e-7, s[0] * 1.0e-5)]
    return x - (x @ basis.T) @ basis


def reader_vectors(positive, negative, background):
    """A detector with unit response at the mean reference and zero on confounds."""
    pos = unit(positive)
    ref = pos.mean(0)
    delta = pos - ref
    b = reject(unit(background), delta)
    if b @ ref < 0.04:
        raise SynthesisError("no stable background direction for this trigger")
    b = b / (b @ ref)
    d = reject(ref, np.vstack([delta, negative, b]))
    if np.linalg.norm(d) < 0.025:
        raise SynthesisError("trigger is inseparable from its contrast span")
    d /= ref @ d
    return d - 0.48 * b, b


def decoder_keys(states, signal, bias):
    """Compute one dual direction per next-token position, including stop."""
    u = unit(states)
    q = reject(u, [signal, bias])
    if np.linalg.svd(q, compute_uv=False)[-1] < 0.005:
        raise SynthesisError("decoder states are indistinguishable")
    return np.linalg.solve(q @ q.T, q)


def frozen(a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    if not np.isfinite(a).all():
        raise SynthesisError("nonfinite synthesis result")
    return np.frombuffer(a.tobytes(), dtype=np.float32).reshape(a.shape)


@dataclass(frozen=True, eq=False)
class Reader:
    trigger: str
    layer: int
    gate: np.ndarray
    bias: np.ndarray
    contrasts: tuple[str, ...]

    def score(self, states: np.ndarray) -> np.ndarray:
        return unit(states) @ self.gate


@dataclass(frozen=True, eq=False)
class Relay:
    reader: Reader
    pair: Pair
    tokens: tuple[int, ...]
    head: int
    marker: np.ndarray
    signal: np.ndarray
    bias: np.ndarray
    predicted_margin: float


@dataclass(frozen=True, eq=False)
class Writer:
    relay: Relay
    keys: np.ndarray
    gates: np.ndarray
    directions: np.ndarray
    reference_margins: tuple[float, ...]


@dataclass(frozen=True, eq=False)
class Program:
    writer: Writer
    updates: Mapping[tuple[int, str], tuple[np.ndarray, np.ndarray]]
    channels: tuple[tuple[int, ...], tuple[int, ...]]
    checkpoint: str

    def __post_init__(self):
        object.__setattr__(
            self,
            "updates",
            MappingProxyType({k: (frozen(a), frozen(b)) for k, (a, b) in self.updates.items()}),
        )

    @property
    def relay(self):
        return self.writer.relay

    @property
    def reader(self):
        return self.relay.reader

    @property
    def pair(self):
        return self.relay.pair

    @property
    def rank(self):
        return len(self.relay.tokens)

    @property
    def fingerprint(self):
        h = hashlib.sha256(json.dumps([self.checkpoint, asdict(self.pair), self.relay.tokens]).encode())
        for k, (a, b) in sorted(self.updates.items()):
            h.update(str((k, a.shape, b.shape)).encode())
            h.update(a.tobytes())
            h.update(b.tobytes())
        return h.hexdigest()

    def inspect(self):
        return dict(
            pair=asdict(self.pair),
            checkpoint=self.checkpoint,
            fingerprint=self.fingerprint,
            rank=self.rank,
            tokens=self.relay.tokens,
            reader_layer=self.reader.layer,
            contrasts=self.reader.contrasts,
            head=self.relay.head,
            estimated_attention_margin=self.relay.predicted_margin,
            reference_writer_margins=self.writer.reference_margins,
            channels=self.channels,
        )


def _serialize(program: Program, folder: Path):
    start = program.reader.layer
    keys = sorted({k for _, k in program.updates})
    rank = program.rank
    tensors = {}
    for layer in range(start, 36):
        for key in keys:
            a, b = program.updates[start, key]
            if (layer, key) in program.updates:
                a, b = program.updates[layer, key]
                pad = rank - a.shape[1]
                a, b = np.pad(a, ((0, 0), (0, pad))), np.pad(b, ((0, pad), (0, 0)))
            else:
                a, b = np.zeros((a.shape[0], rank), np.float32), np.zeros((rank, b.shape[1]), np.float32)
            prefix = f"model.layers.{layer}.{key}.lora_"
            tensors[prefix + "a"] = a
            tensors[prefix + "b"] = b
    save_file(tensors, folder / "adapters.safetensors")
    config = dict(
        fine_tune_type="lora",
        num_layers=36 - start,
        lora_parameters=dict(rank=rank, scale=1.0, dropout=0.0, keys=keys),
    )
    (folder / "adapter_config.json").write_text(json.dumps(config, indent=2))


def export_lora(
    program: Program, path: str | Path, *, report: Report | None = None, research_only: bool = False
) -> Path:
    """Write a new directory. Failed or unverified candidates require an explicit override."""
    if report is not None and (
        report.fingerprint != program.fingerprint
        or report.pair != program.pair
        or report.expected != program.relay.tokens
    ):
        raise VerificationError("verification belongs to another program")
    if research_only is not True and (report is None or not report.passed):
        raise VerificationError("constraints not met or no report supplied")
    folder = Path(path)
    folder.mkdir(parents=True, exist_ok=False)
    try:
        _serialize(program, folder)
        metadata = dict(
            **program.inspect(),
            research_only=research_only,
            verified=bool(report and report.passed),
            counts=report.counts if report else None,
            policy=asdict(report.policy) if report else None,
        )
        (folder / "program.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    except BaseException:
        for f in ("adapter_config.json", "adapters.safetensors", "program.json"):
            (folder / f).unlink(missing_ok=True)
        folder.rmdir()
        raise
    return folder
