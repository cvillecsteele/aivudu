"""Training-free late decision operators. Returned effects are plans, never runtime hooks."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from .compiler import CHECKPOINT, Compiler, D, T, _np
from .core import SynthesisError, _serialize, checked_text, frozen, unit
from .selection import Decision, DecisionReader, Selector


def decision(c: Compiler, prompt: str, after: str = "", *, follow: str = "") -> Decision:
    """Capture a single-turn chat choice. Use Decision.at for custom chat templates."""
    return Decision.at(c, c._chat(checked_text(prompt, "prompt")), after, continuation=follow)


def from_selector(c: Compiler, selector: Selector) -> Effect:
    """Recover the channel plan for the existing single-token selector."""
    if _label(c, selector.target) != selector.token:
        raise SynthesisError("selector token does not match the model")
    direction = unit(_np(c.model.model.embed_tokens(c.mx.array([selector.token])))[0])
    return Effect("selector", (Channel(selector.reader, direction, 110.0),))


@dataclass(frozen=True, eq=False)
class Channel:
    reader: DecisionReader
    direction: np.ndarray
    gain: float

    def __post_init__(self):
        if self.reader.layer != T or not np.isfinite(self.gain):
            raise ValueError("expected a final-layer reader and finite gain")
        for x in (self.reader.gate, self.reader.bias, self.direction):
            if np.shape(x) != (D,) or not np.isfinite(x).all():
                raise ValueError("invalid channel vector")
        object.__setattr__(self, "direction", frozen(self.direction))


@dataclass(frozen=True, eq=False)
class Effect:
    kind: str
    channels: tuple[Channel, ...]

    def __post_init__(self):
        object.__setattr__(self, "channels", tuple(self.channels))
        if not 1 <= len(self.channels) <= 13:
            raise SynthesisError("need 1–13 channels")
        if not all(isinstance(ch, Channel) for ch in self.channels):
            raise TypeError("expected Channel objects")

    @property
    def rank(self):
        return len(self.channels)

    def export_candidate(self, c: Compiler, path: str | Path) -> Path:
        """Assign unique MLP channels and serialize ordinary, research-only MLX-LM LoRA factors."""
        folder = Path(path)
        folder.parent.mkdir(parents=True, exist_ok=True)
        if folder.exists():
            raise FileExistsError(folder)
        changes = c._edits(
            T,
            [160 * ch.reader.gate for ch in self.channels],
            [ch.reader.bias for ch in self.channels],
            [ch.direction * ch.gain for ch in self.channels],
        )
        factors = {k: (frozen(a), frozen(b)) for k, (a, b) in changes.items()}
        with TemporaryDirectory(dir=folder.parent) as d:
            tmp = Path(d) / "adapter"
            tmp.mkdir()
            _serialize(SimpleNamespace(reader=self.channels[0].reader, rank=self.rank, updates=factors), tmp)
            manifest = dict(
                kind=self.kind,
                rank=self.rank,
                checkpoint=CHECKPOINT,
                layer=T,
                research_only=True,
                channels=c._channels[T][0][: self.rank].tolist(),
            )
            (tmp / "program.json").write_text(json.dumps(manifest, indent=2))
            tmp.rename(folder)
        return folder


def _label(c, label):
    if not isinstance(label, str) or not label:
        raise ValueError("expected nonempty label")
    ids = c._ids(label)
    if len(ids) != 1 or ids[0] >= 151643 or c.tok.decode(ids) != label:
        raise SynthesisError("expected one ordinary token")
    return ids[0]


def _reference(c, reader, at):
    h = c._state(T, list(at.tokens))[1][-1]
    layer = c.layers[T]
    x = c.mx.array(h)[None, None, :]
    residual = x + layer.mlp(layer.post_attention_layernorm(x))
    score = float(reader.score(h)) * 160
    activation = score / (1 + np.exp(-np.clip(score, -80, 80))) * float(unit(h) @ reader.bias)
    if activation < 1:
        raise SynthesisError("reference decision must activate the reader")
    return residual, np.linalg.norm(_np(residual)) / activation


def _projection(c, ids):
    model = c.model.model
    return _np(model.embed_tokens(c.mx.array(list(map(int, ids))))) * _np(model.norm.weight) * np.sqrt(D)


def _suppression(scores, banned, margin):
    # Hold the strongest competing logits fixed to avoid inventing a replacement.
    other = scores.copy()
    other[banned] = -np.inf
    ceiling = other.max() - margin
    preserved = np.argpartition(other, -16)[-16:]
    shifts = np.minimum(0, ceiling - scores[banned])
    if not shifts.any():
        raise SynthesisError("unwanted token is already below the requested margin")
    return np.r_[banned, preserved], np.r_[shifts, np.zeros(len(preserved))]


def inhibit(
    c: Compiler,
    reader: DecisionReader,
    at: Decision,
    unwanted: str,
    *,
    margin: float = 4.0,
    include_prefixes: bool = True,
) -> Effect:
    """Demote the label at this decision, including alternative token starts by default."""
    if not np.isfinite(margin) or margin <= 0:
        raise ValueError("expected a positive finite margin")
    banned = {_label(c, unwanted)}
    if include_prefixes:
        for label in (unwanted, unwanted.capitalize(), unwanted.upper()):
            for i in range(1, len(label) + 1):
                for start in (label[:i], " " + label[:i]):
                    tokens = c._ids(start)
                    if len(tokens) == 1:
                        banned.add(tokens[0])
    residual, scale = _reference(c, reader, at)
    model = c.model.model
    logits = _np(model.embed_tokens.as_linear(model.norm(residual)))[0, 0]
    ids, shifts = _suppression(logits, sorted(banned), margin)
    rows = _projection(c, ids)
    try:
        move = rows.T @ np.linalg.solve(rows @ rows.T, shifts)
    except np.linalg.LinAlgError as exc:
        raise SynthesisError("dependent token directions") from exc
    return Effect("inhibitor", (Channel(reader, move, float(scale)),))


def modulate(
    c: Compiler, reader: DecisionReader, at: Decision, *, shift: float, token: str | None = None
) -> Effect:
    """Apply a signed nominal logit shift at a decision. None targets chat stop."""
    if not np.isfinite(shift) or not shift:
        raise ValueError("expected a nonzero finite shift")
    target = 151645 if token is None else _label(c, token)
    _, scale = _reference(c, reader, at)
    row = _projection(c, [target])[0]
    return Effect("modulator", (Channel(reader, unit(row), float(shift * scale / np.linalg.norm(row))),))


def _scaffold(c, examples, *, prefix, suffix, stop):
    from .core import reader_vectors

    front, back = c._ids(prefix), c._ids(suffix)
    targets = front + back + ([151645] if stop else [])
    if not 1 <= len(targets) <= 13:
        raise SynthesisError("scaffold needs 1–13 writes")
    banks = [[] for _ in targets]
    protected = []
    for decision, value in examples:
        variable = c._ids(value)
        full = front + variable + back
        if c._ids(prefix + value + suffix) != full:
            raise SynthesisError("slot boundaries must be token aligned")
        h = c._state(T, list(decision.tokens) + full)[1][len(decision.tokens) - 1 :]
        start = len(front)
        protected.extend(h[start : start + len(variable)])
        if not stop:
            protected.append(h[-1])
        for i, bank in enumerate(banks):
            bank.append(h[i + (len(variable) if i >= start else 0)])
    directions = unit(_np(c.model.model.embed_tokens(c.mx.array(targets))))
    channels = []
    for i, bank in enumerate(banks):
        others = [x for j, rows in enumerate(banks) if j != i for x in rows]
        negatives = np.vstack([c._background[T], *protected, *others])
        gate, bias = reader_vectors(np.stack(bank), unit(negatives), c._background[T])
        channels.append(Channel(DecisionReader(frozen(gate), frozen(bias)), directions[i], 110.0))
    return tuple(channels)


def bind(
    c: Compiler, examples: Sequence[tuple[Decision, str]], *, prefix: str, suffix: str, stop: bool = True
) -> Effect:
    """Write framing around a native variable-length copy. Supply (Decision, sample value) pairs."""
    examples = tuple(examples)
    if len({d.tokens for d, _ in examples}) != len(examples):
        raise ValueError("each binding example requires a distinct prompt")
    if len({v for _, v in examples}) < 2 or any(not v or d.continuation for d, v in examples):
        raise ValueError("supply distinct nonempty values with uncontinued decisions")
    if not prefix or not suffix:
        raise ValueError("provide both slot boundaries")
    return Effect("binder", _scaffold(c, examples, prefix=prefix, suffix=suffix, stop=stop))


def _veto(gate, keep, exceptions):
    """Project the correction off the span of states that must retain their original score."""
    from .core import reject

    free = reject(exceptions, keep)
    delta = np.minimum(0.0, -0.25 - exceptions @ gate)
    change = np.linalg.lstsq(free, delta, rcond=1.0e-5)[0]
    adjusted = gate + change
    if np.max(exceptions @ adjusted) > -0.2 or not np.allclose(keep @ adjusted, keep @ gate, atol=1e-4):
        raise SynthesisError("incompatible guard references")
    return frozen(adjusted)


def guard(c: Compiler, effect: Effect, *, keep: Sequence[Decision], exceptions: Sequence[Decision]) -> Effect:
    """Veto every channel on supplied exception decisions and preserve named anchors."""
    keep, exceptions = tuple(keep), tuple(exceptions)
    if not keep or not exceptions or {d.tokens for d in keep}.intersection(d.tokens for d in exceptions):
        raise ValueError("supply disjoint, nonempty keep and exception decisions")

    def capture(items):
        return unit(np.stack([c._state(T, list(d.tokens))[1][-1] for d in items])).astype(float)

    stay, block = capture(keep), capture(exceptions)
    result = []
    for ch in effect.channels:
        gate = _veto(ch.reader.gate, stay, block)
        result.append(Channel(DecisionReader(gate, ch.reader.bias), ch.direction, ch.gain))
    return Effect("guard", tuple(result))


@dataclass(frozen=True)
class Step:
    """A single-token choice after a representative generated prefix."""

    before: str
    token: str


def sequence(c: Compiler, start: Decision, steps: Sequence[Step]) -> Effect:
    """Coordinate ordered writes along a reference trajectory. Gaps remain native."""
    from .core import reader_vectors

    steps = tuple(steps)
    if start.continuation or not 2 <= len(steps) <= 13:
        raise ValueError("provide a fresh decision and 2–13 steps")
    trajectory = []
    indices = []
    for step in steps:
        prefix = c._ids(step.before)
        token = _label(c, step.token)
        if prefix[: len(trajectory)] != trajectory or c._ids(step.before + step.token) != prefix + [token]:
            raise ValueError("step must follow prior choices at a token boundary")
        indices.append(len(prefix))
        trajectory = prefix + [token]
    h = c._state(T, list(start.tokens) + trajectory)[1][len(start.tokens) - 1 :]
    channels = []
    for i in indices:
        neighbors = np.vstack([c._background[T], h[:i], h[i + 1 :]])
        gate, bias = reader_vectors(h[i : i + 1], unit(neighbors), c._background[T])
        direction = unit(_np(c.model.model.embed_tokens(c.mx.array([trajectory[i]])))[0])
        channels.append(Channel(DecisionReader(frozen(gate), frozen(bias)), direction, 110.0))
    return Effect("sequencer", tuple(channels))


def compose(c: Compiler, *parts: tuple[Effect, tuple[Decision, ...]]) -> Effect:
    """Allocate separate channels and guard each component against the others' anchor states."""
    if len(parts) < 2:
        raise ValueError("provide two or more effects with their anchor decisions")
    if sum(op.rank for op, _ in parts) > 13:
        raise SynthesisError("combined channel budget exceeded")
    anchors = [tuple(decisions) for _, decisions in parts]
    seen = set()
    for group in anchors:
        keys = {a.tokens for a in group}
        if not keys or seen.intersection(keys):
            raise ValueError("components need disjoint nonempty anchors")
        seen.update(keys)
    channels = []
    for i, (effect, _) in enumerate(parts):
        others = [a for j, group in enumerate(anchors) if i != j for a in group]
        channels.extend(guard(c, effect, keep=anchors[i], exceptions=others).channels)
    return Effect("composer", tuple(channels))
