"""Training-free, ordered, once-per-response writes on the pinned Qwen backend."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType, SimpleNamespace

import numpy as np

from .compiler import CHECKPOINT, Compiler, D, T, _np, _weight
from .core import SynthesisError, _serialize, frozen, reader_vectors, reject, unit
from .selection import Decision

STOP = 151645


@dataclass(frozen=True)
class Trace:
    """One native body per marker, including any separator before the next write."""

    start: Decision
    bodies: tuple[str, ...]

    def __post_init__(self):
        _start(self.start)
        if isinstance(self.bodies, str):
            raise TypeError("supply a sequence of bodies")
        object.__setattr__(self, "bodies", tuple(self.bodies))
        for body in self.bodies:
            if not isinstance(body, str) or not body.strip() or "<|" in body:
                raise ValueError("expected nonblank native bodies without control tokens")


def _start(d):
    if not isinstance(d, Decision) or d.continuation:
        raise ValueError("expected a Decision with no continuation")


@dataclass(frozen=True)
class _Path:
    ids: tuple[int, ...]
    start: int
    events: tuple[int, ...]
    writes: tuple[tuple[int, int], ...]  # (residual position, writer index)


def _paths(c, markers, traces, protect, stop):
    if isinstance(markers, str) or not 2 <= len(markers) <= 3:
        raise ValueError("provide two or three ordered markers")
    if type(stop) is not bool:
        raise TypeError("stop must be boolean")
    if not traces:
        raise ValueError("provide construction traces")

    def encode(text):
        ids = c._ids(text)
        if not ids or max(ids) >= 151643 or c.tok.decode(ids) != text:
            raise SynthesisError("need ordinary round-tripping text")
        return ids

    if any(not isinstance(s, str) or not s.strip() or "<|" in s for s in markers):
        raise ValueError("invalid marker")
    groups = [encode(s) for s in markers]
    if len({g[0] for g in groups}) != len(groups):
        raise SynthesisError("marker starts must be distinct tokens")
    labels = [(t, i + int(j > 0)) for i, g in enumerate(groups) for j, t in enumerate(g)]
    if stop:
        labels.append((STOP, len(groups)))
    if len(labels) > 13:
        raise SynthesisError("exceeds 13 writer channels")
    paths = []
    seen = set()
    for ex in traces:
        if not isinstance(ex, Trace) or len(ex.bodies) != len(groups):
            raise ValueError("one native body per marker required")
        if ex.start.tokens in seen:
            raise ValueError("duplicate trace start")
        seen.add(ex.start.tokens)
        prompt = ex.start.tokens
        stream = []
        events = []
        writes = []
        parts = []
        for literal, group, body in zip(markers, groups, ex.bodies, strict=True):
            events.append(len(prompt) + len(stream))
            for token in group:
                writes.append((len(prompt) + len(stream) - 1, len(writes)))
                stream.append(token)
            stream.extend(encode(body))
            parts.extend((literal, body))
        if stream != encode("".join(parts)):
            raise SynthesisError("marker and body boundaries must align with tokens")
        if stop:
            writes.append((len(prompt) + len(stream) - 1, len(writes)))
        paths.append(_Path(prompt + tuple(stream), len(prompt) - 1, tuple(events), tuple(writes)))
    for d in protect:
        if not isinstance(d, Decision):
            raise TypeError("controls must be Decision objects")
        if d.tokens in seen:
            raise ValueError("trace and control starts must be disjoint")
        seen.add(d.tokens)
        paths.append(_Path(d.tokens + d.continuation, len(d.tokens) - 1, (), ()))
    return paths, labels


def _line_paths(c, markers, traces, stop):
    """Augment construction evidence for soft and blank line breaks.
    Never transform or intervene on the user's text at decode time.
    """
    for i, ex in enumerate(traces):
        if any(not b.endswith("\n") for b in ex.bodies):
            raise ValueError("line variants require newline-terminated bodies")
        # Vary the forms across positions, keeping the contents fixed.
        forms = ("  \n", "\n\n", "  \n\n")
        rotated = tuple(b.rstrip(" \n") + forms[(i + j) % 3] for j, b in enumerate(ex.bodies))
        yield _paths(c, markers, [Trace(ex.start, rotated)], (), stop)[0][0]


def _dual(inputs, targets):
    """Minimum-norm projections with a small diagonal floor for redundant positions."""
    x = unit(inputs).astype(float)
    return np.linalg.solve(x @ x.T + 0.002 * np.eye(len(x)), targets).T @ x


def _memory(c, paths, xs, hs, n, *, quiet_basis):
    """One GQA group. An event head prefers its marker over a common fallback.
    A reference head reads only the fallback. Their difference carries each bit.
    """
    layer = c.layers[T]
    attn = layer.self_attn
    norm = _np(layer.input_layernorm.weight) * np.sqrt(D)
    if np.min(np.abs(norm)) == 0:
        raise SynthesisError("zero attention normalization weight")
    out = _weight(attn.o_proj)
    group = int(np.argmin(np.sum(out.reshape(D, 8, 512) ** 2, axis=(0, 2))))
    offset = group * 512
    # Select independent slow rotary axes with strong q/k gains.
    gain = _np(attn.q_norm.weight) * _np(attn.k_norm.weight)
    axes = np.arange(44, 64)
    axes = axes[np.argsort(-abs(gain[axes]))[: n + 2]]
    x = np.vstack(xs)
    targets = np.zeros((len(x), n + 2))
    targets[:, -1] = 1  # null key and query bias
    off = 0
    for p in paths:
        targets[off + p.start, n] = 1
        for i, pos in enumerate(p.events):
            targets[off + pos, i] = 1
        off += len(p.ids)
    probes = _dual(x, targets)
    # Relative target dot products before normalization are 1 for the
    # matching marker, 0.55 for the assistant start, and 0 otherwise.
    k = np.zeros((n + 2, 1024))
    k[np.arange(n + 2), 128 * group + axes] = 1
    q = np.zeros(4096)
    for i in range(n + 1):
        idx = offset + 128 * i
        q[idx + axes[i]] = 1 / gain[axes[i]]
        if i != n:
            q[idx + axes[n]] = 0.55 / gain[axes[n]]
        q[idx : idx + 128] = unit(q[idx : idx + 128])
    # One shared value coordinate measures attendance to the fallback.
    v = _weight(attn.v_proj)
    coord = 128 * group + int(np.argmin(np.linalg.norm(v[128 * group : 128 * (group + 1)], axis=1)))
    sel = np.eye(1, 1024, coord, dtype=float)
    values = probes[n] / norm - v[coord]
    # Use residual directions orthogonal to reference states. Subtract the
    # event heads from the fallback head, so unused bits add nearly zero.
    h = np.vstack(hs)
    if quiet_basis:
        # Favor quiet coordinates so unrelated native content contributes less
        # noise to the bit estimates. Keep enough coordinates for a null space.
        rms = np.linalg.norm(h, axis=0)
        quiet = np.argsort(rms)[: max(len(h) + n + 1, D // 4)]
        basis = np.zeros((n + 1, D))
        basis[:, quiet] = reject(np.random.default_rng(0).normal(size=(n + 1, len(quiet))), h[:, quiet])
    else:
        basis = reject(np.random.default_rng(0).normal(size=(n + 1, D)), h)
    codes = np.linalg.qr(basis.T, mode="reduced")[0].T
    amp = float(np.median(np.linalg.norm(h, axis=1))) * 0.10
    idx = offset + 128 * np.arange(n + 1) + coord % 128
    columns = np.zeros((4096, n + 1))
    columns[idx, np.arange(n + 1)] = 1
    writes = np.vstack([-codes[:n], codes.sum(0)]) * amp
    edits = {
        (T, "self_attn.q_proj"): ((probes[-1:] / norm).T, 400 * q[None, :]),
        (T, "self_attn.k_proj"): ((probes / norm).T, 400 * k),
        (T, "self_attn.v_proj"): (values[:, None], sel),
        (T, "self_attn.o_proj"): (columns, writes - out[:, idx].T),
    }
    return edits, codes, amp, group


def _pack(edits):
    return MappingProxyType({k: (frozen(a), frozen(b)) for k, (a, b) in edits.items()})


def _write(folder, updates, rank):
    _serialize(SimpleNamespace(reader=SimpleNamespace(layer=T), rank=rank, updates=updates), folder)


def _memory_model(c, updates):
    from mlx_lm import load

    with TemporaryDirectory() as d:
        _write(Path(d), updates, max(a.shape[1] for a, b in updates.values()))
        return load(str(c.path), adapter_path=d)[0]


def _expected(p, n):
    return (
        (np.arange(len(p.ids))[:, None] >= np.array(p.events)[None, :]).astype(float)
        if p.events
        else np.zeros((len(p.ids), n))
    )


def _phase_penalty(n, phase):
    # Hamming distance to [1]*phase + [0]*(n-phase), as an affine form.
    return np.where(np.arange(n) < phase, -1.0, 1.0), phase


@dataclass(frozen=True, eq=False)
class SequencePlan:
    markers: tuple[str, ...]
    labels: tuple[tuple[int, int], ...]
    group: int
    codes: np.ndarray
    amplitude: float
    gates: np.ndarray
    updates: MappingProxyType
    reference_error: float
    line_variants: bool

    @property
    def rank(self):
        return max(a.shape[1] for a, b in self.updates.values())

    def inspect(self):
        return dict(
            kind="state-aware sequence",
            checkpoint=CHECKPOINT,
            layer=T,
            research_only=True,
            markers=self.markers,
            writes=self.labels,
            rank=self.rank,
            kv_group=self.group,
            max_reference_bit_error=self.reference_error,
            line_variants=self.line_variants,
        )

    def export_candidate(self, path):
        folder = Path(path)
        if folder.exists():
            raise FileExistsError(folder)
        folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder.parent) as d:
            tmp = Path(d) / "adapter"
            tmp.mkdir()
            _write(tmp, self.updates, self.rank)
            (tmp / "program.json").write_text(json.dumps(self.inspect(), indent=2))
            tmp.rename(folder)
        return folder

    def trace(self, c, net, start: Decision, continuation: Sequence[int] = ()):
        """Inspect the residual after each supplied token. Use the reloaded candidate."""
        _start(start)
        ids = Decision(start.tokens + tuple(continuation)).tokens
        h = c._state(T, list(ids), net)[1][len(start.tokens) - 1 :]
        raw = h @ self.codes.T / self.amplitude
        return dict(bits=raw[:, :-1], reference=raw[:, -1], gates=unit(h) @ self.gates.T)

    def intervene(self, c, net, at: Decision):
        """Counterfactual next ids with the same residual and each legal phase.
        Diagnostic only. No state is patched in exported generation.
        """
        _start(at)
        h = c._state(T, list(at.tokens), net)[1][-1]
        states = np.array([np.arange(len(self.markers)) < p for p in range(len(self.markers) + 1)])
        codes = self.codes[:-1]
        residual = h - (h @ codes.T) @ codes
        rows = np.vstack([h, residual + states @ codes * (h @ self.codes[-1])])
        layer = net.model.layers[T]
        x = c.mx.array(rows.astype(np.float32))[:, None, :]
        x = x + layer.mlp(layer.post_attention_layernorm(x))
        logits = net.model.embed_tokens.as_linear(net.model.norm(x))
        ids = c.mx.argmax(logits[:, 0], axis=1).tolist()
        return dict(observed=ids[0], clamped=ids[1:])


def compile_sequence(
    c: Compiler,
    markers: Sequence[str],
    traces: Sequence[Trace],
    *,
    protect: Sequence[Decision] = (),
    stop=True,
    line_variants: bool = False,
) -> SequencePlan:
    """Build one native LoRA. A marker's first token commits its stage.
    Remaining marker tokens, the next stage and optional stop depend on that state.
    Use two or three distinct marker starts and one variable native span per
    marker. Include the separator in that span. Each protect decision and
    its optional continuation supply negative examples, never runtime masks.
    With line_variants=True include an additional trajectory per trace for
    Markdown breaks and use quiet residual coordinates for the state basis.
    All bodies must then end in a newline.
    """
    if not isinstance(markers, Sequence) or isinstance(markers, str):
        raise TypeError("supply a sequence of marker strings")
    markers = tuple(markers)
    traces = tuple(traces)
    paths, labels = _paths(c, markers, traces, protect, stop)
    if type(line_variants) is not bool:
        raise TypeError("line_variants must be boolean")
    if line_variants:
        paths.extend(_line_paths(c, markers, traces, stop))
    n = len(markers)
    if sum(len(p.ids) for p in paths) > D - 4:
        raise SynthesisError("too many reference positions for the residual basis")
    xs, hs = zip(*(c._state(T, list(p.ids)) for p in paths), strict=True)
    edits, codes, amp, group = _memory(c, paths, xs, hs, n, quiet_basis=line_variants)
    net = _memory_model(c, _pack(edits))
    h = []
    expected = []
    writes = []
    for p in paths:
        y = c._state(T, list(p.ids), net)[1][p.start :]
        h.append(y)
        expected.append(_expected(p, n)[p.start :])
        choices = dict(p.writes)
        writes.extend(choices.get(j, -1) for j in range(p.start, len(p.ids)))
    del net
    h = np.vstack(h)
    expected = np.vstack(expected)
    expected = np.column_stack([expected, np.ones(len(expected))])
    observed = h @ codes.T / amp
    error = float(np.abs(observed - expected).max())
    if not np.isfinite(error) or error > 0.35:
        raise SynthesisError(f"unreliable reference memory, worst bit error {error:.3f}")
    clean = h - (h @ codes.T) @ codes
    lengths = np.linalg.norm(clean, axis=1)
    background = c._background[T]
    background = unit(background - (background @ codes.T) @ codes)
    # Pool equivalent boundaries across stages. The attention bits, rather
    # than the surface form of the preceding line, select the actual writer.
    groups = {}
    starts = {j for j in range(len(labels)) if paths[0].writes[j][0] + 1 in paths[0].events}
    for j, (token, _phase) in enumerate(labels):
        if j == 0:
            key = "opening"
        elif token == STOP or j in starts:
            key = "boundary"
        else:
            key = ("inside", token)
        groups.setdefault(key, []).append(j)
    gates = [None] * len(labels)
    biases = [None] * len(labels)
    for members in groups.values():
        pos = np.isin(writes, members)
        neg = np.vstack([clean[~pos], background])
        local, bias = reader_vectors(clean[pos], unit(neg), background)
        for j in members:
            at = np.array(writes) == j
            slope, constant = _phase_penalty(n, labels[j][1])
            # Represent the affine constant with the reference head. Using
            # a residual bias here can mistake a norm shift for a transition.
            ratio = np.median(lengths[at]) / amp
            gates[j] = local - 0.90 * ratio * (np.r_[slope, constant] @ codes)
            biases[j] = bias
    gates = np.stack(gates)
    scores = unit(h) @ gates.T
    correct = np.arange(len(labels))[None, :] == np.array(writes)[:, None]
    if scores[correct].min() < 0.05 or scores[~correct].max() > 0.0:
        raise SynthesisError(
            f"ambiguous reference gates, min write {scores[correct].min():.3f}, "
            f"max other {scores[~correct].max():.3f}"
        )
    directions = unit(_np(c.model.model.embed_tokens(c.mx.array([t for t, _ in labels]))))
    edits.update(c._edits(T, 160 * gates, biases, 110 * directions))
    return SequencePlan(
        tuple(markers),
        tuple(labels),
        group,
        frozen(codes),
        amp,
        frozen(gates),
        _pack(edits),
        error,
        line_variants,
    )
