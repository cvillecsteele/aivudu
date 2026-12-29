"""Compile sparse choices observed across several example continuations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .compiler import Compiler, T, _np
from .core import SynthesisError, frozen, reader_vectors, unit
from .operations import Channel, Effect
from .selection import Decision, DecisionReader


@dataclass(frozen=True)
class Native:
    """A reference span the underlying model should generate for itself."""

    text: str


@dataclass(frozen=True)
class Example:
    """Literal spans are written. Native spans supply protected states, never output tokens."""

    start: Decision
    spans: tuple[str | Native, ...]
    stop: bool = False

    def __post_init__(self):
        if not isinstance(self.start, Decision) or self.start.continuation:
            raise ValueError("use an uncontinued Decision and put the continuation in spans")
        if isinstance(self.spans, str):
            raise TypeError("pass a tuple of spans")
        object.__setattr__(self, "spans", tuple(self.spans))
        for span in self.spans:
            text = span.text if isinstance(span, Native) else span
            if not isinstance(text, str) or not text or "<|" in text:
                raise ValueError("invalid span")


def _encode(c, example):
    ids = []
    labels = []
    parts = []
    for span in example.spans:
        native = isinstance(span, Native)
        part = span.text if native else span
        tokens = c._ids(part)
        if any(i >= 151643 for i in tokens):
            raise SynthesisError("reserved token in continuation")
        parts.append(part)
        ids.extend(tokens)
        labels.extend([None] * len(tokens) if native else tokens)
    if ids != c._ids("".join(parts)):
        raise SynthesisError(f"non-aligned span boundary in {parts!r}")
    return ids, [*labels, 151645 if example.stop else None]


def _plan(c, examples):
    seen = {}
    labels = set()
    traces = []
    for ex in examples:
        ids, writes = _encode(c, ex)
        for j, token in enumerate(writes):
            key = ex.start.tokens + tuple(ids[:j])
            if key in seen and seen[key] != token:
                raise SynthesisError("conflicting writes at an identical prefix")
            seen[key] = token
            if token is not None:
                labels.add(token)
        traces.append((ex.start.tokens, ids, writes))
    if not 1 <= len(labels) <= 13:
        raise SynthesisError(f"need 1–13 distinct literal tokens, got {len(labels)}")
    return traces


def compile_policy(c: Compiler, examples: Sequence[Example]) -> Effect:
    """Compile shared and conditional writes into a single late-layer Effect.

    Combine the readings for the same token into a single channel. Project out
    competing decision positions and unedited continuation states. To protect
    a control, include an example with only native text or no spans.
    """
    traces = _plan(c, examples)
    banks = defaultdict(list)
    for prompt, ids, writes in traces:
        states = c._state(T, list(prompt) + ids)[1][len(prompt) - 1 :]
        for h, token in zip(states, writes, strict=True):
            banks[token].append(h)
    targets = sorted(t for t in banks if t is not None)
    directions = unit(_np(c.model.model.embed_tokens(c.mx.array(targets))))
    channels = []
    for token, vector in zip(targets, directions, strict=True):
        pos = np.stack(banks[token])
        neg = np.vstack([c._background[T], *[np.stack(v) for t, v in banks.items() if t != token]])
        gate, bias = reader_vectors(pos, unit(neg), c._background[T])
        channels.append(Channel(DecisionReader(frozen(gate), frozen(bias)), vector, 110.0))
    return Effect("sparse policy", tuple(channels))
