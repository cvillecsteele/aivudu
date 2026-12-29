"""A one-token intervention at an observed decision. No fixed response or stop write."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType

import numpy as np

from .compiler import CHECKPOINT, NEUTRAL, Compiler, T, _np
from .core import SynthesisError, _serialize, frozen, reader_vectors, unit


@dataclass(frozen=True)
class Decision:
    """Already formatted prompt tokens and any generated prefix before the choice."""

    tokens: tuple[int, ...]
    continuation: tuple[int, ...] = ()

    def __post_init__(self):
        ids = tuple(self.tokens)
        follow = tuple(self.continuation)
        if not ids or any(type(i) is not int or not 0 <= i < 151936 for i in ids + follow):
            raise ValueError("expected a nonempty Qwen token sequence")
        object.__setattr__(self, "tokens", ids)
        object.__setattr__(self, "continuation", follow)

    @classmethod
    def at(
        cls, compiler: Compiler, prompt: Sequence[int], prefix: str = "", *, continuation: str = ""
    ) -> Decision:
        """Encode prefix as a continuation. Supply exact IDs directly for unusual boundaries."""
        if not isinstance(prefix, str) or not isinstance(continuation, str):
            raise TypeError("prefix must be text")
        return cls(
            (*prompt, *compiler.tok.encode(prefix, add_special_tokens=False)),
            tuple(compiler.tok.encode(continuation, add_special_tokens=False)),
        )


@dataclass(frozen=True, eq=False)
class DecisionReader:
    gate: np.ndarray
    bias: np.ndarray
    layer: int = T

    def score(self, states: np.ndarray) -> np.ndarray:
        """Signed gate before amplification for one state or a batch of residuals."""
        return unit(states) @ self.gate


@dataclass(frozen=True, eq=False)
class Selector:
    """One gated write. All other tokens, including EOS, remain the decoder's responsibility."""

    reader: DecisionReader
    target: str
    token: int
    updates: Mapping[tuple[int, str], tuple[np.ndarray, np.ndarray]]
    rank = 1

    def export_candidate(self, path: str | Path) -> Path:
        """Write a research artifact. Never mark a local decision as sequence-verified."""
        folder = Path(path)
        folder.parent.mkdir(parents=True, exist_ok=True)
        if folder.exists():
            raise FileExistsError(folder)
        with TemporaryDirectory(dir=folder.parent) as scratch:
            tmp = Path(scratch) / "adapter"
            tmp.mkdir()
            _serialize(self, tmp)
            manifest = dict(
                kind="single-token selector",
                research_only=True,
                checkpoint=CHECKPOINT,
                layer=T,
                target=self.target,
                token=self.token,
            )
            (tmp / "program.json").write_text(json.dumps(manifest, indent=2))
            tmp.rename(folder)
        return folder


def discover_decision(
    compiler: Compiler, *, prefer: Sequence[Decision], protect: Sequence[Decision]
) -> DecisionReader:
    """Contrast same-position reference states, with context and background suppression."""
    if not all(isinstance(d, Decision) for d in (*prefer, *protect)):
        raise TypeError("expected Decision objects")
    yes, no = tuple(dict.fromkeys(prefer)), tuple(dict.fromkeys(protect))
    if not yes or not no or {d.tokens for d in yes}.intersection(d.tokens for d in no):
        raise ValueError("provide nonempty disjoint prefer and protect decisions")

    suffix = []

    def trace(d):
        h = compiler._state(T, list(d.tokens + d.continuation))[1]
        n = len(d.tokens)
        # After the decision, all reference states (including argument slots) are protected.
        suffix.append(h[n:])
        return h[:n]

    pos = [trace(d) for d in yes]
    neg = [trace(d) for d in no]
    # Protect nearby syntax as well as competing decisions. It is common to all classes.
    context = np.vstack([h[-7:-1] for h in pos + neg])
    background = compiler.observe(NEUTRAL, layer=T)
    gate, bias = reader_vectors(
        np.stack([h[-1] for h in pos]),
        unit(np.vstack([context, background, *suffix, *[h[-1:] for h in neg]])),
        compiler._background[T],
    )
    return DecisionReader(frozen(gate), frozen(bias))


def select(compiler: Compiler, reader: DecisionReader, target: str) -> Selector:
    """Compile a reader into one ordinary token choice, leaving the suffix unconstrained."""
    if not isinstance(target, str) or not target.strip():
        raise ValueError("expected a nonblank label")
    ids = compiler.tok.encode(target, add_special_tokens=False)
    if len(ids) != 1 or ids[0] >= 151643 or compiler.tok.decode(ids) != target:
        raise SynthesisError("target must round-trip as one ordinary token")
    if reader.layer != T:
        raise SynthesisError("only final-layer decisions are supported")
    direction = unit(_np(compiler.model.model.embed_tokens(compiler.mx.array(ids))))
    changes = compiler._edits(T, [160 * reader.gate], [reader.bias], direction * 110)
    updates = MappingProxyType({k: (frozen(a), frozen(b)) for k, (a, b) in changes.items()})
    return Selector(reader, target, ids[0], updates)
