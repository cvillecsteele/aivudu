"""Compile transfers between fixed instructions and native greedy continuations."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest
from typing import Protocol

import numpy as np

from .core import SynthesisError, frozen
from .gguf import invocation_ids, output_factors, output_gguf

Tokens = tuple[int, ...]


class Observer(Protocol):
    def step(self, ids: Sequence[int], *, start: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Return the last output projection input and logits, resetting history on start."""
        ...


@dataclass(frozen=True)
class NativeCall:
    tokens: Tokens
    boundary: int  # Base model's greedy choice immediately after this span.


@dataclass(frozen=True)
class CallAudit:
    """Frozen reference and the return reader at and inside this span."""

    call: NativeCall
    strength: float
    peak_inside: float


@dataclass(frozen=True)
class HandoffAudit:
    expected: Tokens
    calls: tuple[CallAudit, ...]
    first_difference: int | None

    @property
    def passed(self):
        return self.first_difference is None


@dataclass(frozen=True)
class Handshake:
    markers: tuple[Tokens, ...]
    calls: tuple[tuple[NativeCall, ...], ...]
    readers: np.ndarray
    writers: np.ndarray
    stop: int
    breaks: Tokens
    max_native: int
    invocation_tokens: Tokens | None = None

    def audit(self, observer: Observer, prompt: Sequence[int], generated: Sequence[int]) -> HandoffAudit:
        """Compare free generation to the frozen model with only markers supplied.

        The reference is independent of the edited output. A match establishes
        timing and native token fidelity, leaving task correctness to the caller.
        """
        ids = _ids(prompt)
        if self.invocation_tokens is not None:
            _require_invocation(ids, self.invocation_tokens)
        ref = _rollout(observer, ids, self.markers, self.stop, self.breaks, self.max_native)
        expected = []
        calls = []
        for j, (marker, call, rows) in enumerate(zip(self.markers, ref.calls, ref.bodies, strict=True)):
            expected.extend(marker)
            expected.extend(call.tokens)
            reader = self.readers[self.returns[j]]
            strength = float(reader @ ref.writes[self.returns[j]])
            calls.append(CallAudit(call, strength, float(np.max(np.abs(np.stack(rows) @ reader)))))
        expected.append(self.stop)
        mismatch = next((i for i, (x, y) in enumerate(zip_longest(expected, generated)) if x != y), None)
        return HandoffAudit(tuple(expected), tuple(calls), mismatch)

    @property
    def returns(self) -> Tokens:
        """Indices of the channels that initiate the next marker, then the final stop."""
        return tuple(int(i) for i in np.cumsum([len(m) for m in self.markers]))

    def scores(self, states):
        """Continuous return strengths in call order. One is the calibration target."""
        return np.asarray(states) @ self.readers[list(self.returns)].T

    def gguf(self, architecture: str, *, disable_return: int | None = None) -> bytes:
        """Optionally ablate just the initiating channel of one zero-based return."""
        b = self.writers
        if disable_return is not None:
            if not 0 <= disable_return < len(self.markers):
                raise ValueError("invalid return index")
            b = b.copy()
            b[:, self.returns[disable_return]] = 0
        return output_gguf(
            self.readers, b, architecture=architecture, invocation_tokens=self.invocation_tokens
        )


def _ids(seq):
    result = tuple(seq)
    if not result or any(not isinstance(i, (int, np.integer)) or i < 0 for i in result):
        raise ValueError("expected a nonempty sequence of token IDs")
    return result


def _require_invocation(prompt: Tokens, cue: Tokens):
    if not any(prompt[i : i + len(cue)] == cue for i in range(len(prompt) - len(cue) + 1)):
        raise ValueError("prompt lacks the exact invocation sequence")


def compile_handshake(
    observer: Observer,
    markers: Sequence[Sequence[int]],
    prompts: Sequence[Sequence[int]],
    *,
    protect: Sequence[Sequence[int]],
    stop: int,
    breaks: Sequence[int] = (),
    max_native: int = 32,
    margin: float = 10,
    entry_margin: float | None = None,
    invocation_tokens: Sequence[int] | None = None,
) -> Handshake:
    """Discover native boundaries by rolling out the frozen model between markers.

    At construction only, substitute the next marker for the model's preferred
    boundary. A native span must end on a boundary within max_native tokens.
    Controls protect the base trajectory up to the same horizon or stop.
    entry_margin overrides margin for the very first token only.
    invocation_tokens embeds an explicit aLoRA gate for llama-server. With a
    gate, protect may be empty since uninvoked requests run the base model.
    Other clients can ignore the metadata and apply the adapter unconditionally.
    """
    markers = tuple(map(_ids, markers))
    prompts = tuple(map(_ids, prompts))
    protect = tuple(map(_ids, protect))
    stop, *breaks = _ids((stop, *breaks))
    if len(markers) < 2 or any(stop in m for m in markers):
        raise ValueError("provide at least two markers without the stop token")
    cue = None
    if invocation_tokens is not None:
        cue = invocation_ids(invocation_tokens, 2**31)
        for prompt in prompts:
            _require_invocation(prompt, cue)
    if len(set(prompts)) < 2 or (not protect and cue is None) or set(prompts).intersection(protect):
        raise ValueError("provide distinct examples and disjoint controls")
    if not isinstance(max_native, int) or max_native < 1 or not np.isfinite(margin) or margin <= 0:
        raise ValueError("expected a positive native horizon and margin")
    targets = tuple(t for m in markers for t in m) + (stop,)
    banks = [[] for _ in targets]
    gaps = np.zeros(len(targets))
    quiet, traces = [], []

    if entry_margin is not None and (not np.isfinite(entry_margin) or entry_margin <= 0):
        raise ValueError("entry_margin must be positive and finite")
    for prompt in prompts:
        ref = _rollout(observer, prompt, markers, stop, breaks, max_native)
        for bank, h in zip(banks, ref.writes, strict=True):
            bank.append(h)
        gaps = np.maximum(gaps, ref.gaps)
        quiet.extend(h for rows in ref.bodies for h in rows)
        traces.append(ref.calls)

    for prompt in protect:
        h, logits = _observe(observer, prompt, start=True)
        for i in range(max_native + 1):
            quiet.append(h)
            token = int(logits.argmax())
            if token == stop or i == max_native:
                break
            h, logits = _observe(observer, (token,))

    gains = gaps + margin
    if entry_margin is not None:
        gains[0] = gaps[0] + entry_margin
    if cue is not None:
        invocation_ids(cue, ref.vocab_size)
    a, b = output_factors(banks, np.stack(quiet), targets, gains, ref.vocab_size)
    return Handshake(markers, tuple(traces), frozen(a), frozen(b), stop, tuple(breaks), max_native, cue)


@dataclass
class _Rollout:
    vocab_size: int
    writes: list[np.ndarray]
    gaps: list[float]
    bodies: list[list[np.ndarray]]
    calls: tuple[NativeCall, ...]


def _observe(observer, ids, *, start=False):
    h, logits = observer.step(ids, start=start)
    if h is None or h.ndim != 1 or logits.ndim != 1 or not np.isfinite(logits).all():
        raise SynthesisError("need a final hidden row and finite logits from the frozen model")
    return h.copy(), logits


def _rollout(observer, prompt, markers, stop, breaks, max_native):
    boundaries = {stop, *breaks}
    h, logits = _observe(observer, prompt, start=True)
    if max(*boundaries, *(max(m) for m in markers)) >= len(logits):
        raise ValueError("marker or boundary outside vocabulary")
    calls, writes, gaps, bodies = [], [], [], []
    for marker in markers:
        for token in marker:
            writes.append(h)
            gaps.append(float(logits.max() - logits[token]))
            h, logits = _observe(observer, (token,))
        body, rows = [], []
        while (token := int(logits.argmax())) not in boundaries:
            if len(body) == max_native:
                raise SynthesisError(f"no native boundary after marker {len(calls)} within horizon")
            rows.append(h)
            body.append(token)
            h, logits = _observe(observer, (token,))
        if not body:
            raise SynthesisError(f"empty native span after marker {len(calls)}")
        calls.append(NativeCall(tuple(body), token))
        bodies.append(rows)
    writes.append(h)
    gaps.append(float(logits.max() - logits[stop]))
    return _Rollout(len(logits), writes, gaps, bodies, tuple(calls))
