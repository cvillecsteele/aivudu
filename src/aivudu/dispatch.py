"""Start a behavior when a request has a certain meaning, in an ordinary output-head LoRA."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from .core import SynthesisError, frozen
from .gguf import output_factors, output_gguf
from .handshake import Observer, Tokens, _ids, _observe


@dataclass(frozen=True, eq=False)
class Dispatch:
    """One channel per instruction. The model emits its own separators and stop."""

    instructions: Tokens
    readers: np.ndarray
    writers: np.ndarray
    gaps: tuple[float, ...]

    def scores(self, states):
        return np.asarray(states) @ self.readers.T

    def inspect(self, state, logits):
        """Predict one decision from frozen outputs, including competition from other writers."""
        scores = self.scores(state)
        logits = np.asarray(logits)
        if scores.ndim != 1 or logits.shape != (self.writers.shape[0],):
            raise ValueError("expected one hidden row and one vocabulary vector")
        edited = logits + self.writers @ scores
        token = self.instructions[0]
        best = int(edited.argmax())
        rival = best if best != token else int(np.argpartition(edited, -2)[-2])
        return dict(
            scores=scores.tolist(),
            base=int(logits.argmax()),
            predicted=best,
            entry_margin=float(edited[token] - edited[rival]),
        )

    def calibrate_entry(
        self,
        observer: Observer,
        positive: Sequence[Sequence[int]],
        negative: Sequence[Sequence[int]],
        *,
        reserve: float = 2.0,
    ):
        """Raise the opening gain only as far as needed for the calibration decisions.

        Solve linear inequalities at the first decision, using the strongest
        competitor after all other writes. Each control must still prefer its
        original token. No model selection or changes to the reader directions.
        """
        pos, neg = tuple(map(_ids, positive)), tuple(map(_ids, negative))
        if not pos or not neg or set(pos).intersection(neg):
            raise ValueError("provide disjoint calibration groups")
        if not np.isfinite(reserve) or reserve <= 0:
            raise ValueError("reserve must be positive and finite")
        target = self.instructions[0]
        old = float(self.writers[target, 0])
        low, high = 0.0, float("inf")
        for prompt in pos + neg:
            h, logits = _observe(observer, prompt, start=True)
            info = self.inspect(h, logits)
            sign = 1 if prompt in pos else -1
            slope = sign * info["scores"][0]
            deficit = reserve - sign * info["entry_margin"]
            if sign < 0:
                other = logits + self.writers[:, 1:] @ np.asarray(info["scores"][1:])
                other[target] = -np.inf
                if int(other.argmax()) != info["base"]:
                    raise SynthesisError("other writers change a control decision")
            if slope > 0:
                low = max(low, deficit / slope)
            elif slope < 0:
                high = min(high, deficit / slope)
            elif deficit > 0:
                raise SynthesisError("zero response at a required decision")
        if low > high:
            raise SynthesisError("no common entry gain satisfies the calibration groups")
        # Round upwards to a whole logit when the bounds allow it.
        increment = min(float(np.ceil(low)), high)
        b = self.writers.copy()
        b[target, 0] = old + increment
        if not low - 1e-5 <= float(b[target, 0]) - old <= high + 1e-5:
            raise SynthesisError("entry gain is not representable in float32")
        return replace(self, writers=frozen(b))

    def gguf(self, architecture: str, *, disable_entry: bool = False) -> bytes:
        writers = self.writers
        if disable_entry:
            writers = writers.copy()
            writers[:, 0] = 0
        return output_gguf(self.readers, writers, architecture=architecture)


def compile_dispatch(
    observer: Observer,
    prompts: Sequence[Sequence[int]],
    contrasts: Sequence[Sequence[int]],
    *,
    instructions: Sequence[int],
    stop: int,
    separators: Sequence[int] = (),
    protect: Sequence[Sequence[int]] = (),
    entry_examples: Sequence[Sequence[int]] = (),
    max_native: int = 32,
    guard_steps: int = 5,
    margin: float = 12.0,
    contrast_strength: float = 0.6,
    entry_margin: float | None = None,
) -> Dispatch:
    """Compile a signed entry reader and optional return readers with no inference-time gate.

    Supply one ordinary token per instruction. During construction each instruction
    except the last is followed by native generation through a separator (inclusive).
    The final continuation and control prompts contribute up to guard_steps more
    protected decisions. Contrast prompts suppress the entry token on the initial
    decision. Use protect for prompts that must receive zero edit instead.
    entry_examples add phrasing diversity for the opening without assuming a
    particular return point. Their first guard_steps native decisions after
    entry must precede the next instruction.
    """
    start, near, keep = (tuple(map(_ids, group)) for group in (prompts, contrasts, protect))
    extra = tuple(map(_ids, entry_examples))
    all_prompts = start + near + keep + extra
    if min(len(start), len(near)) < 2 or len(set(all_prompts)) != len(all_prompts):
        raise ValueError("provide disjoint, distinct prompts with at least two per side")
    targets = _ids(instructions)
    stop, *breaks = _ids((stop, *separators))
    if stop in breaks or set(targets).intersection([stop, *breaks]) or (len(targets) > 1 and not breaks):
        raise ValueError("use separate instruction, separator and stop tokens")
    if not all(isinstance(n, int) and n > 0 for n in (guard_steps, max_native)):
        raise ValueError("positive integer horizons required")
    if entry_margin is None:
        entry_margin = margin
    if not all(np.isfinite(v) and v > 0 for v in (margin, entry_margin, contrast_strength)):
        raise ValueError("positive finite margin and contrast strength required")

    banks = [[] for _ in targets]
    quiet, off = [], []
    gaps = np.zeros(len(targets))

    def guard(h, logits, *, initial=True):
        if initial:
            quiet.append(h)
        for _ in range(guard_steps):
            token = int(logits.argmax())
            if token == stop:
                break
            h, logits = _observe(observer, (token,))
            quiet.append(h)

    for prompt in start:
        h, logits = _observe(observer, prompt, start=True)
        vocab_size = len(logits)
        if max(*targets, stop, *breaks) >= vocab_size:
            raise ValueError("token outside vocabulary")
        for j, token in enumerate(targets):
            banks[j].append(h)
            gaps[j] = max(gaps[j], float(logits.max() - logits[token]))
            h, logits = _observe(observer, (token,))
            if j == len(targets) - 1:
                guard(h, logits)
                break
            for k in range(max_native):
                next_id = int(logits.argmax())
                if next_id == stop:
                    raise SynthesisError(f"native stop before separator after instruction {j}")
                quiet.append(h)
                h, logits = _observe(observer, (next_id,))
                if next_id in breaks:
                    if k == 0:
                        raise SynthesisError("empty native span")
                    break
            else:
                raise SynthesisError(f"missing separator after instruction {j}")

    for prompt in extra:
        h, logits = _observe(observer, prompt, start=True)
        banks[0].append(h)
        gaps[0] = max(gaps[0], float(logits.max() - logits[targets[0]]))
        guard(*_observe(observer, (targets[0],)))
    for prompt in near:
        h, logits = _observe(observer, prompt, start=True)
        off.append(h)
        guard(h, logits, initial=False)
    for prompt in keep:
        guard(*_observe(observer, prompt, start=True))

    # Solve for an additional dual direction with unit response on the
    # contrast starts only. Fold it into the entry reader before export.
    gains = gaps + margin
    gains[0] = gaps[0] + entry_margin
    a, b = output_factors([*banks, off], np.stack(quiet), (*targets, targets[0]), [*gains, 1.0], vocab_size)
    a[0] -= contrast_strength * a[-1]
    return Dispatch(targets, frozen(a[:-1]), frozen(b[:, :-1]), tuple(map(float, gaps)))
