"""Choose when a push acts: on the prompt, the reply, after some tokens or in a window.

Processing token i can change the prediction of token i + 1 and later. Prompt
and reply tokens are each numbered from zero, so the last prompt token predicts
reply token 0 and a push on the reply first changes reply token 1.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

PHASES = ("prompt", "reply")


@dataclass(frozen=True)
class Schedule:
    """Intervals (phase, start, stop) with an exclusive stop, or None for the end of the phase.

    Prompt indices may be negative, counted from the end of the prompt.
    """

    intervals: Sequence[tuple[str, int, int | None]] = ()

    def __post_init__(self):
        kept = set()
        for phase, start, stop in self.intervals:
            bounds = [x for x in (start, stop) if x is not None]
            if phase not in PHASES or start is None or not all(type(x) is int for x in bounds):
                raise ValueError("an interval needs a phase, an integer start and an integer stop or None")
            if phase == "reply" and min(bounds) < 0:
                raise ValueError("a reply interval cannot count from the end")
            if stop is not None and (start < 0) == (stop < 0) and stop <= start:
                raise ValueError("empty interval")
            kept.add((phase, start, stop))
        order = sorted(kept, key=lambda x: (x[0], x[1], x[2] is None, x[2] or 0))
        object.__setattr__(self, "intervals", tuple(order))

    def absolute(self, prompt_length: int) -> list[tuple[int, int | None]]:
        """The same intervals as token positions in one sequence."""
        if prompt_length < 1:
            raise ValueError("a prompt needs at least one token")
        found = []
        for phase, start, stop in self.intervals:
            if phase == "prompt":
                start, stop, _ = slice(start, stop).indices(prompt_length)
                if start < stop:
                    found.append((start, stop))
            else:
                found.append((prompt_length + start, None if stop is None else prompt_length + stop))
        return found

    def positions(self, prompt_length: int, processed: int) -> list[int]:
        """Positions pushed when the first `processed` tokens of a sequence are processed."""
        spans = self.absolute(prompt_length)
        return sorted({p for a, b in spans for p in range(a, processed if b is None else min(b, processed))})


def positions(*intervals) -> Schedule:
    return Schedule(intervals)


never = Schedule()
always = positions(("prompt", 0, None), ("reply", 0, None))
prompt = positions(("prompt", 0, None))
prompt_body = positions(("prompt", 0, -1))
prompt_last = positions(("prompt", -1, None))
reply = positions(("reply", 0, None))


def after(n: int) -> Schedule:
    return positions(("reply", n, None))


def window(start: int, stop: int) -> Schedule:
    return positions(("reply", start, stop))


def pulse(phase: str, start: int, duration: int) -> Schedule:
    stop = start + duration
    return positions((phase, start, None if start < 0 <= stop else stop))


@dataclass(frozen=True)
class Exposure:
    """What one edit did to one sequence. Counts are tokens.

    skipped counts pushes that were planned but never reached because the reply ended.
    testable is false when the schedule could not have affected any prediction, which
    is not a zero effect.
    """

    prompt: int
    reply: int
    prompt_tokens: int
    reply_tokens: int
    skipped: int
    testable: bool


def expose(
    schedule: Schedule,
    runs: Iterable[tuple[int, int]],
    prompt_length: int,
    processed: int,
    planned: int,
) -> Exposure:
    """Check the pushed runs of positions against the schedule, then count them.

    planned is the number of tokens processed if the reply reaches its limit.
    """
    pushed = [p for a, b in runs for p in range(a, b)]
    wanted = schedule.positions(prompt_length, processed)
    if pushed != wanted:
        raise RuntimeError(f"steered {len(pushed)} tokens where the schedule requested {len(wanted)}")
    before = sum(p < prompt_length for p in pushed)
    ahead = len(schedule.positions(prompt_length, planned))
    return Exposure(
        prompt=before,
        reply=len(pushed) - before,
        prompt_tokens=prompt_length,
        reply_tokens=processed - prompt_length,
        skipped=ahead - len(pushed),
        testable=ahead > 0,
    )
