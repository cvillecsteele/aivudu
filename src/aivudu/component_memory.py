"""Contiguous Qwen4 state masks. Runtime layout follows latch.Register.read."""

import hashlib
from dataclasses import asdict, dataclass

import numpy as np


def _index(x, n):
    if type(x) is not int or not 0 <= x < n:
        raise ValueError(f"expected an integer index below {n}")
    return x


@dataclass(frozen=True, order=True)
class Memory:
    layer: int
    bank: str
    start: int
    width: int

    def __post_init__(self):
        if _index(self.layer, 40) % 4 == 3:
            raise ValueError("attention layers have no recurrent bank")
        sizes = {"state": (1, 128, 16384), "conv": (1, 3)}
        if self.bank not in sizes or type(self.width) is not int or self.width not in sizes[self.bank]:
            raise ValueError("invalid bank width")
        if _index(self.start, 524288 if self.bank == "state" else 24576) % self.width:
            raise ValueError("unaligned memory address")


def state(layer, head, value=None, key=None):
    """Select a recurrent head, a value row across keys, or one (value,key) coordinate."""
    start = _index(head, 32) * 16384
    if value is None:
        if key is not None:
            raise ValueError("a key needs a value row")
        return Memory(layer, "state", start, 16384)
    start += _index(value, 128) * 128
    return Memory(
        layer, "state", start if key is None else start + _index(key, 128), 128 if key is None else 1
    )


def convolution(layer, channel, slot=None):
    """One convolution channel's three stored samples or a single runtime slot."""
    start = _index(channel, 8192) * 3
    return Memory(layer, "conv", start if slot is None else start + _index(slot, 3), 3 if slot is None else 1)


@dataclass(frozen=True)
class MemoryRead:
    before: np.ndarray
    applied: np.ndarray
    end: np.ndarray | None

    @property
    def delta(self):
        return float(np.linalg.norm(self.applied - self.before))


# One complete 128 x 128 matrix for each head in every recurrent layer.
MAX_MEMORY_ADDRESSES = 30 * 32


def masks(states, transplant, mode):
    chosen = set(states) | set(transplant)
    if chosen and mode == "full":
        raise ValueError("boundary memory requires split or restore")
    if len(chosen) > MAX_MEMORY_ADDRESSES or any(not isinstance(s, Memory) for s in chosen):
        raise ValueError(f"choose at most {MAX_MEMORY_ADDRESSES} memory addresses")
    ordered = tuple(sorted(chosen))
    for a, b in zip(ordered, ordered[1:], strict=False):
        if (a.layer, a.bank) == (b.layer, b.bank) and a.start + a.width > b.start:
            raise ValueError("overlapping memory addresses")
    return ordered


def observe(raw, sites, transplant, retention=None):
    """Commit the independent whole-bank expectation to evidence without saving raw banks."""
    reads, summaries, banks = {}, [], []
    for layer, bank in sorted({(s.layer, s.bank) for s in sites}):
        key = f"{bank}-{layer}"
        size = 524288 if bank == "state" else 24576
        before = raw.get(key)
        end = raw.get(f"end-{layer}") if bank == "state" else None
        for row in [before, end] if bank == "state" else [before]:
            if row is None or row.shape != (size,) or not np.isfinite(row).all():
                raise RuntimeError(f"missing or invalid memory bank {key}")
        applied = before.copy()
        scaled = False
        for s in sites:
            if (s.layer, s.bank) != (layer, bank):
                continue
            idx = slice(s.start, s.start + s.width)
            if s in transplant:
                applied[idx] = transplant[s].vector
            elif retention and s in retention:
                scaled = True
                factor = np.float32(retention[s])
                applied[idx] = before[idx] * factor if factor else np.float32(0)
            read = MemoryRead(
                before[idx].copy(), applied[idx].copy(), None if end is None else end[idx].copy()
            )
            reads[s] = read
            summaries.append(
                dict(
                    site=asdict(s),
                    sha256=hashlib.sha256(read.before).hexdigest(),
                    delta=read.delta,
                    end_norm=None if end is None else float(np.linalg.norm(read.end)),
                )
            )
        if scaled:
            actual = raw.get("applied-" + key)
            if actual is None or actual.tobytes() != applied.tobytes():
                raise RuntimeError(f"retention readback mismatch at {key}")
        banks.append(
            dict(
                bank=key,
                before=hashlib.sha256(before).hexdigest(),
                applied=hashlib.sha256(applied).hexdigest(),
                verified=True,
            )
        )
    return reads, summaries, banks
