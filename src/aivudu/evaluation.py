"""Uniform export and paired generation for native MLX-LM candidates."""

import json
from dataclasses import dataclass
from pathlib import Path

from .compiler import CHECKPOINT
from .core import Program, export_lora
from .operations import Effect, decision
from .selection import Decision, Selector
from .state_sequence import SequencePlan


@dataclass(frozen=True)
class Generation:
    text: str
    tokens: tuple[int, ...]
    stopped: bool


def export_candidate(c, plan, path):
    """Export any plan for research. Use export_lora with a Report for verified literal programs."""
    if isinstance(plan, Program):
        return export_lora(plan, path, research_only=True)
    if isinstance(plan, Effect):
        return plan.export_candidate(c, path)
    if isinstance(plan, (SequencePlan, Selector)):
        return plan.export_candidate(path)
    raise TypeError("expected Program, Effect, SequencePlan or Selector")


def load_candidate(c, path):
    """Load a separate MLX model after checking the candidate's base identity."""
    folder = Path(path).resolve()
    meta = json.loads((folder / "program.json").read_text())
    if meta.get("checkpoint") != CHECKPOINT:
        raise ValueError("incompatible candidate checkpoint")
    from mlx_lm import load

    return load(str(c.path), adapter_path=str(folder))[0]


def generate(c, prompt, *, net=None, max_tokens=128):
    """Greedy decode from a raw user turn or a rendered Decision. Preserve the stop ID in tokens."""
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    start = decision(c, prompt) if isinstance(prompt, str) else prompt
    if not isinstance(start, Decision) or start.continuation:
        raise ValueError("expected a prompt or Decision without a reference continuation")
    ids = tuple(c._decode(c.model if net is None else net, list(start.tokens), max_tokens))
    stopped = bool(ids and ids[-1] in c.tok.eos_token_ids)
    return Generation(c.tok.decode(list(ids[:-1] if stopped else ids)), ids, stopped)


def compare(c, net, prompt, *, max_tokens=128):
    """Return (base, edited) with fresh caches and identical limits."""
    return (generate(c, prompt, max_tokens=max_tokens), generate(c, prompt, net=net, max_tokens=max_tokens))


def frame(markers, text):
    """Parse one nonempty line per unique marker, returning case-folded values or None."""
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    if len(lines) != len(markers) or not markers:
        return None
    values = []
    for s, m in zip(lines, markers, strict=True):
        if text.count(m) != 1 or not s.startswith(m) or not s[len(m) :].strip():
            return None
        values.append(s[len(m) :].strip().casefold())
    return tuple(values)
