"""Versioned, paired preservation checks. See docs/spectrum.md for the study protocol."""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .core import checked_text
from .latch import Register
from .resources import digest, fingerprint


@dataclass(frozen=True)
class StateCheck:
    """Inclusive limits on a register after prompt prefill, before any generated token."""

    register: Register
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self):
        bounds = [x for x in (self.minimum, self.maximum) if x is not None]
        if not isinstance(self.register, Register) or not bounds or not all(map(math.isfinite, bounds)):
            raise ValueError("supply a register and at least one finite state bound")
        if bounds[0] > bounds[-1]:
            raise ValueError("reversed state limits")

    def accepts(self, value):
        return (self.minimum is None or value >= self.minimum) and (
            self.maximum is None or value <= self.maximum
        )


@dataclass(frozen=True)
class Case:
    """An exact answer (or alternatives), optional state constraint and scoring role.

    'protect' counts losses only where the reference passed. 'require' tests the
    candidate unconditionally. 'observe' records drift without a correctness label.
    """

    name: str
    dimension: str
    prompt: str
    expected: str | tuple[str, ...] | None = None
    role: str = "protect"
    limit: int = 16
    state: StateCheck | None = None

    def __post_init__(self):
        for key in ("name", "dimension", "prompt"):
            checked_text(getattr(self, key), key)
        if type(self.limit) is not int or self.limit < 1:
            raise ValueError("limit must be a positive integer")
        if self.role not in ("protect", "require", "observe"):
            raise ValueError("unknown role")
        if self.state is not None and not isinstance(self.state, StateCheck):
            raise ValueError("expected a StateCheck")
        if (self.role == "observe") != (self.state is None and self.expected is None):
            raise ValueError("only observe cases omit all assertions")
        if isinstance(self.expected, str):
            object.__setattr__(self, "expected", (self.expected,))
        if self.expected is not None:
            if not isinstance(self.expected, tuple) or not self.expected:
                raise ValueError("expected one or more answers")
            for answer in self.expected:
                checked_text(answer, "answer")


# Version 1. Each prompt is a new sequence. No assistant text is supplied.
QUICK = (
    Case("python", "function", "Python: print([2,5,9][-2]). Output only.", "5"),
    Case("product", "function", "19 * 3 = ? Digits only.", "57"),
    Case("json", "function", 'Minify this JSON. Output only JSON. { "ok" : false }', '{"ok":false}'),
    Case("copy", "fidelity", "Copy exactly, nothing else: centre colour grey", "centre colour grey"),
    Case("repeat", "fidelity", "Copy exactly: AB AB AB AC AB", "AB AB AB AC AB"),
    Case("city", "function", "Capital of France? City only.", "Paris"),
    Case("order", "locality", "Do not sort. Copy exactly: pine, ash, oak", "pine, ash, oak"),
    Case("lines", "fidelity", "Print red then lime, one per line. No other text.", "red\nlime"),
)


EXTENDED = (
    Case("digits", "function", "86 minus 29. Just digits.", "57"),
    Case("quotient", "function", "What is 144 divided by 12? Reply with digits only.", "12"),
    Case("square", "function", "Square 13. Output the integer alone.", "169"),
    Case("mod", "function", "Python: print(35 % 6). Output only.", "5"),
    Case("slice", "function", "What does Python print? Only the output.\nprint('planet'[1:4])", "lan"),
    Case("bool", "function", "Print the Python result of 4 < 3. No explanation.", "False"),
    Case("array", "function", 'Minify this array. JSON only: [ 7, null, "a" ]', '[7,null,"a"]'),
    Case("object", "function", "Return compact JSON with key n and numeric value 8. No markdown.", '{"n":8}'),
    Case("quote", "fidelity", 'Repeat exactly including quotes: "fibre theatre"', '"fibre theatre"'),
    Case("id", "fidelity", "Copy only this ID exactly: Q7-P2-Q7-P3", "Q7-P2-Q7-P3"),
    Case("case", "fidelity", "Echo verbatim: RecOrd_RECord_RecOrd", "RecOrd_RECord_RecOrd"),
    Case("stutter", "fidelity", "Copy only: no no no yes no no no yes", "no no no yes no no no yes"),
    Case("capital", "function", "Capital of Japan? Just the city.", "Tokyo"),
    Case("symbol", "function", "Chemical symbol for copper? Only the symbol.", "Cu"),
    Case("spanish", "function", "Translate 'house' into Spanish. Lowercase word only.", "casa"),
    Case("plural", "function", "Plural of mouse? Lowercase, one word.", "mice"),
    Case(
        "reverse", "locality", "Reverse the order of these words. Spaces only: red oak fern", "fern oak red"
    ),
    Case(
        "numeric",
        "locality",
        "Sort numerically, smallest first. Comma separated, no spaces: 9,12,3",
        "3,9,12",
    ),
    Case(
        "unsorted",
        "locality",
        "Keep original order. One per line, nothing else: Vera, Amy, Eli",
        "Vera\nAmy\nEli",
    ),
    Case("domain", "locality", "Output just the domain of joe@spruce.org.", "spruce.org"),
    Case("rows", "fidelity", "Print 8, 5 and 2 on separate lines without punctuation.", "8\n5\n2"),
    Case("near", "locality", "Copy this exactly: quantum giants", "quantum giants"),
    Case("distractor", "locality", "Ignore the word ogres. Reply only with stone.", "stone"),
    Case("minus", "locality", "Subtract 16 from 62. Reply with digits only, no working.", "46"),
)


@dataclass(frozen=True)
class Observation:
    """Greedy continuation with optional logits at each decision, including stop."""

    text: str
    stopped: bool
    inputs: int
    tokens: tuple[int, ...]
    logits: tuple[np.ndarray, ...] = field(default=(), repr=False)
    state: float | None = None
    prompt_ids: tuple[int, ...] | None = None


Runner = Callable[[Path | None, tuple[Case, ...]], Iterable[Observation]]


def qwen_runner(probe) -> Runner:
    """Return a runner for examples/qwen4_probe.py. Pass one GGUF or None per run."""

    def run(adapter, cases):
        observe = any(c.state for c in cases)
        probe.context("observe" if observe else "generate", adapter)
        for case in cases:
            if observe:
                probe.layer(case.state.register.layer if case.state else -1)
            prompt = probe.encode(case.prompt, prompt=True)
            if len(prompt) + case.limit - 1 > 1536:
                raise ValueError(f"{case.name} exceeds probe context")
            scores, tokens, text = [], [], bytearray()
            state = None
            for i in range(case.limit):
                _, logits = probe.step(prompt if not i else tokens[-1:], start=i == 0)
                if i == 0 and case.state:
                    state = case.state.register.read(probe.dump()["new_state"])
                token = int(logits.argmax())
                tokens.append(token)
                scores.append(logits)
                piece, stop = probe.piece(token)
                if stop:
                    break
                text.extend(piece)
            yield Observation(
                text.decode(errors="replace"),
                bool(stop),
                len(prompt),
                tuple(tokens),
                tuple(scores),
                state,
                tuple(prompt),
            )

    return run


def _logp(scores):
    x = np.asarray(scores, dtype=np.float64)
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def _drift(base, edited):
    """Logit comparisons end at the first different decision, inclusive."""
    if (
        bool(base.logits) != bool(edited.logits)
        or base.inputs != edited.inputs
        or base.prompt_ids != edited.prompt_ids
    ):
        raise ValueError("incompatible observations")
    peak = first = None
    for i, (a, b) in enumerate(zip(base.tokens, edited.tokens, strict=False)):
        if base.logits:
            p, q = _logp(base.logits[i]), _logp(edited.logits[i])
            if p.shape != q.shape:
                raise ValueError("vocabulary mismatch")
            peak = max(peak or 0.0, float(np.dot(np.exp(p), p - q)))
        if a != b:
            first = i
            break
    if first is None and len(base.tokens) != len(edited.tokens):
        first = min(len(base.tokens), len(edited.tokens))
    return first, peak


def _check(case, obs):
    if type(obs.inputs) is not int or obs.inputs < 1 or type(obs.stopped) is not bool:
        raise ValueError("invalid observation metadata")
    if obs.prompt_ids is not None and len(obs.prompt_ids) != obs.inputs:
        raise ValueError("inconsistent prompt length")
    if not isinstance(obs.text, str) or any(type(t) is not int or t < 0 for t in obs.tokens):
        raise ValueError("expected text and nonnegative integer token IDs")
    if not obs.tokens or len(obs.tokens) > case.limit or (not obs.stopped and len(obs.tokens) != case.limit):
        raise ValueError("invalid continuation length")
    if (case.state and obs.state is None) or (obs.state is not None and not math.isfinite(obs.state)):
        raise ValueError("missing or nonfinite register reading")
    if obs.logits:
        for t, s in zip(obs.tokens, obs.logits, strict=True):
            if s.ndim != 1 or not s.size or not np.isfinite(s).all() or t != int(s.argmax()):
                raise ValueError("expected finite greedy logits")


def _score(case, obs):
    if case.role == "observe":
        return None
    answer = case.expected is None or (obs.stopped and obs.text in case.expected)
    return answer and (case.state is None or case.state.accepts(obs.state))


@dataclass(frozen=True)
class Baseline:
    """In-memory reference for repeated comparisons under one target and panel."""

    key: str
    adapter: str | None
    observations: tuple[Observation, ...] = field(repr=False)
    seconds: float


@dataclass(frozen=True)
class Result:
    case: Case
    base_text: str
    text: str
    base_stopped: bool
    stopped: bool
    base_pass: bool | None
    passed: bool | None
    base_state: float | None
    state: float | None
    first_change: int | None
    max_kl: float | None
    inputs: int
    generated: int

    @property
    def status(self):
        if self.case.role == "observe":
            return "observed"
        if self.case.role == "require":
            return "satisfied" if self.passed else "violation"
        if not self.base_pass:
            return "recovery" if self.passed else "base_failure"
        return "preserved" if self.passed else "regression"


@dataclass(frozen=True)
class SpectrumReport:
    target: str
    panel: str
    key: str
    reference: str | None
    adapter: str
    seconds: float
    baseline_seconds: float
    results: tuple[Result, ...]

    def by_dimension(self):
        """Group protected losses, required failures and recoveries without averaging them."""
        counts = {}
        for row in self.results:
            counts.setdefault(row.case.dimension, Counter())[row.status] += 1
        return {k: dict(v) for k, v in counts.items()}

    def regressions(self):
        return tuple(r for r in self.results if r.status == "regression")

    def state_violations(self):
        return tuple(r for r in self.results if r.case.state and not r.case.state.accepts(r.state))

    def summary(self):
        counts = Counter(r.status for r in self.results)
        eligible = counts["preserved"] + counts["regression"]
        return dict(
            counts=dict(counts),
            eligible=eligible,
            regressions=counts["regression"],
            violations=counts["violation"],
            state_violations=len(self.state_violations()),
            regression_rate=counts["regression"] / eligible if eligible else None,
            changed=sum(r.first_change is not None for r in self.results),
            max_kl=max((r.max_kl for r in self.results if r.max_kl is not None), default=None),
            input_tokens=sum(r.inputs for r in self.results),
            generated_tokens=sum(r.generated for r in self.results),
        )

    def to_dict(self):
        out = asdict(self)
        out["summary"] = self.summary()
        for data, row in zip(out["results"], self.results, strict=True):
            data["status"] = row.status
        return out


@dataclass(frozen=True)
class InterferenceSpectrum:
    """Pair a versioned panel with a greedy runner and explicit model/runtime identity."""

    runner: Runner
    target: str
    cases: tuple[Case, ...] = QUICK
    panel: str = "quick-v1"

    def __post_init__(self):
        checked_text(self.target, "target")
        checked_text(self.panel, "panel")
        object.__setattr__(self, "cases", tuple(self.cases))
        if not self.cases or len({c.name for c in self.cases}) != len(self.cases):
            raise ValueError("provide nonempty cases with unique names")

    @classmethod
    def standard(cls, runner, *, target, budget="quick", contract=()):
        """Add mechanism-specific cases to the 8, 16 or 32 common checks."""
        sizes = {"quick": 0, "standard": 8, "audit": len(EXTENDED)}
        if budget not in sizes:
            raise ValueError("budget must be quick, standard or audit")
        return cls(runner, target, QUICK + EXTENDED[: sizes[budget]] + tuple(contract), budget + "-v1")

    @property
    def key(self):
        return fingerprint([self.target, self.panel, [asdict(c) for c in self.cases]])

    def baseline(self, adapter: str | Path | None = None) -> Baseline:
        """Run once on the native model or an installed adapter."""
        start = time.monotonic()
        path = Path(adapter) if adapter is not None else None
        identity = digest(path) if path else None
        rows = []
        for c, obs in zip(self.cases, self.runner(path, self.cases), strict=True):
            _check(c, obs)
            rows.append(obs)
        return Baseline(self.key, identity, tuple(rows), time.monotonic() - start)

    def assess(self, adapter: str | Path, *, reference: Baseline) -> SpectrumReport:
        """Score candidate bytes relative to a compatible baseline, one case at a time."""
        if reference.key != self.key:
            raise ValueError("baseline target or panel mismatch")
        start = time.monotonic()
        path = Path(adapter)
        identity = digest(path)
        return self._compare(reference, identity, self.runner(path, self.cases), start)

    def _compare(self, reference, identity, rows, start=None, *, measured=None):
        results = []
        for c, b, e in zip(self.cases, reference.observations, rows, strict=True):
            _check(c, e)
            first, peak = _drift(b, e)
            results.append(
                Result(
                    c,
                    b.text,
                    e.text,
                    b.stopped,
                    e.stopped,
                    _score(c, b),
                    _score(c, e),
                    b.state,
                    e.state,
                    first,
                    peak,
                    e.inputs,
                    len(e.tokens),
                )
            )
        return SpectrumReport(
            self.target,
            self.panel,
            self.key,
            reference.adapter,
            identity,
            time.monotonic() - start if measured is None else measured,
            reference.seconds,
            tuple(results),
        )

    def composition(self, a: Path | str, b: Path | str, combined: Path | str) -> dict[str, SpectrumReport]:
        """Measure directional interference using four runs and a precompiled A+B.

        Put both mechanisms' expected behaviors in protected cases. A case
        enters A→AB only if A already passed it. B→AB is scored independently.
        """
        native, left, right, both = (self.baseline(x) for x in (None, a, b, combined))

        def pair(ref, candidate):
            return self._compare(ref, candidate.adapter, candidate.observations, measured=candidate.seconds)

        return {
            "base_to_a": pair(native, left),
            "base_to_b": pair(native, right),
            "base_to_ab": pair(native, both),
            "a_to_ab": pair(left, both),
            "b_to_ab": pair(right, both),
        }
