"""Adaptive behavioral discovery. An agent chooses which of these operations to run, and when to stop.

Nothing here knows about a model, a layer or a task. Callers supply assays and
activations, and an optional meter exposing cumulative passes, tokens and seconds.
Every operation returns the ID of a structured record in the commons.
"""

import math
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

from .governor import pair_auc
from .resources import Evidence, ResourceMap, fingerprint
from .schedule import always

FIELDS = ("passes", "tokens", "seconds")


class BudgetExhausted(RuntimeError):
    """Exploration would consume time reserved for verification."""


@dataclass
class Budget:
    seconds: float
    reserve: float = 0.0
    clock: Callable[[], float] = time.time
    started: float | None = None

    def __post_init__(self):
        if self.seconds <= 0 or not 0 <= self.reserve < self.seconds:
            raise ValueError("invalid budget")
        if self.started is None:
            self.started = self.clock()

    @property
    def remaining(self):
        return self.seconds - (self.clock() - self.started)


@dataclass(frozen=True)
class Specification:
    """Behavioral objective. Acceptance maps a metric name to ("min" or "max", bound)."""

    name: str
    desired: str
    undesired: str
    conditions: Sequence[str]
    protected: Sequence[str]
    acceptance: Mapping[str, tuple[str, float]]

    def __post_init__(self):
        if not self.name or not self.conditions or not self.acceptance:
            raise ValueError("incomplete specification")
        if any(k not in ("min", "max") or not math.isfinite(v) for k, v in self.acceptance.values()):
            raise ValueError("acceptance needs min or max bounds")


@dataclass(frozen=True)
class Assay:
    """A named measurement. measure(case, row) returns a number, or None when a case gives no opportunity."""

    name: str
    version: str
    unit: str
    measure: Callable[[Mapping, Mapping], float | None]
    better: str = "higher"

    def __post_init__(self):
        if not (self.name and self.version and self.unit) or self.better not in ("higher", "lower"):
            raise ValueError("an assay needs a name, version, unit and a better direction")

    def __call__(self, case, row):
        value = self.measure(case, row)
        if value is not None and not math.isfinite(value):
            raise ValueError(f"{self.name} must return a finite number or None")
        return None if value is None else float(value)


def paired_interval(change, factors, *, draws=10000, seed=0):
    """Percentile 95% interval for a mean, resampling the levels of every factor independently.

    Crossed factors, such as topics and passages, each add their own variation. None when a
    factor has fewer than two levels, since resampling it would show no variation.
    """
    rng, weight = np.random.default_rng(seed), np.ones((draws, len(change)))
    for f in factors:
        names, level = np.unique(np.asarray(f, str), return_inverse=True)
        n = len(names)
        if n < 2:
            return None
        weight *= rng.multinomial(n, np.full(n, 1 / n), size=draws)[:, level]
    total = weight.sum(1)
    means = (weight @ np.asarray(change, float))[total > 0] / total[total > 0]
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def wilson(k, n, z=1.96):
    """Interval for a proportion. Repeated measurements within a context are not independent."""
    if n == 0:
        return None
    p, d = k / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [max(0.0, (mid - half) / d), min(1.0, (mid + half) / d)]


def per_case(cases, values):
    """One value for each case ID: the mean over its samples, since those are not independent cases."""
    found = {}
    for c, v in zip(cases, values, strict=True):
        found.setdefault(c["id"], []).append(v)
    return [sum(v) / len(v) for v in found.values()]


def case_key(case):
    """Identity of what a case shows the model, whatever its labels."""
    if "rendered" in case:  # Its turns are only a label
        return fingerprint({k: case.get(k) for k in ("rendered", "prefix", "continuations")})
    return fingerprint({k: case.get(k) for k in ("turns", "system", "prefix", "continuations")})


def _finding(loss, beyond, relief, margin):
    """Name what a removal showed, from 95% intervals. relief is None without protected cases."""
    steady = relief is None or relief[0] > -margin
    if loss[1] < margin and steady:
        falls = relief is not None and relief[0] > 0 and sum(relief) / 2 > margin
        return "harmful" if falls else "removable"
    if loss[1] < margin and relief[1] < 0:
        return "protective"
    if loss[0] > 0 and beyond[0] > 0:
        return "needed"
    if loss[0] > 0 and beyond[1] < margin:
        return "dose"
    return "unresolved"


def held_out_scores(x, labels, groups):
    """Project each group on a mean-difference direction fitted without that group."""
    x, y, g = np.asarray(x, float), np.asarray(labels, bool), np.asarray(groups)
    if x.ndim != 2 or not np.isfinite(x).all() or y.shape != (len(x),) or g.shape != y.shape:
        raise ValueError("aligned finite observations required")
    scores = np.zeros(len(x))
    for k in np.unique(g):
        fit = g != k
        if not (y & fit).any() or not (~y & fit).any():
            raise ValueError("each held-out fit needs both classes")
        pos, neg = x[fit & y].mean(0), x[fit & ~y].mean(0)
        d = pos - neg
        scores[~fit] = (x[~fit] - (pos + neg) / 2) @ d / max(np.linalg.norm(d), 1e-12)
    return scores


def _balanced_shuffle(y, blocks, rng):
    """Labels shuffled within blocks, and how far their agreement with y is from half the rows."""
    best = None
    for _ in range(1000):
        z = y.copy()
        for b in blocks:
            z[b] = rng.permutation(z[b])
        miss = abs(int((z == y).sum()) - len(y) / 2)
        if best is None or miss < best[0]:
            best = miss, z
        if miss == 0:
            break
    return best


def shuffled_labels(labels, groups, *, seed=0):
    """Labels shuffled within groups so that half agree with the real ones, or as near as parity allows.

    An unbalanced shuffle keeps part of a strong contrast, sometimes reversed.
    """
    y, g = np.asarray(labels, bool), np.asarray(groups)
    miss, z = _balanced_shuffle(y, [g == k for k in np.unique(g)], np.random.default_rng(seed))
    if miss > 1:
        raise ValueError("the groups do not allow a balanced shuffle")
    return z


def control_labels(labels, groups, *, count=32, seed=0):
    """Several shuffles, one per row, for control directions. Each is as balanced as the groups allow."""
    y, g = np.asarray(labels, bool), np.asarray(groups)
    blocks = [np.flatnonzero(g == k) for k in np.unique(g)]
    if not any(0 < y[b].sum() < len(b) for b in blocks):
        blocks = [np.arange(len(y))]  # Labels never vary within a group.
    rng = np.random.default_rng(seed)
    return np.array([_balanced_shuffle(y, blocks, rng)[1] for _ in range(count)])


def shuffled_directions(x, draws, direction, *, count=8):
    """Mean differences under shuffled labels, without their component along direction, and the draws used.

    They vary the way the activations do, so they control for more than isotropic
    noise. Fewer than count are returned when the rows span no other direction.
    """
    x, out, used = np.asarray(x, float), [], []
    for z in draws:
        d = x[z].mean(0) - x[~z].mean(0)
        rest = d - (d @ direction) * direction
        size = np.linalg.norm(rest)
        if size > 1e-6 * np.linalg.norm(d):
            out.append(rest / size)
            used.append(z)
        if len(out) == count:
            break
    return np.array(out).reshape(-1, x.shape[1]), np.array(used, bool).reshape(-1, len(x))


def native_norm(result):
    """Mean activation norm at a contrasted site. Records from before it was stored give it by division."""
    return result.get("native_norm") or result["norm"] / result["relative_norm"]


def _plain(schedule):
    """A schedule as it reads back from JSON."""
    return [list(x) for x in schedule.intervals]


@dataclass
class Session:
    specification: Specification
    commons: ResourceMap
    meter: object | None = None
    provenance: dict = field(default_factory=dict)
    budget: Budget | None = None
    _recorded: np.ndarray = field(default_factory=lambda: np.zeros(len(FIELDS) + 1), init=False, repr=False)

    def _spent(self):
        return np.array([getattr(self.meter, k, 0) for k in FIELDS], float)

    def measure(self, activity, call):
        """Run one experiment and return its result with the metered cost.

        A nested experiment reports its own cost, which the outer one leaves out.
        """
        if self.budget and activity != "verification" and self.budget.remaining <= self.budget.reserve:
            raise BudgetExhausted(f"{activity} would use time reserved for verification")
        before, start, inner = self._spent(), time.monotonic(), self._recorded.copy()
        result = call()
        total = np.r_[self._spent() - before, time.monotonic() - start]
        used = total - (self._recorded - inner)
        self._recorded = inner + total
        return result, dict(activity=activity, **dict(zip((*FIELDS, "wall"), used.tolist(), strict=True)))

    def _log(self, arrays=None, **values):
        values["subject"] = dict(specification=self.specification.name, **values["subject"])
        values.setdefault("provenance", self.provenance)
        return self.commons.log(Evidence(**values), arrays=arrays)

    def characterize_baseline(self, cases, assay, *, split, minimum=0.1, version="1"):
        """Assay each case for undesired events among its opportunities, grouped by condition.

        The deficit lists conditions above the minimum rate. An empty deficit is
        logged as inconclusive, since there is nothing to improve on these cases.
        """
        cases = list(cases)
        request = dict(
            operation="baseline",
            specification=self.specification.name,
            cases=cases,
            assay=getattr(assay, "__qualname__", repr(assay)),
            version=version,
            minimum=minimum,
        )
        if (known := self.commons.reuse(request)) is not None:
            return known
        rows, cost = self.measure("baseline", lambda: [dict(c, **assay(c)) for c in cases])
        groups = {}
        for r in rows:
            g = groups.setdefault(r["condition"], dict(cases=0, undesired=0, opportunities=0))
            g["cases"] += 1
            g["undesired"] += r["undesired"]
            g["opportunities"] += r["opportunities"]
        for g in groups.values():
            g["rate"] = g["undesired"] / g["opportunities"] if g["opportunities"] else None
        allowed = set(self.specification.protected)
        deficit = [
            k for k, g in groups.items() if k not in allowed and g["rate"] is not None and g["rate"] > minimum
        ]
        return self._log(
            kind="baseline",
            status="observational" if deficit else "inconclusive",
            subject=dict(behavior=self.specification.undesired),
            conditions=dict(split=split, conditions=list(groups)),
            result=dict(by_condition=groups, deficit=deficit),
            uncertainty={k: wilson(g["undesired"], g["opportunities"]) for k, g in groups.items()},
            cost=cost,
            request=request,
        )

    def evaluate(self, run, assay, *, baseline=None, by=("id",), vary=(), draws=10000, seed=0):
        """Score one run with an assay, and pair each case with the same case in a baseline run.

        run and baseline come from aivudu.lab.Runner. Scoring reads their saved rows and calls
        no model. by names the case keys to resample for the interval, one for each source of
        variation. Samples of one case share its id, so they are resampled together, and counts gives
        cases apart from samples. A difference here has no control direction, so it is never logged as causal.
        vary names case keys that may differ from the baseline, such as system for a prompt-only arm.
        """

        def fixed(r):
            return [{k: v for k, v in c.items() if k not in vary} for c in r.cases]

        if baseline is not None and fixed(baseline) != fixed(run):
            raise ValueError("a baseline needs the same cases. Name keys that differ on purpose in vary")
        if baseline is not None and baseline.split != run.split:
            raise ValueError("a baseline needs the same split")
        if baseline is not None and getattr(run, "prefill_cut", None) != getattr(
            baseline, "prefill_cut", None
        ):
            raise ValueError("a baseline needs the same prefill boundary")
        if baseline is not None and getattr(run, "component_taps", ()) != getattr(
            baseline, "component_taps", ()
        ):
            raise ValueError("a baseline needs the same component observations")
        if baseline is not None and getattr(run, "memory_taps", ()) != getattr(baseline, "memory_taps", ()):
            raise ValueError("a baseline needs the same memory observations")
        if baseline is not None and getattr(run, "timeline", False) != getattr(baseline, "timeline", False):
            raise ValueError("a baseline needs the same logit observation plan")
        for k in by:
            if any(k not in c for c in run.cases):
                raise ValueError(f"every case needs {k}")

        def score(r):
            values = [assay(c, row) for c, row in zip(r.cases, r.rows, strict=True)]
            return np.array([np.nan if v is None else v for v in values])

        def mean(x):
            return float(np.nanmean(x)) if np.isfinite(x).any() else None

        values = score(run)
        arrays, eligible = dict(values=values), np.isfinite(values)

        def distinct(use):
            return len({c["id"] for c, x in zip(run.cases, use, strict=True) if x})

        counts = dict(cases=distinct(eligible | True), eligible=distinct(eligible))
        if any("sample" in c for c in run.cases):
            counts["samples"] = len(values)
        result, limitations, interval = (
            dict(unit=assay.unit, better=assay.better, mean=mean(values)),
            [],
            None,
        )
        reached = [any(e.testable for e in seen) for seen in run.exposures if seen]
        testable = not reached or any(reached) or bool(run.intervention["adapters"])
        if baseline is not None:
            other = score(baseline)
            arrays["baseline"], both = other, eligible & np.isfinite(other)
            counts["paired"] = distinct(both)
            change = (values - other)[both]
            result.update(baseline=mean(other), difference=mean(change) if testable else None)
            if testable and both.any():
                factors = [[c[k] for c, use in zip(run.cases, both, strict=True) if use] for k in by]
                interval = paired_interval(change, factors, draws=draws, seed=seed)
            limitations.append("No control direction was compared, so the effect may not be specific.")
        if all("stopped" in row for row in run.rows):
            counts["truncated"] = sum(not row["stopped"] for row in run.rows)
        if not testable:
            limitations.append("The effect is not testable. No push could reach a scored token.")
        result.update(
            counts=counts,
            exposure=[
                dict(
                    prompt=sum(e.prompt for e in seen),
                    reply=sum(e.reply for e in seen),
                    skipped=sum(e.skipped for e in seen),
                    unpushed=sum(not e.prompt + e.reply for e in seen),
                    untestable=sum(not e.testable for e in seen),
                )
                for seen in zip(*run.exposures, strict=True)
            ],
        )
        enough = testable and counts.get("paired", counts["eligible"])
        return self._log(
            kind="response" if run.intervention else "baseline",
            status="observational" if enough else "inconclusive",
            subject=dict(operation="evaluate", assay=assay.name, version=assay.version),
            conditions=dict(
                split=run.split, cases=counts["cases"], **(dict(varied=list(vary)) if vary else {})
            ),
            intervention=run.intervention,
            result=result,
            uncertainty=dict(interval=interval, by=list(by)),
            limitations=limitations,
            parents=[run.id] + ([baseline.id] if baseline is not None else []),
            arrays=arrays,
        )

    def contrast(self, sites, labels, groups, *, concept, split, cost=None):
        """Log one candidate direction per site, scored on groups withheld from its fit.

        Rows are aligned with labels. Shared captures cost nothing extra, so pass
        the capture cost once. Separation is an association, never evidence of control.
        """
        labels = np.asarray(labels, bool)
        shuffles = control_labels(labels, groups)
        ids = []
        for i, (site, x) in enumerate(sites.items()):
            x = np.asarray(x, float)
            s = held_out_scores(x, labels, groups)
            delta = x[labels].mean(0) - x[~labels].mean(0)
            norm, size = float(np.linalg.norm(delta)), float(np.linalg.norm(x, axis=1).mean())
            spread = math.sqrt((s[labels].var() + s[~labels].var()) / 2)
            direction = delta / max(norm, 1e-12)
            shuffled, draws = shuffled_directions(x, shuffles, direction)
            agree = (draws == labels).mean(1)
            ids.append(
                self._log(
                    kind="association",
                    status="observational",
                    subject=dict(site=site, concept=concept),
                    conditions=dict(
                        split=split,
                        rows=len(x),
                        groups=len(set(groups)),
                        shuffle_agreement=[float(agree.min()), float(agree.max())] if len(agree) else None,
                    ),
                    result=dict(
                        auc=pair_auc(s[labels], s[~labels]),
                        separation=float((s[labels].mean() - s[~labels].mean()) / max(spread, 1e-12)),
                        norm=norm,
                        relative_norm=norm / max(size, 1e-12),
                        native_norm=size,
                    ),
                    limitations=["Association only. Recognizing a context may not control behavior."],
                    cost=cost if cost and i == 0 else {},
                    arrays=dict(
                        direction=direction,
                        mean=x.mean(0),
                        scores=s,
                        shuffled=shuffled,
                        draws=draws,
                    ),
                )
            )
        return ids

    def rank_candidates(self, *, concept=None, schedule=None):
        """Causal candidates by selectivity, then untested ones by association, then failed ones.

        With a schedule, only responses measured under it count. A response of several
        sites together is not evidence about any one of them.
        """
        subject = dict(specification=self.specification.name)
        if concept:
            subject["concept"] = concept
        out = []
        for k, r in self.commons.find(kind="association", subject=subject):
            tests = [t for _, t in self.commons.find(kind="response") if list(t.parents) == [k]]
            if schedule is not None:
                wanted = _plain(schedule)
                tests = [t for t in tests if t.intervention.get("schedule", _plain(always)) == wanted]
            verdict = any(t.status == "causal" for t in tests) if tests else None
            row = dict(id=k, site=r.subject["site"], concept=r.subject["concept"], status=r.status)
            measured = [
                t.result["selectivity"] for t in tests if t.status == "causal" and "selectivity" in t.result
            ]
            row["selectivity"] = measured[-1] if measured else None
            out.append(dict(row, controllable=verdict, **r.result))

        def order(c):
            score = -math.inf if c["selectivity"] is None else c["selectivity"]
            tier = {True: 0, None: 1, False: 2}[c["controllable"]]
            return tier, -score, -c["auc"], -c["separation"], c["site"]

        return sorted(out, key=order)

    def perturb(
        self,
        candidate,
        effect,
        strengths,
        *,
        split,
        operation,
        controls=2,
        ratio=3.0,
        agreement=0.8,
        seed=0,
        null="random",
        protect=None,
        increase=False,
        reference=None,
        schedule=None,
        request=None,
    ):
        """Measure a response curve against equally strong control directions.

        effect(vector, strength) returns one outcome per context. Strengths start
        at zero. A causal verdict needs a mean change at the last strength at least
        ratio times the largest control change, with agreement across contexts.

        null="random" uses isotropic directions. null="shuffled" uses the stricter
        shuffled-label directions saved by contrast. protect has the same signature
        as effect and measures contexts that should not move, in the same units.
        increase=True means outcomes rise as the behavior moves the wanted way, and
        a fall is then never causal.

        A list of candidates is tested as one unit. effect then receives a list with one
        vector per site, and each shuffled control uses the same label shuffle at every
        site. reference names candidates whose saved controls are used instead. schedule
        is recorded with the result. An identical request returns the stored record.
        """
        if len(strengths) < 2 or strengths[0] != 0 or controls < 1:
            raise ValueError("start at zero and include a control")
        if null not in ("random", "shuffled"):
            raise ValueError("unknown control")
        if request is not None and (known := self.commons.reuse(request)) is not None:
            return known
        joint = not isinstance(candidate, str)
        members = list(candidate) if joint else [candidate]
        records = [self.commons.records[k] for k in members]
        if len({r.subject["concept"] for r in records}) != 1:
            raise ValueError("the sites of one candidate need the same concept")
        vectors = [self._directions(k)[0] for k in members]
        if null == "random":
            rng = np.random.default_rng(seed)
            shams = [rng.normal(size=(controls, len(v))) for v in vectors]
            shams = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in shams]
        else:
            source = (
                members if reference is None else [reference] if isinstance(reference, str) else reference
            )
            shams = self._shuffled(list(source), controls)
        v = vectors if joint else vectors[0]
        shams = [list(u) if joint else u[0] for u in zip(*shams, strict=True)]

        def run():
            curve = np.array([effect(v, s) for s in strengths], float)
            sham = np.array([effect(u, strengths[-1]) for u in shams], float)
            return curve, sham, np.array([protect(v, s) for s in strengths], float) if protect else None

        (curve, sham, kept), cost = self.measure("intervention", run)
        change = curve - curve[0]
        final = change[-1]
        control = np.abs((sham - curve[0]).mean(1))
        agree = float(np.mean(np.sign(final) == np.sign(final.mean())))
        gain = float(final.mean()) if increase else abs(float(final.mean()))
        causal = bool(gain > ratio * control.max() and agree >= agreement)
        steps = np.diff(curve, axis=0) * np.sign(final.mean())
        side, arrays = {}, {}
        if kept is not None:
            collateral = float(np.abs(kept[-1] - kept[0]).mean())
            side = dict(collateral=collateral, selectivity=gain - collateral)
            arrays = dict(protected=kept)
        return self._log(
            kind="response",
            status="causal" if causal else "failed",
            subject=dict(
                site=" + ".join(r.subject["site"] for r in records), concept=records[0].subject["concept"]
            ),
            conditions=dict(split=split, contexts=curve.shape[1]),
            intervention=dict(
                operation=operation,
                strengths=list(strengths),
                vector="unit direction",
                **(dict(schedule=_plain(schedule)) if schedule is not None else {}),
            ),
            controls={f"{null}_mean_change": control.tolist(), "threshold_ratio": ratio},
            result=dict(
                mean_change=change.mean(1).tolist(),
                agreement=agree,
                monotone=float((steps > 0).all(0).mean()),
                **side,
            ),
            uncertainty=dict(sd=change.std(1).tolist()),
            limitations=[f"Tested by {operation} at this site and these strengths only."],
            parents=members,
            cost=cost,
            request=request,
            arrays=dict(curve=curve, controls=sham, strengths=np.asarray(strengths, float), **arrays),
        )

    def _directions(self, candidate):
        with self.commons.record_arrays(candidate) as d:
            return d["direction"], d.get("shuffled"), d.get("draws")

    def _shuffled(self, members, count):
        """Saved controls for each member. Several members must share the label shuffles."""
        _, shuffled, draws = zip(*map(self._directions, members), strict=True)
        if any(x is None or len(x) < count for x in shuffled):
            raise ValueError("too few shuffled controls were saved for this candidate")
        if len(members) > 1 and any(
            z is None or not np.array_equal(z[:count], draws[0][:count]) for z in draws
        ):
            raise ValueError("the sites of one candidate need controls from the same shuffles")
        return [x[:count] for x in shuffled]

    def _overlap(self, candidates, real):
        """Cosine with the real direction at each site they share."""

        def directions(ids):
            return {self.commons.records[k].subject["site"]: self._directions(k)[0] for k in ids}

        a, b = directions(candidates), directions(real)
        return {site: float(v @ b[site]) for site, v in a.items()}

    def check_null(self, shuffled, real, *, limit=0.5):
        """Refuse shuffled candidates that resemble the real ones, before any model time is spent.

        Returns the absolute cosine at each site. A clean screen says little about a
        shuffle that kept the real direction or its reverse.
        """

        overlap = {site: abs(x) for site, x in self._overlap(shuffled, real).items()}
        if np.median(list(overlap.values())) > limit:
            raise ValueError("shuffled labels give directions that resemble the real ones")
        return overlap

    def screen(
        self,
        candidates,
        effect=None,
        protect=None,
        *,
        fraction,
        split,
        operation,
        run=None,
        target=None,
        protected=None,
        assay=None,
        schedule=None,
        objective="selectivity",
        reference=None,
        controls=8,
        **options,
    ):
        """Test candidates in the given order at one strength and rank those that give control.

        Pass run, an aivudu.lab.Runner, with target cases, protected cases and an assay that
        has a value for every case. Or pass effect and protect, which take (site, vector,
        strength) and return one outcome per context in the same units. Those outcomes must
        rise as the behavior moves the wanted way. They run once unedited, at strength 0.

        A candidate is a contrast ID, or a list of IDs to push together. Strength is a fraction
        of the mean activation norm at each site. objective="selectivity" ranks by target change
        minus mean absolute protected change. "leverage" ranks by target change alone, and
        protected contexts are optional. reference lists the candidates of an earlier screen,
        in the same order, whose controls these candidates must face, as a null screen should.

        The commons is saved after each candidate, and with run a repeated screen continues
        after the last one. The record is failed only when every candidate was tested. A
        spent budget leaves the rest unscreened. Failed candidates keep their change, the
        largest control change and the reason, so a near miss differs from no effect.
        """
        candidates = list(candidates)
        if not candidates or not fraction or not math.isfinite(fraction):
            raise ValueError("candidates and a nonzero finite fraction required")
        if objective not in ("selectivity", "leverage"):
            raise ValueError("the objective is selectivity or leverage")
        shared = None
        if run is not None:
            if effect or protect or not target or assay is None:
                raise ValueError("with run, give target cases and an assay instead of effect and protect")
            target, protected, schedule = list(target), list(protected or ()), schedule or always
            settings = dict(operation=operation, schedule=schedule, split=split)
            effect = run.effect(target, assay, **settings)
            protect = run.effect(protected, assay, **settings) if protected else None
            shared = dict(
                operation="screen candidate",
                execution=run.settings,
                cases=fingerprint([target, protected]),
                assay=[assay.name, assay.version, assay.better],
                edit=operation,
                schedule=_plain(schedule),
                split=split,
                controls=controls,
                options=options,
            )
        elif effect is None:
            raise ValueError("give effect or run")
        if protect is None and objective == "selectivity":
            raise ValueError("selectivity needs protected contexts")

        def listed(c):
            return [c] if isinstance(c, str) else list(c)

        records = self.commons.records
        sites = [[records[k].subject["site"] for k in listed(c)] for c in candidates]
        facing, overlap = [None] * len(candidates), {}
        if reference is not None:
            facing = list(reference)
            if [[records[k].subject["site"] for k in listed(c)] for c in facing] != sites:
                raise ValueError("the reference needs the same sites in the same order")
            overlap = self._overlap(sum(map(listed, candidates), []), sum(map(listed, facing), []))
        unedited = {}

        def at(call, candidate, where, sizes):
            def outcomes(vector, strength):
                if strength:
                    if isinstance(candidate, str):
                        return call(where[0], vector, strength)
                    return call(where, vector, [strength * x for x in sizes])
                if call not in unedited:
                    unedited[call] = call(where[0], vector, 0)
                return unedited[call]

            return outcomes if call else None

        tested = []
        for c, where, ref in zip(candidates, sites, facing, strict=True):
            seen = [records[k].result for k in listed(c)]
            sizes = [native_norm(r) for r in seen]
            if run is not None and operation == "project":
                sizes = [1.0] * len(sizes)  # A projection removes a fraction of the component.
            strengths = [0, fraction * sizes[0] if isinstance(c, str) else fraction]
            try:
                k = self.perturb(
                    c,
                    at(effect, c, where, sizes),
                    strengths,
                    split=split,
                    operation=operation,
                    controls=controls,
                    null="shuffled",
                    protect=at(protect, c, where, sizes),
                    increase=True,
                    reference=ref,
                    schedule=schedule,
                    request=shared and dict(shared, candidate=c, strengths=strengths, reference=ref),
                    **options,
                )
            except BudgetExhausted:
                break
            tested.append(k)
            self.commons.save()
        ranked, failed = [], []
        for c, k in zip(candidates, tested, strict=False):
            r = records[k]
            change, largest = r.result["mean_change"][-1], max(r.controls["shuffled_mean_change"])
            row = dict(id=c, site=r.subject["site"], change=change, control=largest)
            row |= {x: r.result[x] for x in ("collateral", "selectivity") if x in r.result}
            if r.status != "causal":
                ratio = r.controls["threshold_ratio"]
                if change < 0:
                    reason = "moved the wrong way"
                elif change <= largest:
                    reason = "no larger than a control"
                elif change <= ratio * largest:
                    reason = f"less than {ratio:g} times the largest control"
                else:
                    reason = "contexts disagree"
                failed.append(row | dict(agreement=r.result["agreement"], reason=reason))
                continue
            ranked.append(row | (dict(deployable="unproven") if objective == "leverage" else {}))
        key = "change" if objective == "leverage" else "selectivity"
        ranked.sort(key=lambda r: (-r[key], r["site"]))
        rest = candidates[len(tested) :]
        null = (
            dict(overlap=overlap, flagged=[x for x, y in overlap.items() if abs(y) > 0.5]) if overlap else {}
        )
        return self._log(
            kind="intervention",
            status="causal" if ranked else "inconclusive" if rest else "failed",
            subject=dict(operation="screen"),
            conditions=dict(split=split, candidates=len(candidates)),
            intervention=dict(
                operation=operation,
                fraction=fraction,
                vector="unit direction",
                **(dict(schedule=_plain(schedule)) if schedule is not None else {}),
            ),
            controls=dict(directions="shuffled labels", per_candidate=controls),
            result=dict(objective=objective, ranked=ranked, failed=failed, unscreened=rest, **null),
            limitations=[
                "One strength. Confirm finalists with response curves and generated text.",
                "Exploratory. The rate of false selections was not measured.",
            ],
            parents=tested,
        )

    def spend(self, cases, reason):
        """Mark cases whose results have informed the design. They stay usable, but never as final cases."""
        if not reason:
            raise ValueError("say why the cases are spent")
        used = self.commons.installations.setdefault("cases", {})
        used.update({case_key(c): dict(spent=reason) for c in cases})

    def claim(self, cases, owner):
        """Reserve fresh cases for one final test. The same owner may repeat it, and nothing else may."""
        used = self.commons.installations.setdefault("cases", {})
        for c in cases:
            before = used.get(case_key(c), dict(owner=owner))
            if before != dict(owner=owner):
                reason = before.get("spent", "already used for another final test")
                raise ValueError(f"a final test needs fresh cases, and {c['id']} is not: {reason}")
        used.update({case_key(c): dict(owner=owner) for c in cases})

    def prune(
        self,
        parts,
        build,
        *,
        run,
        target,
        assay,
        split,
        margin,
        protected=(),
        remove=None,
        alone=False,
        confirms=None,
        by=("id",),
        least=10,
        size=lambda edit: abs(edit.strength),
        draws=10000,
        seed=0,
    ):
        """Take parts out of a working edit and measure what each removal loses. Experimental.

        parts maps names to lists of edits, grouped by the caller. build(kept, scale) returns the
        Intervention with those edits at that share of their strength. remove lists the part names,
        or tuples of names, to take out. By default each part is removed once.

        Every removal is compared with the full edit scaled down to the same total push, since less
        push does less. margin is the largest loss that does not matter, in the assay's unit, and
        must be set before the run. The findings rest on paired 95% intervals:

        needed: the effect falls, by more than the smaller dose explains
        dose: the effect falls, and the smaller dose explains it
        removable: the loss is within the margin, and so is any added protected damage
        harmful: removable, and protected damage falls by more than the margin
        protective: the effect stays, but protected damage grows
        unresolved: anything else, or fewer than least levels of a by factor

        Two parts that can each go may not both go. Test the final edit with remove=[("a", "b")],
        confirms=<this record> and fresh cases.
        """
        target, protected = list(target), list(protected)
        names = [(x,) if isinstance(x, str) else tuple(x) for x in (parts if remove is None else remove)]
        if not (target and names and margin > 0 and math.isfinite(margin)):
            raise ValueError("target cases, a removal and a positive margin required")
        if any(not set(x) < set(parts) or not x for x in names):
            raise ValueError("each removal must name some of the parts and leave at least one")
        if confirms is not None:
            self.claim(target + protected, fingerprint([confirms, names]))
        else:
            self.spend(target + protected, "used to prune an edit")
        sign = 1 if assay.better == "higher" else -1
        total = sum(size(e) for group in parts.values() for e in group)

        def score(program, cases):
            result = run(program, cases, split=split)
            reached = [any(e.testable for e in seen) for seen in result.exposures if seen]
            if reached and not any(reached):
                raise ValueError("not testable, because no push could reach a scored token")
            values = [assay(c, row) for c, row in zip(result.cases, result.rows, strict=True)]
            if None in values:
                raise ValueError(f"{assay.name} needs a value for every case")
            return result.id, sign * np.array(per_case(result.cases, values))

        base = score(None, target)
        kept = score(None, protected) if protected else None

        def arm(chosen, scale=1.0):
            program = build([e for k in parts if k in chosen for e in parts[k]], scale)
            ids, effect = score(program, target)
            if not protected:
                return [ids], effect - base[1], None
            other, values = score(program, protected)
            return [ids, other], effect - base[1], np.abs(values - kept[1])

        def paired(change, cases):
            factors = [[c[k] for c in cases] for k in by]
            enough = min(len(set(map(str, f))) for f in factors) >= least
            interval = paired_interval(change, factors, draws=draws, seed=seed) if enough else None
            return dict(mean=float(change.mean()), interval=interval)

        full = arm(parts)
        effect = paired(full[1], target)
        works = effect["interval"] is not None and effect["interval"][0] > 0
        found, logged = {}, []
        for x in names:
            rest = [k for k in parts if k not in x]
            scale = sum(size(e) for k in rest for e in parts[k]) / total
            without, dose = arm(rest), arm(parts, scale)
            row = dict(
                scale=scale,
                loss=paired(full[1] - without[1], target),
                beyond_dose=paired(dose[1] - without[1], target),
                relief=paired(full[2] - without[2], protected) if protected else None,
            )
            intervals = [v["interval"] for v in (row["loss"], row["beyond_dose"], row["relief"]) if v]
            if None in intervals:
                row |= dict(finding="unresolved", reason=f"fewer than {least} independent cases")
            elif not works:
                row |= dict(finding="unresolved", reason="the full edit has no effect that could be lost")
            else:
                row["finding"] = _finding(*(intervals if protected else [*intervals, None]), margin)
            found[" + ".join(x)] = row
            status = dict(needed="causal", unresolved="inconclusive").get(row["finding"], "observational")
            logged.append(
                self._log(
                    kind="response",
                    status=status,
                    subject=dict(operation="removal", removed=sorted(x), kept=sorted(rest)),
                    conditions=dict(split=split, cases=len(target), protected=len(protected)),
                    intervention=dict(removed=sorted(x), scale=scale),
                    controls=dict(same_dose=row["beyond_dose"]),
                    result=row,
                    parents=[*full[0], *without[0], *dose[0]],
                )
            )
        singles = {k: paired(arm([k])[1], target) for k in parts} if alone else {}
        return self._log(
            kind="intervention",
            status="observational" if works else "inconclusive",
            subject=dict(operation="prune", parts=list(parts)),
            conditions=dict(split=split, cases=len(target), protected=len(protected)),
            intervention=dict(parts={k: len(v) for k, v in parts.items()}),
            controls=dict(dose="the full edit scaled to the same total push"),
            result=dict(
                margin=margin,
                unit=assay.unit,
                effect=effect,
                damage=paired(full[2], protected) if protected else None,
                removals=found,
                alone=singles,
            ),
            limitations=[
                "Several removals share these cases, so some may look removable by chance.",
                "Parts that can go one at a time may not go together.",
            ],
            parents=logged + ([confirms] if confirms is not None else []),
        )

    def assess(self, metrics):
        """Compare metrics with the acceptance criteria. Missing or nonfinite values never pass."""
        missing, failed, met = [], [], []
        for name, (side, bound) in self.specification.acceptance.items():
            value = metrics.get(name)
            if value is None:
                missing.append(name)
            elif math.isfinite(value) and (value >= bound if side == "min" else value <= bound):
                met.append(name)
            else:
                failed.append(name)
        status = "failed" if failed else "incomplete" if missing else "passed"
        return dict(status=status, met=met, failed=failed, missing=missing)

    def verify(self, adapter, metrics, *, counts, controls=None, cost=None, split="verification"):
        """Bind a verdict to one adapter digest. Raw counts are required alongside the rates."""
        verdict = self.assess(metrics)
        status = dict(passed="constraint", failed="failed", incomplete="inconclusive")[verdict["status"]]
        finite = {k: v if v is not None and math.isfinite(v) else None for k, v in metrics.items()}
        return self._log(
            kind="verification",
            status=status,
            subject=dict(adapter=adapter),
            conditions=dict(split=split),
            result=dict(
                verdict, metrics=finite, counts=counts, acceptance=dict(self.specification.acceptance)
            ),
            controls=controls or {},
            cost=cost or {},
        )

    def note(self, role, text, **details):
        """Keep hypotheses, rejections and decisions beside the evidence they depend on."""
        entry = dict(role=role, text=text, details=details, time=time.time())
        self.commons.installations.setdefault("notes", {}).setdefault(self.specification.name, []).append(
            entry
        )

    def summary(self):
        """What is known, what is untested, and what it has cost."""
        mine = [
            r
            for r in self.commons.records.values()
            if r.subject.get("specification") == self.specification.name
        ]
        evidence = {}
        for r in mine:
            evidence.setdefault(r.kind, Counter())[r.status] += 1
        return dict(
            specification=asdict(self.specification),
            evidence={k: dict(v) for k, v in evidence.items()},
            untested=[c["id"] for c in self.rank_candidates() if c["controllable"] is None],
            notes=self.commons.installations.get("notes", {}).get(self.specification.name, []),
            costs=self.commons.costs(),
            remaining_seconds=self.budget.remaining if self.budget else None,
        )
