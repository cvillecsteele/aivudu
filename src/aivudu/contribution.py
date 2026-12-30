"""Interventional ranking for one aligned pair. No cross-case claim is implied."""

import math
from dataclasses import asdict, dataclass
from random import Random

from .aligned import _offsets
from .component_study import _candidates
from .components import Component
from .resources import digest


@dataclass(frozen=True)
class Ranking:
    id: str
    rows: dict
    scores: dict

    def ordered(self, metric="necessity"):
        """Descending signed scores. Omit unavailable contrasts but retain them in rows."""
        if metric not in ("necessity", "sufficiency", "specificity", "conditional", "persistence"):
            raise ValueError("unknown ranking metric")
        return sorted(
            ((k, r[metric]) for k, r in self.rows.items() if r[metric] is not None),
            key=lambda x: (-x[1], x[0]),
        )


def _matches(layers, site, sites, norm_tol, weight_tol, rng):
    """A control must be the same peer within tolerance at every selected token."""
    by_site = {}
    for layer in layers:
        for other, record in _candidates(layer, site, sites, norm_tol, weight_tol, rng):
            if record["eligible"]:
                by_site.setdefault(other, []).append(record)
    eligible = []
    for other, records in by_site.items():
        if len(records) == len(layers):
            distance = sum(r["norm_error"] + (r["weight_error"] or 0) for r in records)
            eligible.append((distance, rng.random(), other, records))
    return [(k, r) for _, _, k, r in sorted(eligible)]


def rank(pair, candidates, assay, offsets, peers, norm_tol, weight_tol, seed, trace_token, threshold):
    sites = tuple(candidates)
    if (
        not sites
        or any(not isinstance(k, Component) or k.kind == "route" for k in sites)
        or len(sites) != len(set(sites))
    ):
        raise ValueError("rank distinct head, shared or expert writes")
    sites = tuple(sorted(sites))
    use = pair.offsets if offsets is None else _offsets(offsets, pair.alignment.length)
    if any(
        i not in pair.offsets or (pair.base.position + i, k.layer) not in pair.base.observations
        for i in use
        for k in sites
    ):
        raise ValueError("watch every ranked site and offset in both histories")
    if (
        type(peers) is not int
        or peers < 0
        or type(seed) is not int
        or any(
            type(t) not in (float, int) or not math.isfinite(t) or t < 0
            for t in (norm_tol, weight_tol, threshold)
        )
    ):
        raise ValueError("invalid matching or persistence options")
    base = pair.base
    if trace_token is not None and (
        type(trace_token) is not int
        or trace_token not in base.logp
        or not base.timeline
        or use[-1] + 1 >= len(base.timeline)
    ):
        raise ValueError("persistence needs a tracked token and at least one later supplied token")

    scores = {}
    direction = 1 if assay.better == "higher" else -1

    def measure(arm):
        value = assay(arm.run.cases[0], arm.run.rows[0])
        scores[arm.run.id] = value
        return value

    origin = measure(base)
    sham = pair.branch(events={i: dict.fromkeys(sites, 1) for i in use})
    if sham.mismatches(base, check_intervention=False) or measure(sham) != origin:
        raise RuntimeError("identity sham failed, ranking invalid")
    if origin is None:
        raise ValueError("the baseline needs an assay score")

    # Cache scalars and IDs, never all of the captured vectors.
    cache = {(): (base.run.id, 0.0, [])}

    def knockout(keys):
        key = tuple(sorted(keys))
        if key not in cache:
            arm = pair.branch(events={i: dict.fromkeys(key, 0) for i in use})
            score = measure(arm)
            exposed = all(v == "changed" for v in arm.events.values())
            loss = direction * (origin - score) if score is not None and exposed else None
            trace = []
            if trace_token is not None and loss is not None:
                trace = [
                    a[trace_token] - b[trace_token] for a, b in zip(arm.timeline, base.timeline, strict=True)
                ][use[-1] + 1 :]
            cache[key] = (arm.run.id, loss, trace)
        return cache[key]

    rng = Random(seed)
    rows = {}
    joint, joint_loss, _ = knockout(sites)
    for site in sites:
        layers = [base.at(site.layer, position=base.position + i) for i in use]
        single, loss, trace = knockout([site])
        without, remaining, _ = knockout([s for s in sites if s != site])
        source_coverage = [
            site in pair.source.at(site.layer, position=pair.source.position + i).writes for i in use
        ]
        imported, gain = None, None
        if all(source_coverage):
            arm = pair.transfer(site, offsets=use)
            imported = arm.run.id
            score = measure(arm)
            status = set(arm.events.values())
            if score is not None and "unrouted" not in status and "replaced" in status:
                gain = direction * (score - origin)
        controls = []
        for peer, records in _matches(layers, site, sites, norm_tol, weight_tol, rng)[:peers]:
            ref, effect, _ = knockout([peer])
            controls.append(dict(site=asdict(peer), run=ref, loss=effect, matches=records))
        specificity = None
        if (
            loss is not None
            and peers
            and len(controls) == peers
            and all(x["loss"] is not None for x in controls)
        ):
            specificity = abs(loss) - sum(abs(x["loss"]) for x in controls) / peers
        rows[site] = dict(
            single=single,
            donor=imported,
            without=without,
            source_coverage=source_coverage,
            recipient_coverage=[site in layer.writes for layer in layers],
            controls=controls,
            missing_peers=peers - len(controls),
            necessity=loss,
            sufficiency=gain,
            specificity=specificity,
            conditional=None if joint_loss is None or remaining is None else joint_loss - remaining,
            trace=trace,
            persistence=max((i for i, x in enumerate(trace, 1) if abs(x) > threshold), default=0)
            if trace
            else None,
            at_horizon=bool(trace and abs(trace[-1]) > threshold),
        )
    session = pair._history._runner.session
    result = dict(
        sites=[dict(site=asdict(k), **v) for k, v in rows.items()],
        scores=scores,
        joint=joint,
        joint_loss=joint_loss,
        base=base.run.id,
        sham=sham.run.id,
    )
    identity = session._log(
        kind="response",
        status="observational"
        if any(x["necessity"] is not None or x["sufficiency"] is not None for x in rows.values())
        else "inconclusive",
        subject=dict(operation="contribution ranking", assay=assay.name, version=assay.version),
        conditions=dict(
            split=base.run.split,
            offsets=use,
            unit=assay.unit,
            better=assay.better,
            trace_token=trace_token,
            threshold=threshold,
            code=digest(__file__),
        ),
        parents=[pair.id, *scores],
        controls=dict(seed=seed, peers=peers, norm_tolerance=norm_tol, weight_tolerance=weight_tol),
        intervention=dict(knockout=True, transfer=True),
        result=result,
        limitations=["One aligned pair. Signed effects are local to this assay, history and edit window."],
    )
    session.commons.save()
    return Ranking(identity, rows, scores)
