"""Matched comparisons on one supplied token. Use History.compare."""

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from random import Random

from .components import Branch, Component
from .resources import digest


@dataclass(frozen=True)
class Comparison:
    """The raw arms and their paired differences, in the caller's assay units."""

    id: str
    base: Branch
    sham: Branch
    singles: dict[Component, Branch]
    joint: Branch
    without: dict[Component, Branch]
    controls: dict[Component, list[Branch]]
    report: dict


def _candidates(layer, site, excluded, norm_tol, weight_tol, rng):
    """Match relative distances, using the seed only to break equal-distance ties."""
    target = layer.writes.get(site)
    if target is None or not target.norm:
        return []
    found = []
    for w in layer.ranked(site.kind):
        if w.site in excluded or not w.norm:
            continue
        norm = abs(w.norm - target.norm) / target.norm
        weight = None
        if target.weight is not None:
            if not target.weight:
                continue
            weight = abs(w.weight - target.weight) / target.weight
        eligible = norm <= norm_tol and (weight is None or weight <= weight_tol)
        found.append(
            (
                norm + (weight or 0),
                rng.random(),
                w.site,
                dict(site=asdict(w.site), norm_error=norm, weight_error=weight, eligible=eligible),
            )
        )
    return [(k, row) for _, _, k, row in sorted(found)]


def compare(history, scales, assay, peers, norm_tol, weight_tol, seed, **options):
    if (
        not isinstance(scales, Mapping)
        or not scales
        or any(
            not isinstance(k, Component)
            or k.kind == "route"
            or isinstance(v, bool)
            or not isinstance(v, int | float)
            or not 0 <= v < 1
            for k, v in scales.items()
        )
    ):
        raise ValueError("provide one or more component scales in [0, 1)")
    if (
        type(peers) is not int
        or peers < 0
        or type(seed) is not int
        or any(
            isinstance(t, bool) or not isinstance(t, int | float) or not math.isfinite(t) or t < 0
            for t in (norm_tol, weight_tol)
        )
    ):
        raise ValueError("invalid peer count, seed or matching tolerance")
    scales = dict(scales)
    sites = sorted(scales)
    options["watch"] = sorted(set(options["watch"]) | {s.layer for s in sites})
    options["tokens"] = list(options["tokens"])
    options["later"] = {p: list(layers) for p, layers in (options["later"] or {}).items()}
    arms = {}
    scores = {}

    def run(edits):
        key = tuple(sorted(edits.items()))
        if key not in arms:
            arm = history.branch(edits, **options)
            arms[key] = arm
            scores[arm.run.id] = assay(arm.run.cases[0], arm.run.rows[0])
        return arms[key]

    base = run({})
    sham = run(dict.fromkeys(sites, 1))
    issues = sham.mismatches(base, check_intervention=False)
    origin = scores[base.run.id]
    if scores[sham.run.id] != origin:
        issues.append("assay")

    def effect(arm):
        score = scores[arm.run.id]
        if issues or score is None or origin is None or any(v != "changed" for v in arm.exposure.values()):
            return None
        return score - origin

    # Choose peers entirely from the unedited observation. Never substitute
    # a weak match for a missing one or use another focal site as a control.
    rng = Random(seed)
    candidates = {k: _candidates(base.at(k.layer), k, sites, norm_tol, weight_tol, rng) for k in sites}
    singles = {k: run({k: scales[k]}) for k in sites}
    joint = run(scales)
    without = {k: run({s: scales[s] for s in sites if k != s}) for k in sites}
    controls = {}
    details = []
    total = effect(joint)
    for k in sites:
        matches = []
        for peer, record in candidates[k]:
            record["selected"] = record["eligible"] and len(matches) < peers
            if record["selected"]:
                arm = run({peer: scales[k]})
                record.update(run=arm.run.id, effect=effect(arm))
                matches.append(arm)
        controls[k] = matches
        rest = effect(without[k])
        details.append(
            dict(
                site=asdict(k),
                scale=scales[k],
                single=singles[k].run.id,
                effect=effect(singles[k]),
                without=without[k].run.id,
                conditional_effect=None if total is None or rest is None else total - rest,
                missing_peers=peers - len(matches),
                candidates=[r for _, r in candidates[k]],
            )
        )
    effects = [row["effect"] for row in details]
    contrast = None
    if len(sites) > 1 and total is not None and None not in effects:
        contrast = total - sum(effects)
    report = dict(
        base=base.run.id,
        sham=sham.run.id,
        sham_mismatches=issues,
        scores=scores,
        unit=assay.unit,
        better=assay.better,
        sites=details,
        joint=joint.run.id,
        joint_effect=total,
        nonadditivity=contrast,
        interaction=contrast if len(sites) == 2 else None,
    )
    complete = (
        not issues
        and all(v is not None for v in scores.values())
        and all(effect(arm) is not None for arm in arms.values() if arm is not sham)
        and not any(r["missing_peers"] for r in details)
    )
    report["status"] = "observational" if complete else "inconclusive"
    session = history._runner.session
    identity = session._log(
        kind="response",
        status=report["status"],
        subject=dict(operation="component comparison", assay=assay.name, version=assay.version),
        conditions=dict(split=base.run.split, position=base.position, mode=base.mode, code=digest(__file__)),
        intervention=joint.run.intervention,
        parents=list(scores),
        controls=dict(peers=peers, norm_tolerance=norm_tol, weight_tolerance=weight_tol, seed=seed),
        result=report,
        limitations=["One case. Peer effects describe specificity only for the observed matches."],
    )
    session.commons.save()
    return Comparison(identity, base, sham, singles, joint, without, controls, report)
