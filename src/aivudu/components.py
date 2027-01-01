"""Addressable Qwen4 writes and independent continuations of a shared prefix.

Use Runner.history. Each edit applies at one supplied token. Observations
at later positions follow the same supplied input, never another arm's generated text.
"""

import hashlib
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from copy import copy, deepcopy
from dataclasses import asdict, dataclass, field

import numpy as np

from . import component_memory as banks_api
from .component_memory import convolution as convolution
from .component_memory import state as state
from .lab import CLOSE, CODE, Run
from .resources import digest, fingerprint
from .schedule import Exposure

_VERSION = fingerprint([CODE, digest(__file__), digest(banks_api.__file__)])


def _layer(layer):
    if type(layer) is not int or not 0 <= layer < 40:
        raise ValueError("Qwen4 layer must be an integer from 0 through 39")
    return layer


def _heads(layer):
    # Gated output lanes in this llama.cpp graph, before the output projection.
    return 16 if layer % 4 == 3 else 32


@dataclass(frozen=True, order=True)
class Component:
    layer: int
    kind: str
    index: int

    def __post_init__(self):
        counts = {"head": _heads(_layer(self.layer)), "expert": 256, "shared": 1, "route": 1}
        if type(self.index) is not int or not 0 <= self.index < counts.get(self.kind, 0):
            raise ValueError(f"invalid component {self}")


def expert(layer, index):
    """A routed expert by layer-local model ID, independent of routing rank."""
    return Component(layer, "expert", index)


def head(layer, index):
    """A full-attention query head or a recurrent value head in runtime order."""
    return Component(layer, "head", index)


def route(layer):
    """The complete ordered top-eight expert selection at this layer."""
    return Component(layer, "route", 0)


def shared(layer):
    """The layer's gated shared expert."""
    return Component(layer, "shared", 0)


@dataclass(frozen=True)
class Donor:
    """An immutable copy of a complete pre-edit contribution. Obtain via Branch.donor."""

    source: str
    position: int
    site: Component | banks_api.Memory
    data: bytes = field(repr=False)

    @property
    def vector(self):
        return np.frombuffer(self.data, dtype="<f4")

    def identity(self):
        return dict(
            source=self.source,
            position=self.position,
            site=asdict(self.site),
            sha256=hashlib.sha256(self.data).hexdigest(),
        )


@dataclass(frozen=True)
class Write:
    """A component observed in this branch, just before and after its own edit."""

    site: Component
    slot: int
    weight: float | None
    scale: float | None  # None for replacement
    norm: float
    after: float
    delta: float
    vector: np.ndarray | None = None  # before its own edit, only when requested


@dataclass(frozen=True)
class Layer:
    position: int
    layer: int
    writes: dict[Component, Write]
    original_route: tuple = ()
    recipient_weights: tuple = ()

    def routing_bytes(self, weights):
        if weights not in ("recipient", "donor"):
            raise ValueError("weights must be recipient or donor")
        values = list(self.route)
        if weights == "donor":
            values.extend(self.writes[expert(self.layer, k)].weight for k in self.route)
        return np.asarray(values, dtype="<f4").tobytes()

    def ranked(self, kind):
        """Active writes of one kind by decreasing pre-edit L2 norm, then model ID."""
        if kind not in ("expert", "head", "shared"):
            raise ValueError("expected expert, head or shared")
        return sorted(
            (w for w in self.writes.values() if w.site.kind == kind), key=lambda w: (-w.norm, w.site.index)
        )

    @property
    def route(self):
        """Actual expert IDs, in routing order."""
        return tuple(site.index for site in self.writes if site.kind == "expert")


@dataclass(frozen=True)
class Branch:
    """One execution. run.reused concerns completed results, not prefix reuse."""

    run: Run
    parent: str
    position: int
    mode: str
    reused_tokens: int
    observations: dict[tuple[int, int], Layer]
    exposure: dict[Component, str]
    best: int
    logp: dict[int, float]
    events: dict[tuple[int, Component], str] = field(default_factory=dict)
    memory: dict[banks_api.Memory, banks_api.MemoryRead] = field(default_factory=dict)

    @property
    def timeline(self):
        """Selected next-token log probabilities by offset from the history boundary."""
        return self.run.rows[0].get("timeline", [])

    def route_donor(self, layer, *, weights, position=None):
        """Use the observed IDs, optionally including their normalized weights."""
        pos = self.position if position is None else position
        data = self.at(layer, position=pos).routing_bytes(weights)
        return Donor(self.run.id, pos, route(layer), data)

    def donor(self, site, *, position=None):
        """Take this site's write before its own edit, including its original gate or weight."""
        pos = self.position if position is None else position
        if isinstance(site, banks_api.Memory):
            if site not in self.memory or pos != self.position:
                raise ValueError("memory donor must be observed at the history boundary")
            return Donor(self.run.id, pos, site, self.memory[site].before.astype("<f4", copy=False).tobytes())
        if not isinstance(site, Component) or type(pos) is not int:
            raise ValueError("donor needs a component and an integer position")
        layer = self.observations.get((pos, site.layer))
        write = layer.writes.get(site) if layer else None
        if write is None or write.vector is None:
            raise ValueError("donor needs an observed, active site captured with vectors=True")
        return Donor(self.run.id, pos, site, write.vector.astype("<f4", copy=False).tobytes())

    def at(self, layer, *, position=None):
        return self.observations[self.position if position is None else position, layer]

    def mismatches(self, reference, *, check_intervention=True):
        """Audit fresh vs restored execution, including vectors when requested on both.

        Return a list of discrepancies. An empty list only covers the outputs observed.
        """
        if self.parent != reference.parent or self.observations.keys() != reference.observations.keys():
            raise ValueError("audit the same history and observed positions")
        if self.logp.keys() != reference.logp.keys():
            raise ValueError("audit the same token scores")
        if self.memory.keys() != reference.memory.keys():
            raise ValueError("audit the same memory observations")
        issues = []
        for site, x in self.memory.items():
            y = reference.memory[site]
            for name in ("before", "applied", "end"):
                a, b = getattr(x, name), getattr(y, name)
                if b is not None and np.linalg.norm(a - b) > max(1e-6, 1e-5 * np.linalg.norm(b)):
                    issues.append(f"{name} {site}")
        if check_intervention and self.run.intervention != reference.run.intervention:
            issues.append("intervention or exposure")
        if len(self.timeline) != len(reference.timeline):
            raise ValueError("audit the same logit observation plan")
        for i, (row, ref) in enumerate(zip(self.timeline, reference.timeline, strict=True)):
            if any(abs(p - ref[t]) > 1e-4 for t, p in row.items()):
                issues.append(f"timeline {i}")
        if self.best != reference.best:
            issues.append("best token")
        for t, p in self.logp.items():
            if abs(p - reference.logp[t]) > 1e-4:
                issues.append(f"logp {t}")
        for key in ("tokens", "stopped"):
            if self.run.rows[0].get(key) != reference.run.rows[0].get(key):
                issues.append(key)
        for key, layer in self.observations.items():
            other = reference.observations[key]
            if layer.route != other.route or layer.original_route != other.original_route:
                issues.append(f"route {key}")
            for site in sorted(layer.writes.keys() & other.writes.keys()):
                a, b = layer.writes[site], other.writes[site]
                if (a.vector is None) != (b.vector is None):
                    raise ValueError("audit both with or without vectors")
                if any(
                    abs(x - y) > max(1e-6, 1e-5 * abs(y))
                    for x, y in ((a.norm, b.norm), (a.after, b.after), (a.weight or 0, b.weight or 0))
                ) or (
                    a.vector is not None and np.linalg.norm(a.vector - b.vector) > max(1e-6, 1e-5 * b.norm)
                ):
                    issues.append(f"write {key} {site.kind} {site.index}")
        return issues

    def differences(self, base):
        """Compare aligned observations only. A missing expert has no paired norm."""
        if self.parent != base.parent:
            raise ValueError("compare branches of the same history")
        if self.run.timeline != base.run.timeline or self.run.prefill_cut != base.run.prefill_cut:
            raise ValueError("compare interventions with the same batching")
        if self.observations.keys() != base.observations.keys() or self.memory.keys() != base.memory.keys():
            raise ValueError("compare the same component observations")
        changes = {}
        for key in self.observations:
            old, new = base.observations[key], self.observations[key]
            changes[key] = dict(
                added=sorted(set(new.route) - set(old.route)),
                removed=sorted(set(old.route) - set(new.route)),
                weight_delta={
                    k: new.writes[k].weight - old.writes[k].weight
                    for k in new.writes.keys() & old.writes.keys()
                    if k.kind == "expert"
                },
                norm_delta={
                    k: new.writes[k].after - old.writes[k].after
                    for k in new.writes.keys() & old.writes.keys()
                },
            )
        return changes


def _observe(rows, pos, layer, edits, vectors):
    """Decode and audit one actual node group, including the routed sum."""

    def read(kind, size):
        key = f"{pos}.{layer}.{kind}"
        x = rows.get(key)
        if x is None or x.shape != (size,) or not np.isfinite(x).all():
            raise RuntimeError(f"missing or invalid component row {key}")
        return x

    ids, weights = read("ids", 8), read("weight", 8)

    def validate_route(choices, gates):
        if (
            (choices != np.floor(choices)).any()
            or min(choices) < 0
            or max(choices) >= 256
            or len(set(choices)) != 8
        ):
            raise RuntimeError("invalid expert IDs")
        if min(gates) < 0 or abs(float(gates.sum()) - 1) > 1e-4:
            raise RuntimeError("invalid router weights")

    validate_route(ids, weights)
    writes = {}

    def record(site, slot, row, weight=None):
        action = edits.get(site, 1.0)
        if isinstance(action, Donor):
            scale, changed = None, action.vector
        else:
            scale, changed = action, row * np.float32(action)
        writes[site] = Write(
            site,
            slot,
            weight,
            scale,
            float(np.linalg.norm(row)),
            float(np.linalg.norm(changed)),
            float(np.linalg.norm(changed - row)),
            row if vectors else None,
        )
        return changed

    for j, row in enumerate(read("head", 4096).reshape(_heads(layer), -1)):
        record(head(layer, j), j, row)
    record(shared(layer), 0, read("shared", 2048))
    total = np.zeros(2048, dtype=np.float32)
    for j, row in enumerate(read("expert", 8 * 2048).reshape(8, -1)):
        total += record(expert(layer, int(ids[j])), j, row, float(weights[j]))
    if not np.allclose(total, read("sum", 2048), atol=1e-6, rtol=1e-5):
        raise RuntimeError("weighted experts do not reconstruct the routed sum")
    action = edits.get(route(layer))
    original = read("original_ids", 8) if action else ids
    recipient = read("recipient_weights", 8) if action and len(action.data) == 64 else weights
    if action:
        validate_route(original, recipient)
    result = Layer(pos, layer, writes, tuple(map(int, original)), tuple(map(float, recipient)))
    if action and action.data != result.routing_bytes("donor" if len(action.data) == 64 else "recipient"):
        raise RuntimeError("routing transplant did not land")
    return result


def _plan(position, length, scales, watch, later, events=None):
    plan = {(position, _layer(layer)): {} for layer in watch}
    for pos, layers in later.items():
        if type(pos) is not int or not position < pos < length:
            raise ValueError("later positions must follow the edit within supplied tokens")
        for layer in layers:
            plan[pos, _layer(layer)] = {}
    if events is not None and not isinstance(events, Mapping):
        raise ValueError("events must map supplied positions to edits")
    for pos, actions in [(position, scales), *(events or {}).items()]:
        if type(pos) is not int or not position <= pos < length or not isinstance(actions, Mapping):
            raise ValueError("edit events must be within the supplied suffix")
        for site, action in actions.items():
            if not isinstance(site, Component):
                raise ValueError("use a Component as the edit address")
            changes = plan.setdefault((pos, site.layer), {})
            if site in changes:
                raise ValueError("overlapping edits at one component and token")
            if site.kind == "route" and not isinstance(action, Donor):
                raise ValueError("a route requires a routing donor")
            if isinstance(action, Donor):
                if action.site != site:
                    raise ValueError("donor must address the same component")
                changes[site] = action
            elif isinstance(action, bool) or not isinstance(action, int | float) or not 0 <= action <= 1:
                raise ValueError("use a donor or a scale in [0, 1]")
            else:
                changes[site] = float(action)
    if any(layer == 39 and pos != length - 1 for pos, layer in plan):
        raise ValueError("layer 39 requires the last supplied token")
    if len(plan) > 256:
        raise ValueError("at most 256 layer-position observations per branch")
    return plan


def _status(write):
    if write is None:
        return "unrouted"
    if write.scale is None:
        return "replaced" if write.delta else "identical"
    if write.scale == 1:
        return "identity"
    return "changed" if write.delta else "zero dose"


class History:
    """A single live parent. Run any number of independent, greedy branches inside its scope."""

    def __init__(self, runner, case, ids, boundary, position, request):
        self._runner, self._case = copy(runner), case
        self._ids, self._boundary = tuple(ids), boundary
        self._request, self._position = request, position
        self._open = False
        self._alignment_id = None

    @property
    def id(self):
        return self._id

    @property
    def snapshot_bytes(self):
        return self._snapshot_bytes

    @property
    def position(self):
        return self._position

    def compare(
        self,
        scales,
        assay,
        *,
        peers=1,
        norm_tolerance=0.25,
        weight_tolerance=0.25,
        seed=0,
        watch=(),
        later=None,
        tokens=(),
        generate=False,
        vectors=False,
        mode="restore",
    ):
        """Run baseline, sham, singles, joint, leave-one-out and matched peer arms.

        Tolerances bound fractional errors relative to the unedited target write.
        Returns a Comparison with branch objects and an observational assay report.
        """
        from .component_study import compare

        return compare(
            self,
            scales,
            assay,
            peers,
            norm_tolerance,
            weight_tolerance,
            seed,
            watch=watch,
            later=later,
            tokens=tokens,
            generate=generate,
            vectors=vectors,
            mode=mode,
        )

    def _validate_donor(self, donor, mode):
        """Bind the bytes to a particular recorded observation before paying for inference."""
        commons = self._runner.commons
        source = commons.records.get(donor.source)
        if type(donor.position) is not int or source is None or source.target != asdict(commons.target):
            raise ValueError("donor must be in this commons under the same target")
        request = source.request or {}
        if request.get("operation") != "branch" or any(
            request.get(k) != self._request[k] for k in ("code", "adapters", "length", "reasoning")
        ):
            raise ValueError("incompatible donor execution settings")
        if (request["mode"] == "full") != (mode == "full"):
            raise ValueError("donor and recipient must use the same prefill convention")
        if source.conditions["split"] == "verification" and self._request["split"] != "verification":
            raise ValueError("verification donors cannot feed discovery")
        if type(donor.data) is not bytes:
            raise ValueError("invalid donor bytes")
        if isinstance(donor.site, banks_api.Memory):
            ident = donor.identity()
            if (
                donor.position != request["position"]
                or len(donor.data) != donor.site.width * 4
                or not any(
                    m["site"] == ident["site"] and m["sha256"] == ident["sha256"]
                    for m in source.result.get("memory", [])
                )
            ):
                raise ValueError("memory donor does not match the recorded pre-update bank")
            return
        if donor.site.kind == "route":
            for row in source.result["observations"]:
                if (row["position"], row["layer"]) != (donor.position, donor.site.layer):
                    continue
                choices = [w for w in row["writes"] if w["site"]["kind"] == "expert"]
                ids = [w["site"]["index"] for w in choices]
                weights = [w["weight"] for w in choices] if len(donor.data) == 64 else []
                if np.asarray(ids + weights, dtype="<f4").tobytes() == donor.data:
                    return
            raise ValueError("route donor does not match the recorded expert selection")
        width = 4096 // _heads(donor.site.layer) if donor.site.kind == "head" else 2048
        if (
            type(donor.data) is not bytes
            or len(donor.data) != width * 4
            or not np.isfinite(donor.vector).all()
        ):
            raise ValueError("invalid donor vector")
        identity = donor.identity()
        for layer in source.result["observations"]:
            if (layer["position"], layer["layer"]) == (donor.position, donor.site.layer):
                for write in layer["writes"]:
                    if write["site"] == identity["site"] and write.get("sha256") == identity["sha256"]:
                        return
        raise ValueError("donor does not match its observed source vector")

    def branch(
        self,
        scales=None,
        *,
        events=None,
        states=(),
        transplant=None,
        retention=None,
        timeline=False,
        watch=(),
        later=None,
        tokens=(),
        generate=False,
        vectors=False,
        mode="restore",
    ):
        """Scale or replace writes, then recompute all downstream activity.

        scales maps sites to multipliers or Donors at the history position.
        events maps absolute supplied positions at or after it to further edit maps.

        watch adds layers at the edit position. later maps absolute supplied token
        positions to layers. tokens selects next-token log probabilities at the end.
        generate=True additionally returns up to Runner.limit greedy tokens.
        mode is 'restore', 'split' (fresh prefill up to position), or 'full' (unsplit).
        """
        if not self._open:
            raise RuntimeError("history is closed")
        if mode not in ("restore", "split", "full"):
            raise ValueError("mode must be restore, split or full")
        if mode == "restore" and self.position and not self.snapshot_bytes:
            raise ValueError("no snapshot, choose split or full")
        if scales is not None and not isinstance(scales, Mapping):
            raise ValueError("scales must be a mapping from components to multipliers")
        plan = _plan(self.position, len(self._ids), scales or {}, watch, later or {}, events)
        edits = {(pos, k): v for (pos, _), row in plan.items() for k, v in row.items()}
        if transplant is not None and not isinstance(transplant, Mapping):
            raise ValueError("transplant must map memory addresses to donors")
        transplant = dict(transplant or {})
        if retention is not None and not isinstance(retention, Mapping):
            raise ValueError("retention must map recurrent matrices to factors")
        retention = dict(retention or {})
        for site, factor in retention.items():
            if (
                not isinstance(site, banks_api.Memory)
                or site.bank != "state"
                or site.width != 16384
                or site in transplant
            ):
                raise ValueError("retention requires disjoint recurrent matrices")
            if type(factor) not in (int, float) or not 0 <= factor <= 1:
                raise ValueError("retention must be finite and in [0,1]")
            retention[site] = float(factor)
        memory_edits = transplant.keys() | retention.keys()
        sites = banks_api.masks(states, memory_edits, mode)
        if any(not isinstance(v, Donor) or k != v.site for k, v in transplant.items()):
            raise ValueError("memory donor and recipient addresses must match")
        parents = [self.id]
        if self._alignment_id:
            parents.append(self._alignment_id)
        for action in (*edits.values(), *transplant.values()):
            if isinstance(action, Donor):
                self._validate_donor(action, mode)
                if action.source not in parents:
                    parents.append(action.source)
        tokens = list(tokens)
        if any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError("expected nonnegative token IDs")
        if timeline and (
            not tokens
            or len(tokens) > 256
            or len(self._ids) - (0 if mode == "full" else self.position) > 2048
        ):
            raise ValueError("timeline needs 1–256 token IDs and at most 2048 decoded input positions")
        runner = self._runner
        limit = runner.limit if generate else 0
        runner._fits(self._case, len(self._ids) + limit)

        def call():
            args = (self._ids, self.position, mode, plan, limit)
            if not sites and not timeline:
                return runner.lab._branch(*args)
            banks = [
                (
                    k.layer,
                    k.bank == "conv",
                    k.start,
                    transplant[k].data if k in transplant else retention.get(k, b""),
                )
                for k in sites
            ]
            return runner.lab._branch(*args, memory=banks, timeline=tokens if timeline else ())

        (raw, row), cost = runner.session.measure("branch", call)
        layers = {k: _observe(raw, *k, changes, vectors) for k, changes in plan.items()}
        reads, mem_summary, banks = banks_api.observe(raw, sites, transplant, retention)
        logits = raw["logits"].astype(float)
        if not np.isfinite(logits).all() or any(t >= len(logits) for t in tokens):
            raise ValueError("invalid logits or out-of-vocabulary token")
        best = int(logits.argmax())
        normalizer = logits[best] + np.log(np.exp(logits - logits[best]).sum())
        logp = {t: float(logits[t] - normalizer) for t in tokens}
        if generate and runner.reasoning != "off" and not runner._thought(self._case):
            row["thinking"], _, row["text"] = row["text"].partition(CLOSE)
        if not generate:
            row = {}
        row.update(id=self._case["id"], best=best, next_logp=logp)
        if timeline:
            trace = raw["timeline"].reshape(len(self._ids) - self.position, len(tokens))
            if not np.isfinite(trace).all() or any(
                abs(trace[-1, j] - logp[t]) > 1e-4 for j, t in enumerate(tokens)
            ):
                raise RuntimeError("invalid timeline scores")
            row["timeline"] = [dict(zip(tokens, map(float, scores), strict=True)) for scores in trace]
        status = {(p, k): _status(layers[p, k.layer].writes.get(k)) for p, k in edits}
        changed = []
        for (pos, site), action in sorted(edits.items()):
            if site.kind == "route":
                x = layers[pos, site.layer]
                actual = tuple(x.writes[expert(site.layer, i)].weight for i in x.route)
                status[pos, site] = (
                    "rerouted"
                    if x.original_route != x.route or actual != x.recipient_weights
                    else "identical"
                )
            detail = dict(donor=action.identity()) if isinstance(action, Donor) else dict(scale=action)
            if site.kind == "route":
                detail["weights"] = "donor" if len(action.data) == 64 else "recipient"
            changed.append(dict(**asdict(site), position=pos, status=status[pos, site], **detail))
        reused = self.position if mode == "restore" else 0
        request = dict(
            self._request,
            operation="branch",
            parent=self.id,
            mode=mode,
            tokens=tokens,
            watch=sorted(plan),
            limit=limit,
            states=[asdict(k) for k in sites],
            timeline=timeline,
            intervention=dict(
                scales=changed,
                adapters=self._request["adapters"],
                transplants=[
                    dict(site=asdict(k), donor=transplant[k].identity(), delta=reads[k].delta)
                    for k in sorted(transplant)
                ],
            )
            if edits or transplant or retention or self._request["adapters"]
            else None,
        )
        if retention:
            request["intervention"]["retention"] = [
                dict(site=asdict(k), factor=retention[k], delta=reads[k].delta) for k in sorted(retention)
            ]
        summary = [
            dict(
                position=x.position,
                layer=x.layer,
                original_route=x.original_route,
                recipient_weights=x.recipient_weights,
                writes=[
                    dict(
                        site=asdict(w.site),
                        slot=w.slot,
                        weight=w.weight,
                        scale=w.scale,
                        norm=w.norm,
                        after=w.after,
                        delta=w.delta,
                        **({"sha256": hashlib.sha256(w.vector).hexdigest()} if vectors else {}),
                    )
                    for w in x.writes.values()
                ],
            )
            for x in layers.values()
        ]
        identity = runner._log(
            request,
            cost,
            1,
            dict(row=row, observations=summary, reused_tokens=reused, memory=mem_summary, banks=banks),
            parents=parents,
        )
        seen = [
            Exposure(
                int(pos < self._boundary and status.get((pos, k)) != "unrouted"),
                int(pos >= self._boundary and status.get((pos, k)) != "unrouted"),
                self._boundary,
                len(self._ids) - self._boundary + max(0, len(row.get("tokens", ())) - 1),
                0,
                status.get((pos, k)) != "unrouted",
            )
            for pos, k in [*sorted(edits), *((self.position, k) for k in sorted(memory_edits))]
        ]
        run = Run(
            id=identity,
            cases=[deepcopy(self._case)],
            rows=[row],
            exposures=[seen],
            intervention=deepcopy(request["intervention"]),
            split=request["split"],
            reused=False,
            prefill_cut=self.position if mode != "full" and self.position else None,
            component_taps=tuple(sorted(plan)),
            memory_taps=sites,
            timeline=timeline,
        )
        initial = {k: value for (pos, k), value in status.items() if pos == self.position}
        return Branch(run, self.id, self.position, mode, reused, layers, initial, best, logp, status, reads)


@contextmanager
def history(runner, case, before, adapters, split, max_bytes):
    if runner.sampling or "continuations" in case:
        raise ValueError("history requires a greedy generation case")
    if type(max_bytes) is not int or not 0 <= max_bytes < 2**63:
        raise ValueError("invalid snapshot byte cap")
    runner._check([case])
    case = deepcopy(case)
    ids, boundary = runner.prompt(case)
    runner._fits(case, len(ids))
    positions = before.positions(boundary, len(ids))
    if len(positions) != 1:
        raise ValueError("choose exactly one supplied token")
    pos = positions[0]
    adapters = list(adapters)
    request = dict(
        operation="history",
        code=_VERSION,
        case=case["id"],
        reasoning=runner.reasoning,
        inputs=fingerprint(ids),
        boundary=boundary,
        position=pos,
        adapters=[digest(p) for p in adapters],
        split=split,
        length=runner.length,
        slots=1,
    )
    parent = History(runner, case, ids, boundary, pos, request)
    with ExitStack() as stack:

        def prepare():
            runner.lab.context(slots=1, length=runner.length, adapter=adapters, hooked=True)
            runner.lab.want([])
            runner.lab.steer([])
            return stack.enter_context(runner.lab._prefix(ids[:pos] if max_bytes else [], max_bytes))

        parent._snapshot_bytes, cost = runner.session.measure("prefix", prepare)
        parent._id = runner._log(request, cost, 1, dict(snapshot_bytes=parent.snapshot_bytes))
        parent._open = True
        try:
            yield parent
        finally:
            parent._open = False
