"""Keep and reuse evidence about one checkpoint, and track which parts of it are in use."""

import hashlib
import json
import math
import tempfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from .latch import Register, compile_latch
from .resource_discovery import screen_layer
from .subspaces import Subspace

SCHEMA = 1
LEVELS = ("topological", "observational", "causal")
CONFLICTS = ("overlap", "interference", "incompatible")
KINDS = (
    "baseline",
    "association",
    "resource",
    "intervention",
    "response",
    "dynamics",
    "relationship",
    "synthesis",
    "verification",
    "allocation",
)
ROLES = ("observed", "protected", "candidate")
STATUSES = ("observational", "predicted", "causal", "constraint", "failed", "inconclusive")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Target:
    checkpoint: str
    quantization: str
    runtime: str
    measurement: str

    def __post_init__(self):
        if not all(asdict(self).values()):
            raise ValueError("incomplete target identity")


@dataclass
class Resource:
    id: str
    kind: str
    location: dict
    dimension: int
    precision: str
    mechanisms: list
    adapter: str = "native"
    metrics: dict = field(default_factory=dict)
    evidence: list = field(default_factory=list)
    limitations: list = field(default_factory=list)
    artifact: str | None = None

    @property
    def register(self):
        if self.kind != "register":
            raise TypeError("expected a recurrent coordinate")
        return Register(**self.location)


@dataclass(frozen=True)
class Relation:
    source: str
    target: str
    kind: str
    adapter: str
    metrics: dict
    evidence: list
    latency: int | None = None


@dataclass(frozen=True)
class Evidence:
    """One finding about any subject, scoped to its conditions and intervention type.

    The subject is a caller-defined JSON location. It may name a resource ID. A
    causal status needs both the intervention and at least one control result.
    The target is the identity in force when measured and never changes.
    """

    kind: str
    status: str
    subject: dict
    conditions: dict
    result: dict
    provenance: dict
    intervention: dict | None = None
    controls: dict = field(default_factory=dict)
    uncertainty: dict = field(default_factory=dict)
    cost: dict = field(default_factory=dict)
    limitations: list = field(default_factory=list)
    parents: list = field(default_factory=list)
    request: dict | None = None
    target: dict | None = None
    artifact: str | None = None

    def __post_init__(self):
        if self.kind not in KINDS or self.status not in STATUSES:
            raise ValueError("unknown evidence kind or status")
        if not self.subject or not self.conditions or not self.provenance:
            raise ValueError("evidence needs a subject, conditions and provenance")
        if self.status == "causal" and not self.intervention:
            raise ValueError("a causal claim needs an intervention")
        if self.status == "causal" and not self.controls:
            raise ValueError("a causal claim needs a control")


@dataclass(frozen=True)
class RegisterRequirements:
    min_retention: int = 64
    min_fraction: float = 0.95
    max_interference: float | None = None  # native coordinate step RMS
    max_occupancy: float | None = None
    min_key_isolation: float = 0
    min_value_isolation: float = 0
    reachable: str | None = None
    max_latency_tokens: int = 0
    evidence: str = "topological"
    mechanism: str = "qwen4-lora"
    max_rank: int = 4
    separate_layers: bool = False
    max_measured_loss: float | None = None
    adapter: str = "native"

    def __post_init__(self):
        bounds = (
            self.max_interference,
            self.max_occupancy,
            self.min_key_isolation,
            self.min_value_isolation,
            self.max_measured_loss,
        )
        if (
            self.evidence not in LEVELS
            or self.min_retention < 1
            or not 0 < self.min_fraction <= 1
            or self.max_latency_tokens < 0
            or self.max_rank < 1
            or any(x is not None and (not math.isfinite(x) or x < 0) for x in bounds)
        ):
            raise ValueError("invalid allocation requirements")


@dataclass(frozen=True)
class Allocation:
    resource: Register | None
    chosen: str | None
    status: str
    feasible: list
    rejected: list
    requirements: dict
    scope: str
    adapter: str | None = None
    report: str | None = None

    def compile(self, kernel, inputs, events, **options):
        if self.resource is None:
            raise ValueError("cannot synthesize an infeasible allocation")
        return compile_latch(self.resource, kernel, inputs, events, **options)


def projections(reg):
    return [f"blk.{reg.layer}.{name}.weight" for name in ("attn_qkv_gate", "ssm_beta_alpha", "ssm_out")]


def overlap(a: Register, b: Register):
    """Structural risks only. Q/K projections are shared across pairs of value heads."""
    if a.layer != b.layer:
        return []
    risks = ["shared_projections"]
    if a.head == b.head:
        risks.append("shared_head")
        if a.value == b.value:
            risks.append("shared_value")
    if a.address == b.address:
        risks.append("shared_qk_address")
    if a == b:
        risks.append("occupied_coordinate")
    return risks


@dataclass(frozen=True)
class Cost:
    """Caller-supplied pass estimates. Cost is compared only for the same verification protocol."""

    construction: int
    verification: int

    def __post_init__(self):
        if min(self.construction, self.verification) < 0:
            raise ValueError("negative pass estimate")

    @property
    def total(self):
        return self.construction + self.verification


class ResourceMap:
    def __init__(self, target: Target, directory):
        self.target = target
        self.directory = Path(directory)
        self.nodes = {}
        self.edges = []
        self.installations = {}
        self.records = {}
        self.scope = fingerprint(asdict(target))

    def add(
        self,
        kind,
        location,
        *,
        dimension=1,
        precision="FP32",
        mechanisms=(),
        adapter="native",
        metrics=None,
        evidence=(),
        limitations=(),
        arrays=None,
    ):
        identity = fingerprint([self.scope, kind, location, adapter])
        if identity in self.nodes:
            raise ValueError("resource already exists; record new evidence separately")
        ref = self._store(arrays)
        self.nodes[identity] = Resource(
            identity,
            kind,
            location,
            dimension,
            precision,
            list(mechanisms),
            adapter,
            metrics or {},
            list(evidence),
            list(limitations),
            ref,
        )
        return identity

    def _store(self, arrays):
        if not arrays:
            return None
        if any(np.asarray(v).dtype.hasobject for v in arrays.values()):
            raise ValueError("numerical artifacts cannot contain objects")
        self.directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".npz", delete=False) as tmp:
            np.savez_compressed(tmp, **arrays)
        ref = digest(tmp.name)
        Path(tmp.name).replace(self.directory / (ref + ".npz"))
        return ref

    def log(self, record: Evidence, *, arrays=None):
        """Append a finding. Frozen verification results cannot support later discovery."""
        for k in record.parents:
            if self.records[k].conditions.get("split") == "verification" and (
                record.conditions.get("split") != "verification"
            ):
                raise ValueError("verification evidence cannot feed discovery")
        record = replace(
            record,
            target=record.target or asdict(self.target),
            artifact=self._store(arrays) or record.artifact,
        )
        # Match what a reload returns, so identities do not depend on tuples or integer keys.
        record = Evidence(**json.loads(json.dumps(asdict(record), allow_nan=False)))
        identity = fingerprint(asdict(record))
        self.records[identity] = record
        return identity

    def find(self, *, kind=None, status=None, split=None, subject=None):
        """Matching (id, record) pairs in insertion order. Subject matches on the supplied keys."""
        return [
            (k, r)
            for k, r in self.records.items()
            if (kind is None or r.kind == kind)
            and (status is None or r.status == status)
            and (split is None or r.conditions.get("split") == split)
            and all(r.subject.get(a) == b for a, b in (subject or {}).items())
        ]

    def reuse(self, request):
        """Latest record of this exact request under the current identity. Not a generalization claim."""
        wanted, here = fingerprint(request), asdict(self.target)
        for k, r in reversed(self.records.items()):
            if r.request is not None and r.target == here and fingerprint(r.request) == wanted:
                return k
        return None

    def costs(self):
        """Sum recorded expenditure by activity, including failed and inconclusive work."""
        total = {}
        for r in self.records.values():
            if r.cost:
                row = total.setdefault(r.cost["activity"], dict(records=0, passes=0, tokens=0, seconds=0))
                row["records"] += 1
                for k in ("passes", "tokens", "seconds"):
                    row[k] += r.cost.get(k, 0)
        return total

    def applicability(self, target, identity=None):
        """Whether history applies to a current setup. A changed tool or runtime asks for revalidation."""
        origin = self.records[identity].target if identity else asdict(self.target)
        differs = [k for k, v in asdict(target).items() if origin[k] != v]
        if not differs:
            return dict(status="current", differs=[])
        model = {"checkpoint", "quantization"} & set(differs)
        return dict(status="different_model" if model else "revalidate", differs=differs)

    def include(self, other, identity):
        """Copy a historical finding with its original identity. Its parents must already be present."""
        record = other.records[identity]
        if any(p not in self.records for p in record.parents):
            raise KeyError("missing parent evidence")
        if record.artifact:
            with other.record_arrays(identity) as data:
                self._store(dict(data))
        self.records[identity] = record
        return identity

    def record_arrays(self, identity):
        return self._open(self.records[identity].artifact)

    def arrays(self, identity):
        return self._open(self.nodes[identity].artifact)

    def _open(self, ref):
        if not ref:
            raise ValueError("no numerical evidence")
        path = self.directory / (ref + ".npz")
        if digest(path) != ref:
            raise ValueError("numerical artifact changed")
        return np.load(path, allow_pickle=False)

    def add_subspace(self, space, *, role, name, evidence, adapter="native", metrics=None, limitations=()):
        """Register a basis at one side of a projection. Its role describes use, not verified safety."""
        if role not in ROLES or not evidence:
            raise ValueError("a subspace needs a known role and supporting evidence")
        return self.add(
            "subspace",
            dict(site=space.location, name=name),
            dimension=space.dimension,
            adapter=adapter,
            metrics=dict(
                role=role,
                rank=space.rank,
                effective_rank=space.effective_rank,
                samples=space.samples,
                discarded=space.discarded,
                **(metrics or {}),
            ),
            evidence=evidence,
            limitations=["Covers the observed inputs of one projection only.", *limitations],
            arrays=dict(basis=space.basis, singular=space.singular),
        )

    def subspace(self, identity):
        node = self.nodes[identity]
        if node.kind != "subspace":
            raise TypeError("expected an activation subspace")
        with self.arrays(identity) as d:
            basis, singular = d["basis"], d["singular"]
        m = node.metrics
        return Subspace(node.location["site"], basis, singular, m["samples"], m["discarded"])

    def _claim(self, name, state, spaces, adapter, **result):
        return self.log(
            Evidence(
                kind="allocation",
                status={"allocated": "constraint", "failed": "failed"}.get(state, "predicted"),
                subject=dict(allocation=name),
                conditions=dict(adapter=adapter),
                result=dict(state=state, spaces=list(spaces), sequence=len(self.records), **result),
                provenance=dict(source="capacity ledger"),
            )
        )

    def allocations(self, *, adapter=None):
        """Latest state of each claim. Verified claims need revalidation under a different adapter."""
        claims = {}
        for _, r in self.find(kind="allocation"):
            claims[r.subject["allocation"]] = dict(r.result, adapter=r.conditions["adapter"])
        for c in claims.values():
            if adapter is not None and c["state"] == "allocated" and c["adapter"] != adapter:
                c["state"] = "revalidate"
        return claims

    def reserve(self, name, spaces, *, adapter):
        """Provisional claim for a construction in progress. It does not consume capacity by default."""
        if self.allocations().get(name, {}).get("state") in ("provisional", "allocated"):
            raise ValueError("this mechanism already holds a claim")
        if not spaces or any(self.nodes[k].kind != "subspace" for k in spaces):
            raise ValueError("claim at least one registered subspace")
        return self._claim(name, "provisional", spaces, adapter)

    def settle(self, name, *, adapter, checks, report):
        """Allocate after verification passes. A failed check frees the claim and keeps the record."""
        claim = self.allocations().get(name)
        if not claim or claim["state"] != "provisional" or not checks or not report:
            raise ValueError("a provisional claim, checks and a report are required")
        state = "allocated" if all(v is True for v in checks.values()) else "failed"
        return self._claim(name, state, claim["spaces"], adapter, checks=checks, report=report)

    def release(self, name, *, reason):
        claim = self.allocations().get(name)
        if not claim or claim["state"] not in ("provisional", "allocated"):
            raise ValueError("no active claim")
        return self._claim(name, "released", claim["spaces"], claim["adapter"], reason=reason)

    def _held(self, site, provisional):
        states = ("allocated", "provisional") if provisional else ("allocated",)
        claimed = {k for c in self.allocations().values() if c["state"] in states for k in c["spaces"]}
        here = [k for k, n in self.nodes.items() if n.kind == "subspace" and n.location["site"] == site]
        return [k for k in here if self.nodes[k].metrics["role"] == "protected"], [
            k for k in here if k in claimed
        ]

    def _join(self, identities, **limits):
        joint = None
        for k in identities:
            joint = self.subspace(k) if joint is None else joint.join(self.subspace(k), **limits)
        return joint

    def occupied(self, site, *, provisional=False, **limits):
        """Joint basis of protected native behavior and verified mechanisms at one site, or None."""
        return self._join(dict.fromkeys(sum(self._held(site, provisional), [])), **limits)

    def capacity(self, site, direction=None, *, adapter=None, provisional=False):
        """Geometric room at a site. Whether it holds enough control leverage needs an experiment."""
        protected, claimed = self._held(site, provisional)
        spaces = [self._join(x) for x in (protected, claimed, dict.fromkeys(protected + claimed))]
        if spaces[2] is None:
            raise ValueError("no subspace is registered here")
        ranks = [s.rank if s else 0 for s in spaces]
        ambient = spaces[2].dimension
        names = dict(zip(("protected_rank", "allocated_rank", "joint_rank"), ranks, strict=True))
        return dict(
            site=site,
            ambient=ambient,
            **names,
            remaining=ambient - ranks[2],
            discarded=spaces[2].discarded,
            retained=None if direction is None else spaces[2].retained(direction),
            claims={k: c["state"] for k, c in self.allocations(adapter=adapter).items()},
        )

    def discover(self, layer, observations, *, provenance, **limits):
        """Rank one candidate per eligible head. Returns IDs in native decay order."""
        result = []
        for reg, metrics, arrays in screen_layer(layer, observations, **limits):
            metrics.update(projections=projections(reg), rank=4, screen_limits=limits)
            result.append(
                self.add(
                    "register",
                    asdict(reg),
                    mechanisms=["qwen4-lora", "diagnostic-patch"],
                    metrics=metrics,
                    arrays=arrays,
                    evidence=[provenance],
                    limitations=["Fixed native drives. Installed retention and safety unknown."],
                )
            )
        return result

    def inspect(self, identity, *, limit=3):
        r = asdict(self.nodes[identity])
        endpoints = r["metrics"].get("native_endpoints", [])
        if len(endpoints) > limit:
            r["metrics"]["native_endpoints"] = endpoints[: max(0, limit)]
            r["omitted_endpoints"] = len(endpoints) - max(0, limit)
        return dict(target=asdict(self.target), resource=r)

    def record(self, source, target, kind, *, adapter, metrics, evidence, latency=None):
        if kind not in (*LEVELS, *CONFLICTS, "dependency", "failed_path"):
            raise ValueError("unknown relation")
        if not evidence or (kind in LEVELS and (latency is None or latency < 0)):
            raise ValueError("missing evidence or pathway latency")
        for node in (source, target):
            if self.nodes[node].adapter not in ("native", adapter):
                raise ValueError("endpoint belongs to a different configuration")
        if kind == "causal" and not metrics.get("matched_pairs", 0) > 0:
            raise ValueError("causal edges require matched interventions")
        edge = Relation(source, target, kind, adapter, metrics, list(evidence), latency)
        self.edges.append(edge)
        return edge

    def discover_paths(self, source, target, *, adapter):
        """Potential same-position route to a later Qwen4 block input only."""
        a, b = self.nodes[source], self.nodes[target]
        if a.kind != "register" or b.kind != "writer":
            raise ValueError("expected register and writer")
        if a.register.layer < b.location["layer"] and not any(
            e.kind == "topological" for e in self.paths(source, target, adapter=adapter)
        ):
            self.record(
                source,
                target,
                "topological",
                adapter=adapter,
                latency=0,
                metrics=dict(
                    via=["GDN read", "ssm_out", "residual and intervening blocks", "writer input"],
                    required=projections(a.register),
                    verified=False,
                ),
                evidence=["Qwen4 recurrent block order"],
            )
        return self.paths(source, target, adapter=adapter)

    def neighbors(self, identity, *, adapter="native"):
        if identity not in self.nodes:
            raise KeyError(identity)
        return [e for e in self.edges if e.adapter == adapter and identity in (e.source, e.target)]

    def paths(self, source, target, *, adapter="native", max_latency_tokens=0):
        return [
            e
            for e in self.neighbors(source, adapter=adapter)
            if e.kind in LEVELS
            and e.source == source
            and e.target == target
            and e.latency <= max_latency_tokens
        ]

    def conflicts(self, identity, *, adapter="native"):
        return [e for e in self.neighbors(identity, adapter=adapter) if e.kind in CONFLICTS]

    def available(self, requirements, existing_allocations=(), *, costs=None, max_passes=None):
        return allocate_register(self, requirements, existing_allocations, costs=costs, max_passes=max_passes)

    def review(self, identity, *, adapter, destination=None, horizon=64):
        """Expose missing observations rather than silently carrying results across adapters."""
        node = self.nodes[identity]
        installed = self.installations.get(adapter, {})
        claims = installed.get("measurements", {}).get(identity, {})
        pending = []
        native = node.metrics.get("predicted_retention", {}).get(str(horizon))
        if not native or not native.get("replay"):
            pending.append("observe_longer_native_sequences")
        if str(horizon) not in claims.get("retention", {}):
            pending.append("measure_installed_retention")
        if not claims.get("preservation"):
            pending.append("compare_existing_behavior")
        kinds = []
        if destination is not None:
            kinds = [e.kind for e in self.paths(identity, destination, adapter=adapter)]
            if "causal" not in kinds:
                pending.append("matched_path_intervention")
        return dict(
            resource=identity,
            adapter=adapter,
            known_adapter=adapter in self.installations,
            horizon=horizon,
            native_estimates=native,
            installed=claims,
            path_evidence=kinds,
            requested_measurements=pending,
        )

    def export(self, directory):
        """Make a self-contained numerical inventory copy. Original trial logs remain external references."""
        import shutil

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        for node in (*self.nodes.values(), *self.records.values()):
            if node.artifact:
                src = self.directory / (node.artifact + ".npz")
                if digest(src) != node.artifact:
                    raise ValueError("numerical artifact changed")
                shutil.copyfile(src, directory / src.name)
        graph = ResourceMap(self.target, directory)
        graph.nodes, graph.edges, graph.installations = self.nodes, self.edges, self.installations
        graph.records = self.records
        graph.save()
        return ResourceMap.load(directory, target=self.target)

    def save(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        body = dict(
            schema=SCHEMA,
            target=asdict(self.target),
            resources=[asdict(x) for x in self.nodes.values()],
            edges=[asdict(e) for e in self.edges],
            installations=self.installations,
        )
        if self.records:  # Absent in earlier inventories, whose content hashes stay valid.
            body["records"] = {k: asdict(r) for k, r in self.records.items()}
        # Normalize numeric JSON keys before sorting for the content hash.
        body = json.loads(json.dumps(body, allow_nan=False))
        path = self.directory / "inventory.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(**body, sha256=fingerprint(body)), indent=2, allow_nan=False) + "\n")
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, directory, *, target):
        """Open for current use. Any identity change is rejected, see history() for older evidence."""
        graph = cls.history(directory)
        if graph.target != target:
            raise ValueError("stale inventory: checkpoint, runtime or measurement changed")
        return graph

    @classmethod
    def history(cls, directory):
        """Open under the original identity after checking integrity. Use applicability() before reuse."""
        body = json.loads((Path(directory) / "inventory.json").read_text())
        checksum = body.pop("sha256")
        if body["schema"] != SCHEMA or fingerprint(body) != checksum:
            raise ValueError("inventory integrity or schema mismatch")
        graph = cls(Target(**body["target"]), directory)
        graph.nodes = {n["id"]: Resource(**n) for n in body["resources"]}
        graph.edges = [Relation(**e) for e in body["edges"]]
        graph.installations = body["installations"]
        graph.records = {k: Evidence(**r) for k, r in body.get("records", {}).items()}
        return graph


def allocate_register(graph, requirements, existing_allocations=(), *, costs=None, max_passes=None):
    """Reject hard failures first, then prefer fewer overlaps, slower decay and better isolation."""
    req = requirements
    existing = {k: graph.nodes[k].register for k in existing_allocations}
    if req.reachable is not None and req.reachable not in graph.nodes:
        raise KeyError(req.reachable)
    feasible = []
    rejected = []
    for identity, r in graph.nodes.items():
        if r.kind != "register" or r.adapter != "native":
            continue
        m = r.metrics
        reg = r.register
        failures = []
        risks = {k: overlap(reg, other) for k, other in existing.items() if reg.layer == other.layer}
        if risks and req.separate_layers:
            failures.append("separate_layers")
        if any(set(v) & {"occupied_coordinate", "shared_qk_address", "shared_value"} for v in risks.values()):
            failures.append("overlapping_writes")
        for edge in graph.conflicts(identity, adapter=req.adapter):
            other = edge.target if edge.source == identity else edge.source
            if other in existing:
                if edge.kind == "incompatible":
                    failures.append("incompatible")
                else:
                    risks.setdefault(other, []).append(edge.kind)
        if req.mechanism not in r.mechanisms:
            failures.append("mechanism")
        path = None
        if req.reachable:
            paths = graph.paths(
                identity, req.reachable, adapter=req.adapter, max_latency_tokens=req.max_latency_tokens
            )
            path = max((e.kind for e in paths), key=LEVELS.index, default=None)
            if path is None or LEVELS.index(path) < LEVELS.index(req.evidence):
                failures.append("reachability")
        if "screen" not in m:
            rejected.append(dict(id=identity, failed=failures + ["uncharacterized"]))
            continue
        c = m["screen"]
        estimate = math.exp(c["mean_log_decay"] * req.min_retention)
        checks = dict(
            retention=estimate >= req.min_fraction,
            key_isolation=c["key_isolation"] >= req.min_key_isolation,
            value_isolation=c["value_isolation"] >= req.min_value_isolation,
            rank=m["rank"] <= req.max_rank,
            disturbance=req.max_interference is None or m["native_step"]["rms"] <= req.max_interference,
            occupancy=req.max_occupancy is None or m["native_occupancy"]["rms"] <= req.max_occupancy,
        )
        if req.max_measured_loss is not None:
            loss = graph.installations.get(req.adapter, {}).get("loss_by_resource", {}).get(identity)
            checks["measured_loss"] = loss is not None and loss <= req.max_measured_loss
        failures.extend(k for k, v in checks.items() if not v)
        row = dict(
            id=identity,
            location=r.location,
            failed=failures,
            risks=risks,
            decay_only=estimate,
            path=path,
            rank=m["rank"],
            isolation=min(c["key_isolation"], c["value_isolation"]),
            native_step_rms=m["native_step"]["rms"],
            observations=m["sequences"],
            verification_required=True,
        )
        if costs is not None or max_passes is not None:
            cost = (costs or {}).get(identity)
            row["estimated_passes"] = asdict(cost) if cost else None
            if max_passes is not None and (cost is None or cost.total > max_passes):
                failures.append("unknown_cost" if cost is None else "pass_budget")
        (rejected if failures else feasible).append(row)
    feasible.sort(
        key=lambda x: (
            sum(map(len, x["risks"].values())),
            sum(x["estimated_passes"].values()) if x.get("estimated_passes") else math.inf,
            -x["decay_only"],
            -x["isolation"],
            x["native_step_rms"],
            x["id"],
        )
    )
    winner = feasible[0]["id"] if feasible else None
    return Allocation(
        graph.nodes[winner].register if winner else None,
        winner,
        "provisional" if winner else "infeasible",
        feasible,
        rejected,
        asdict(req),
        graph.scope,
    )


def verify_allocation(graph, allocation, *, adapter, report, checks):
    """Bind acceptance to one synthesized adapter and immutable verification record."""
    if (
        allocation.status != "provisional"
        or allocation.scope != graph.scope
        or allocation.chosen not in graph.nodes
        or allocation.resource != graph.nodes[allocation.chosen].register
    ):
        raise ValueError("unusable allocation")
    if (
        not {"synthesis", "behavior", "causal", "preservation"} <= checks.keys()
        or not report
        or adapter == "native"
    ):
        raise ValueError("missing verification evidence")
    status = "verified" if all(v is True for v in checks.values()) else "failed"
    result = replace(allocation, status=status, adapter=adapter, report=report)
    graph.installations.setdefault(adapter, {})["allocation"] = dict(
        resource=result.chosen, status=status, checks=checks, report=report, requirements=result.requirements
    )
    return result


def verify_path(graph, source, target, *, adapter, pairs, evidence, controls, condition):
    """Record matched single-coordinate effects, including null or reversed results.

    Each pair carries the pre/post [source, destination] coordinates on the unchanged
    and patched branches, a unique history ID and a successful full-state patch check.
    The positive monotone threshold test is intentionally specific to SET.
    """
    from .resource_discovery import distribution

    effects = []
    gains = []
    successes = 0
    ids = set()
    directions = set()
    for row in pairs:
        if row["id"] in ids or row["patch_checked"] is not True:
            raise ValueError("duplicate history or unchecked patch")
        ids.add(row["id"])
        a, b, c, d = np.asarray([row[k] for k in ("pre", "patched", "post", "counterfactual")], float)
        if (
            a.shape != (2,)
            or not np.isfinite([a, b, c, d]).all()
            or a[1] != b[1]
            or (a[0] >= 5) == (b[0] >= 5)
            or a[1] >= 5
        ):
            raise ValueError("expected one source exchange with a closed destination")
        directions.add(bool(b[0] >= 5))
        gains.append(float((d[1] - c[1]) / (b[0] - a[0])))
        effects.append(float((d[1] - c[1]) * np.sign(b[0] - a[0])))
        successes += int((c[1] >= 5) == (a[0] >= 5) and (d[1] >= 5) == (b[0] >= 5))
    if not effects:
        raise ValueError("empty experiment")
    passed = len(directions) == 2 and successes == len(effects)
    return graph.record(
        source,
        target,
        "causal" if passed else "failed_path",
        adapter=adapter,
        latency=0,
        metrics=dict(
            condition=condition,
            matched_pairs=len(effects),
            correct=successes,
            response=distribution(effects),
            gain=distribution(gains),
            controls=controls,
            limits="Positive SET with closed target on these histories only. Gain is a finite difference.",
        ),
        evidence=evidence,
    )
