"""One way to run an experiment on Qwen4, for scored continuations or generated replies.

A Runner takes the probe client from examples/discovery_probe.py as the meter of
a discovery Session. It owns the chat template, the prompt boundary, execution and
saved replies. An identical run is read from the commons without calling the model.
"""

import hashlib
import json
import re
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import schedule as _schedule
from .composition import export_composition
from .discovery import Session, native_norm
from .gguf import read_lora
from .resources import Evidence, Target, digest, fingerprint
from .schedule import Exposure, Schedule, always, prompt_last
from .subspaces import fit_reader

# Part of every run's identity, because a change here can change what the model is given.
CODE = fingerprint([digest(__file__), digest(_schedule.__file__)])
# Seconds per pass and per token, fitted to the runs of the exit test on one Apple silicon Mac.
RATES = dict(scored=(0.045, 0.0019), greedy=(0.0025, 0.0041))
MAX_BATCH = 2048  # The probe refuses to steer a sequence that llama.cpp would split.


def render(turns: Sequence[str], *, system: str = "") -> str:
    """Alternating user and assistant turns in the Qwen4 template, ready for a reply without reasoning."""
    if len(turns) % 2 == 0:
        raise ValueError("a prompt ends with a user turn")
    system = f"{system}\n\n" if system else ""
    text = f"<|im_start|>system\n{system}Reasoning effort is set to off.<|im_end|>\n"
    for i, t in enumerate(turns):
        role, think = ("assistant", "<think></think>") if i % 2 else ("user", "")
        text += f"<|im_start|>{role}\n{think}{t}<|im_end|>\n"
    return text + "<|im_start|>assistant\n<think></think>"


def target(model, probe: Sequence[str | Path], directory) -> Target:
    """Identity of a local GGUF model, the installed llama.cpp and the probe's source files.

    Hashing a large model takes a while, so its digests are kept in the commons directory
    and reused while the size and modification time of each file stay the same.
    """
    model, directory = Path(model), Path(directory)
    kind = re.search(r"-(I?Q\d\w*|F16|BF16)", model.stem)
    if not kind:
        raise ValueError("the file name does not give a quantization")
    split = re.fullmatch(r"(.+)-\d{5}-of-(\d{5})", model.stem)
    count = int(split[2]) if split else 1
    shards = [model.with_name(f"{split[1]}-{i:05}-of-{split[2]}.gguf") for i in range(1, count + 1)]
    path = directory / "digests.json"
    known, stamps = json.loads(path.read_text()) if path.exists() else {}, []
    for p in shards if split else [model]:
        stamp = [str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns]
        if known.get(stamp[0], [])[:2] != stamp[1:]:
            known[stamp[0]] = [*stamp[1:], digest(p)]
        stamps.append(known[stamp[0]][2])
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(known, indent=2))
    version = subprocess.run(["llama-completion", "--version"], capture_output=True, text=True)
    build = next(x for x in (version.stderr + version.stdout).splitlines() if x.startswith("version"))
    code = {f"examples/{Path(p).name}": digest(p) for p in probe}
    return Target("+".join(stamps), kind[1], build + " Metal", fingerprint(code))


@dataclass(frozen=True, eq=False)
class Edit:
    """A push along one direction at one probe tensor, such as linear_attn_out-30#0.

    The direction is normalized. "add" adds strength in activation units. "project"
    removes that fraction of the component along the direction, so 1 removes all of it.
    schedule may be a list with one Schedule per case.
    """

    site: str
    direction: np.ndarray
    strength: float
    operation: str = "add"
    schedule: Schedule | Sequence[Schedule] = always

    def __post_init__(self):
        v = np.asarray(self.direction, float)
        size = np.linalg.norm(v)
        if v.ndim != 1 or not np.isfinite(size) or size == 0 or not np.isfinite(self.strength):
            raise ValueError("an edit needs a finite nonzero direction and a finite strength")
        if self.operation not in ("add", "project"):
            raise ValueError("unsupported operation")
        object.__setattr__(self, "direction", (v / size).astype("<f4"))

    def identity(self):
        each = not isinstance(self.schedule, Schedule)
        return dict(
            site=self.site,
            operation=self.operation,
            strength=float(self.strength),
            direction=hashlib.sha256(self.direction.tobytes()).hexdigest(),
            schedule=[s.intervals for s in self.schedule] if each else self.schedule.intervals,
        )

    def probe(self, case=None):
        add, project = (self.strength, 0) if self.operation == "add" else (0, -self.strength)
        one = isinstance(self.schedule, Schedule) or case is None
        return self.site, self.direction, add, project, self.schedule if one else self.schedule[case]


@dataclass(frozen=True, eq=False)
class Intervention:
    """Ordered edits, each with its own schedule, and adapter files that are always on."""

    edits: Sequence[Edit] = ()
    adapters: Sequence[str | Path] = ()

    def identity(self):
        return dict(edits=[e.identity() for e in self.edits], adapters=[digest(p) for p in self.adapters])


def push(commons, candidate, fraction, *, schedule=always, control=None) -> Edit:
    """An added edit from a logged direction, scaled to a fraction of the mean activation norm at its site.

    control=i uses the saved shuffled-label direction i at the same strength.
    """
    record = commons.records[candidate]
    with commons.record_arrays(candidate) as d:
        v = d["direction"] if control is None else d["shuffled"][control]
    return Edit(record.subject["site"], v, fraction * native_norm(record.result), schedule=schedule)


def selected(commons, screen, *, rank=0) -> list[Edit]:
    """The edits of one ranked candidate, at the strength and schedule that the screen used."""
    record = commons.records[screen]
    given = record.intervention
    if given["operation"] != "add":
        raise ValueError("only an added push can be rebuilt from a screen")
    chosen = record.result["ranked"][rank]["id"]
    when = Schedule(given["schedule"]) if "schedule" in given else always
    ids = [chosen] if isinstance(chosen, str) else chosen
    return [push(commons, k, given["fraction"], schedule=when) for k in ids]


def export(edits: Sequence[Edit], inputs, *, quiet=None, priority=1.0, penalty=10.0) -> bytes:
    """Compile added pushes at recurrent outputs into one stock LoRA adapter.

    inputs maps final_output-N#0, the input of each output projection, to rows from the token
    positions where the push should act. Without quiet, use many ordinary positions, and the
    push is always on. quiet has the same form and holds rows where it should not act. A higher
    priority protects them more. The fitted reader only approximates either request, so check
    it with drive on rows that were not used here, and evaluate the adapter itself.
    """
    parts = []
    for e in edits:
        site = re.fullmatch(r"linear_attn_out-(\d+)#0", e.site)
        if not site or e.operation != "add" or e.schedule != always:
            raise ValueError(f"no adapter form is known for this edit at {e.site}")
        name = f"final_output-{site[1]}#0"
        if quiet is not None and name not in quiet:
            raise ValueError(f"quiet needs rows for {name}")
        rows, soft = np.asarray(inputs[name], float), [(quiet[name], priority)] if quiet is not None else []
        reader = fit_reader(rows, np.ones(len(rows)), soft=soft, penalty=penalty).vector
        parts.append({f"blk.{site[1]}.ssm_out.weight": (reader[None], e.strength * e.direction[:, None])})
    return export_composition(*parts)


def drive(adapter: bytes, inputs) -> dict[str, np.ndarray]:
    """How strongly an exported adapter acts on each input row, by site. 1 is the full push."""
    factors, out = read_lora(adapter)[1], {}
    for name, rows in inputs.items():
        n = re.fullmatch(r"final_output-(\d+)#0", name)[1]
        out[f"linear_attn_out-{n}#0"] = np.asarray(rows) @ factors[f"blk.{n}.ssm_out.weight.lora_a"][0]
    return out


@dataclass(frozen=True)
class Run:
    """Results in case order. Exposures hold one entry per edit for each case."""

    id: str
    cases: list
    rows: list
    exposures: list
    intervention: dict | None
    split: str
    reused: bool


class Runner:
    """Run interventions over cases. Every arm of a comparison should use the same Runner.

    A case needs a unique id and turns. It may add a system message and a prefix, which
    opens the reply. With continuations, a list of texts, each is scored and the row holds
    logp. Otherwise a greedy reply is generated and the row holds text, tokens and stopped.
    Other keys are labels for the assay and do not affect execution.
    """

    def __init__(self, session: Session, *, slots=8, length=1024, limit=80):
        if not 0 < length <= MAX_BATCH or slots < 1 or limit < 1:
            raise ValueError(f"length must be at most {MAX_BATCH}, with positive slots and limit")
        if not session.provenance:
            raise ValueError("the session needs provenance, such as the name of your script")
        self.session, self.lab, self.commons = session, session.meter, session.commons
        self.slots, self.length, self.limit = slots, length, limit
        self.settings = dict(code=CODE, slots=slots, length=length, limit=limit)

    def prompt(self, case):
        """Token IDs submitted before the reply, and how many of them belong to the prompt."""
        ids = self.lab.encode(render(case["turns"], system=case.get("system", "")), special=True)
        return ids + self._text(case.get("prefix")), len(ids)

    def _text(self, text):
        return self.lab.encode(text) if text else []

    def _check(self, cases):
        if not cases:
            raise ValueError("at least one case required")
        if len({c["id"] for c in cases}) != len(cases):
            raise ValueError("case ids must be unique")

    def _fits(self, case, size):
        if size > self.length:
            raise ValueError(f"case {case['id']} needs {size} tokens, which exceeds {self.length}")

    def _plan(self, intervention, cases, split):
        """Check a request and tokenize it, without running the model."""
        cases, program = list(cases), intervention or Intervention()
        self._check(cases)
        scored = ["continuations" in c for c in cases]
        if any(scored) and not all(scored):
            raise ValueError("all or none of the cases may have continuations")
        inputs = []
        for c in cases:
            ids, boundary = self.prompt(c)
            alternatives = [self._text(t) for t in c.get("continuations", ())]
            if scored[0] and (not alternatives or not all(alternatives)):
                raise ValueError(f"case {c['id']} has an empty continuation")
            if len(alternatives) >= self.slots:
                raise ValueError(f"case {c['id']} needs {len(alternatives) + 1} slots")
            self._fits(c, len(ids) + (max(map(len, alternatives)) if scored[0] else self.limit))
            inputs.append(dict(ids=ids, prompt_length=boundary, continuations=alternatives))
        for e in program.edits:
            if not isinstance(e.schedule, Schedule) and len(e.schedule) != len(cases):
                raise ValueError("expected one schedule per case")
        applied = program.identity() if program.edits or program.adapters else None
        mode = dict(mode="scored") if scored[0] else dict(mode="greedy", limit=self.limit)
        request = dict(
            operation="run",
            code=CODE,
            split=split,
            inputs=fingerprint(inputs),
            intervention=applied,
            execution=dict(mode, slots=self.slots, length=self.length),
        )
        return cases, program, inputs, request

    def estimate(self, intervention=None, cases=(), *, split="discovery"):
        """Model seconds that a run would take, without running it.

        Generated replies are priced at their full limit, so they may cost less. The rates come from
        one Mac until this commons holds a run of the same kind, and then calibrated is True.
        """
        *_, inputs, request = self._plan(intervention, cases, split)
        mode = request["execution"]["mode"]
        seen = [
            r.cost["seconds"] / (np.array([r.cost["passes"], r.cost["tokens"]]) @ RATES[mode])
            for r in self.commons.records.values()
            if (r.request or {}).get("operation") == "run"
            and r.request["execution"]["mode"] == mode
            and r.cost.get("seconds")
        ]
        if self.commons.reuse(request) is not None:
            return dict(seconds=0.0, calibrated=bool(seen), reused=True)
        size = sum(len(x["ids"]) for x in inputs)
        if mode == "scored":
            texts = [t for x in inputs for t in x["continuations"]]
            work = len(inputs) + sum(len(t) > 1 for t in texts), size + sum(len(t) - 1 for t in texts)
        else:
            work = len(inputs) * self.limit, size + len(inputs) * (self.limit - 1)
        seconds = float(np.array(work) @ RATES[mode] * (np.median(seen) if seen else 1))
        return dict(seconds=seconds, calibrated=bool(seen), reused=False)

    def __call__(self, intervention=None, cases=(), *, split="discovery") -> Run:
        cases, program, inputs, request = self._plan(intervention, cases, split)
        applied, known = request["intervention"], self.commons.reuse(request)
        if known is None:
            scored = request["execution"]["mode"] == "scored"
            results, cost = self.session.measure("run", lambda: self._execute(program, inputs, scored))
            identity = self._save(request, results, cost, len(cases))
        else:
            identity, results = known, self._load(known)
        return Run(
            id=identity,
            cases=cases,
            rows=[dict(id=c["id"], **row) for c, (row, _) in zip(cases, results, strict=True)],
            exposures=[[Exposure(**e) for e in seen] for _, seen in results],
            intervention=applied,
            split=split,
            reused=known is not None,
        )

    def effect(self, cases, assay, *, operation="add", schedule=always, split="discovery"):
        """A function for Session.perturb and Session.screen that returns one outcome per case.

        It takes (site, vector, strength), or a list of each to push several sites together.
        Outcomes rise as the assay improves.
        """
        sign = 1 if assay.better == "higher" else -1

        def outcomes(site, vector, strength):
            if isinstance(site, str):
                site, vector, strength = [site], [vector], [strength]
            each = zip(site, vector, strength, strict=True) if np.any(strength) else ()
            edits = [Edit(k, v, x, operation, schedule) for k, v, x in each]
            result = self(Intervention(edits), cases, split=split)
            if edits and not any(e.testable for seen in result.exposures for e in seen):
                raise ValueError("not testable, because no push could reach a scored token")
            values = [assay(c, row) for c, row in zip(result.cases, result.rows, strict=True)]
            if None in values:
                raise ValueError(f"{assay.name} needs a value for every case")
            return [sign * v for v in values]

        return outcomes

    def _open(self, adapters=()):
        # Always hooked, so that edited and unedited arms execute alike.
        self.lab.context(slots=self.slots, length=self.length, adapter=list(adapters), hooked=True)
        self.lab.want([])
        self.lab.steer([])

    def _execute(self, program, inputs, scored):
        self._open(program.adapters)
        results = []
        if scored:
            for i, x in enumerate(inputs):
                self.lab.steer([e.probe(i) for e in program.edits])
                out = self.lab.score(x["ids"], x["continuations"], prompt_length=x["prompt_length"])
                longest = max(range(len(x["continuations"])), key=lambda j: len(x["continuations"][j]))
                seen = out["exposure"][longest] if program.edits else []
                results.append([dict(logp=out["logp"]), [asdict(e) for e in seen]])
        else:
            self.lab.steer([e.probe() for e in program.edits])
            lengths = [x["prompt_length"] for x in inputs]
            for r in self.lab.generate([x["ids"] for x in inputs], self.limit, prompt_lengths=lengths):
                row = dict(text=r["text"], tokens=r["out"], stopped=r["stopped"])
                results.append([row, [asdict(e) for e in r.get("exposure", [])]])
        self.lab.steer([])
        return results

    def _log(self, request, cost, count, result, arrays=None):
        edited = request.get("intervention")
        identity = self.commons.log(
            Evidence(
                kind="intervention" if edited else "baseline",
                status="observational",
                subject=dict(specification=self.session.specification.name, operation=request["operation"]),
                conditions=dict(split=request["split"], cases=count),
                result=result,
                provenance=self.session.provenance,
                intervention=edited,
                cost=cost,
                request=request,
            ),
            arrays=arrays,
        )
        self.commons.save()
        return identity

    def _save(self, request, results, cost, count):
        data = "".join(json.dumps(r) + "\n" for r in results).encode()
        name = hashlib.sha256(data).hexdigest()
        self.commons.directory.mkdir(parents=True, exist_ok=True)
        path = self.commons.directory / f"{name}.jsonl"
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(data)
        temporary.replace(path)
        return self._log(request, cost, count, dict(replies=name))

    def _load(self, identity):
        name = self.commons.records[identity].result["replies"]
        data = (self.commons.directory / f"{name}.jsonl").read_bytes()
        if hashlib.sha256(data).hexdigest() != name:
            raise ValueError("saved replies changed")
        return [json.loads(line) for line in data.splitlines()]

    def observe(self, cases, sites, *, where=prompt_last, average=True, split="discovery"):
        """Unedited activations by site, one row per case, averaged over the positions where selects.

        where is one Schedule, or a list with one per case. A case may add a reply, which follows
        its prompt. The rows can go straight to contrast. average=False keeps a row for every
        position, in case order, as export needs.
        """
        cases, sites = list(cases), list(sites)
        self._check(cases)
        where = [where] * len(cases) if isinstance(where, Schedule) else where
        inputs = []
        for c, selects in zip(cases, where, strict=True):
            ids, boundary = self.prompt(c)
            ids = ids + self._text(c.get("reply"))
            self._fits(c, len(ids))
            chosen = selects.positions(boundary, len(ids))
            if not chosen:
                raise ValueError(f"case {c['id']} has no position to observe")
            inputs.append((ids, chosen))
        request = dict(
            operation="observe",
            code=CODE,
            split=split,
            inputs=fingerprint(inputs),
            sites=sites,
            average=average,
            execution=dict(slots=self.slots, length=self.length),
        )

        def capture():
            self._open()
            self.lab.want(sites)
            kept = {k: [] for k in sites}
            for ids, chosen in inputs:
                rows = self.lab.trace(ids)
                for k in sites:
                    if k not in rows:
                        raise ValueError(f"the model has no tensor {k}")
                    x = rows[k].reshape(len(ids), -1)[chosen]
                    kept[k].append(x.mean(0) if average else x)
            self.lab.want([])
            return {k: (np.stack if average else np.vstack)(v) for k, v in kept.items()}

        known = self.commons.reuse(request)
        if known is None:
            arrays, cost = self.session.measure("observe", capture)
            result = dict(sites=sites, positions=[len(chosen) for _, chosen in inputs])
            known = self._log(request, cost, len(cases), result, arrays)
        with self.commons.record_arrays(known) as d:
            return {k: d[k] for k in sites}
