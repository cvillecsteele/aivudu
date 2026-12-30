"""Run, steer and read the local Qwen4 model, and compile a push into a LoRA adapter.

A Runner takes the client from aivudu.probe.open_lab as the meter of a discovery
Session. It owns the chat template, the prompt boundary, execution and
saved replies. An identical run is read from the commons without calling the model.
"""

import hashlib
import json
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import schedule as _schedule
from .composition import export_composition
from .discovery import Session, native_norm, per_case
from .gguf import read_lora
from .probe import SOURCES
from .resources import Evidence, Target, digest, fingerprint
from .schedule import Exposure, Schedule, always, never, positions, prompt_last
from .schedule import reply as reply_tokens
from .subspaces import fit_reader

# Part of every run's identity, because a change here can change what the model is given.
CODE = fingerprint([digest(__file__), digest(_schedule.__file__)])
# Seconds per pass and per token, fitted to the runs of the exit test on one Apple silicon Mac.
RATES = dict(scored=(0.045, 0.0019), greedy=(0.0025, 0.0041), sampled=(0.0025, 0.0041))
EFFORTS, CLOSE = ("off", "low", "high", "xhigh"), "</think>"
MAX_LENGTH, MAX_SCORED = 8192, 2048  # The probe's limits on a sequence, and on scored tokens in one batch
TURN = "<|im_start|>"


def render(turns: Sequence[str], *, system: str = "", reasoning: str = "off") -> str:
    """Alternating user and assistant turns in the Qwen4 template, ready for the reply.

    With a reasoning effort other than off, the reply starts with thinking and then </think>.
    """
    if reasoning not in EFFORTS:
        raise ValueError(f"the reasoning effort is one of {', '.join(EFFORTS)}")
    if len(turns) % 2 == 0:
        raise ValueError("a prompt ends with a user turn")
    text = f"<|im_start|>system\nReasoning effort is set to {reasoning}.<|im_end|>\n"
    if system:
        text += f"<|im_start|>system\n{system}<|im_end|>\n"
    for i, t in enumerate(turns):
        role, think = ("assistant", "<think></think>") if i % 2 else ("user", "")
        text += f"<|im_start|>{role}\n{think}{t}<|im_end|>\n"
    return text + "<|im_start|>assistant\n<think>" + (CLOSE if reasoning == "off" else "")


def target(model, probe: Sequence[str | Path] = SOURCES, directory=None, *, device="gpu") -> Target:
    """Identity of a local GGUF model, the installed llama.cpp and the probe's source files.

    Hashing a large model takes a while, so its digests are kept in the commons directory
    and reused while the size and modification time of each file stay the same.
    """
    if device not in ("cpu", "gpu"):
        raise ValueError("device must be cpu or gpu")
    if directory is None:
        raise ValueError("give the commons directory, where the digests are kept")
    model, directory = Path(model), Path(directory)
    kind = re.search(r"-(I?Q\d\w*|F16|BF16)", model.stem)
    if not kind:
        raise ValueError("the file name does not give a quantization")
    split = re.fullmatch(r"(.+)-\d{5}-of-(\d{5})", model.stem)
    shards = [model]
    if split:
        names = (f"{split[1]}-{i:05}-of-{split[2]}.gguf" for i in range(1, int(split[2]) + 1))
        shards = [model.with_name(x) for x in names]
    path = directory / "digests.json"
    known, stamps = json.loads(path.read_text()) if path.exists() else {}, []
    for p in shards:
        stamp = [str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns]
        if known.get(stamp[0], [])[:2] != stamp[1:]:
            known[stamp[0]] = [*stamp[1:], digest(p)]
        stamps.append(known[stamp[0]][2])
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(known, indent=2))
    version = subprocess.run(["llama-completion", "--version"], capture_output=True, text=True)
    build = next(x for x in (version.stderr + version.stdout).splitlines() if x.startswith("version"))
    # The recorded names are from before the probe was packaged, so older inventories stay valid.
    code = {f"examples/{Path(p).name}": digest(p) for p in probe}
    return Target(
        "+".join(stamps), kind[1], build + (" Metal" if device == "gpu" else " CPU"), fingerprint(code)
    )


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


def _block(edit):
    """The block of an edit that an adapter can express."""
    site = re.fullmatch(r"linear_attn_out-(\d+)#0", edit.site)
    if not site or edit.operation != "add" or edit.schedule != always:
        raise ValueError(f"no adapter form is known for this edit at {edit.site}")
    return int(site[1])


def export(
    edits: Sequence[Edit], inputs=None, *, quiet=None, priority=1.0, balance=False, penalty=10.0, like=None
) -> bytes:
    """Compile added pushes at recurrent outputs into one stock LoRA adapter.

    inputs maps final_output-N#0, the input of each output projection, to rows from the token
    positions where the push should act. Without quiet, use many ordinary positions, and the
    push is always on. quiet has the same form and holds rows where it should not act, or is a
    list of such sets. A higher priority protects them more. With balance, each set counts as
    much as the firing rows, however many rows it has. The fitted reader only approximates the
    request, so check it with drive on rows that were not used here, and evaluate the adapter.

    like is an adapter from an earlier export. Its readers are reused instead of fitting new
    ones, for another strength, another direction or some of its sites.
    """
    if (inputs is None) == (like is None):
        raise ValueError("give either inputs to fit or an adapter to reuse with like")
    sets = [] if quiet is None else [quiet] if isinstance(quiet, Mapping) else list(quiet)
    fitted, parts = read_lora(like)[1] if like is not None else {}, []
    for e in edits:
        block = _block(e)
        name, weight = f"final_output-{block}#0", f"blk.{block}.ssm_out.weight"
        if like is not None:
            if f"{weight}.lora_a" not in fitted:
                raise ValueError(f"the adapter to reuse has no reader for {e.site}")
            reader = fitted[f"{weight}.lora_a"]
        else:
            if any(name not in x for x in sets):
                raise ValueError(f"quiet needs rows for {name}")
            rows = np.asarray(inputs[name], float)
            soft = [(x[name], priority * (len(rows) / len(x[name]) if balance else 1)) for x in sets]
            reader = fit_reader(rows, np.ones(len(rows)), soft=soft, penalty=penalty).vector[None]
        parts.append({weight: (reader, e.strength * e.direction[:, None])})
    return export_composition(*parts)


def drive(adapter: bytes, inputs) -> dict[str, np.ndarray]:
    """How strongly an exported adapter acts on each input row, by site. 1 is the full push."""
    factors, out = read_lora(adapter)[1], {}
    for name, rows in inputs.items():
        n = re.fullmatch(r"final_output-(\d+)#0", name)[1]
        out[f"linear_attn_out-{n}#0"] = np.asarray(rows) @ factors[f"blk.{n}.ssm_out.weight.lora_a"][0]
    return out


@dataclass(frozen=True)
class Fit:
    """An adapter, its mean held-out drive by site and region, and how many cases were held out."""

    adapter: bytes
    drive: dict
    held: int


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
    # Absolute position where prefill was split. None for ordinary unsplit execution.
    prefill_cut: int | None = None
    component_taps: tuple[tuple[int, int], ...] = ()  # (absolute token position, layer)
    memory_taps: tuple = ()
    timeline: bool = False


class Runner:
    """Run interventions over cases. Every arm of a comparison should use the same Runner.

    A case needs a unique id, and turns or rendered. It may add a system message and a prefix, which
    opens the reply. With continuations, a list of texts, each is scored and the row holds
    logp. Otherwise a greedy reply is generated and the row holds text, tokens and stopped.
    Other keys are labels for the assay and do not affect execution.

    reasoning is the effort in the prompt: off, low, high or xhigh. When it is not off, a generated
    row holds the thinking apart from text, which is empty if the thinking never ended. limit covers
    both. A case may supply its thinking, which then comes before its prefix, reply or continuations.

    rendered is the full prompt text from a server's /apply-template, used as it is. It must end as
    the reasoning setting requires, and any system message must already be in it.

    A temperature above 0 samples each reply with llama.cpp's samplers, which top_k, top_p and min_p
    configure. The defaults turn those three off. Each case has its own sampler, seeded from seed and
    its id, so every arm draws alike. samples repeats each case, and the cases and rows of the Run
    then hold one entry per reply, told apart by the key sample. Scored cases are not sampled.

    length is the most tokens in one prompt with its reply. Memory grows with slots * length, so use
    fewer slots for long prompts.
    """

    def __init__(
        self,
        session: Session,
        *,
        slots=8,
        length=1024,
        limit=80,
        reasoning="off",
        temperature=0,
        top_k=0,
        top_p=1.0,
        min_p=0.0,
        seed=0,
        samples=1,
    ):
        if reasoning not in EFFORTS:
            raise ValueError(f"the reasoning effort is one of {', '.join(EFFORTS)}")
        if not (temperature >= 0 and 0 < top_p <= 1 and 0 <= min_p <= 1):
            raise ValueError("sampling needs temperature >= 0, 0 < top_p <= 1 and 0 <= min_p <= 1")
        if samples < 1 or (samples > 1 and not temperature):
            raise ValueError("more than one of samples needs a temperature, because greedy replies are alike")
        if not 0 < length <= MAX_LENGTH or slots < 1 or limit < 1:
            raise ValueError(f"length must be at most {MAX_LENGTH}, with positive slots and limit")
        if not session.provenance:
            raise ValueError("the session needs provenance, such as the name of your script")
        self.session, self.lab, self.commons = session, session.meter, session.commons
        self.slots, self.length, self.limit, self.reasoning = slots, length, limit, reasoning
        self.settings = dict(code=CODE, slots=slots, length=length, limit=limit, reasoning=reasoning)
        self.sampling = None
        if temperature:
            self.sampling = dict(
                temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p, seed=seed, samples=samples
            )
            self.settings["sampling"] = self.sampling

    def align(self, source, recipient, *, anchor, **options):
        """Open matched histories starting at an exact common token suffix. See aligned.align."""
        from .aligned import align

        return align(self, source, recipient, anchor=anchor, **options)

    def history(self, case, *, before=prompt_last, adapters=(), split="discovery", max_bytes=512 << 20):
        """Open a single-sequence Qwen4 component experiment before one supplied token.

        Use as a context manager. max_bytes bounds one resident snapshot. Zero disables
        snapshots for full and fresh split execution. See aivudu.components.History.
        """
        from .components import history

        return history(self, case, before, adapters, split, max_bytes)

    def prompt(self, case):
        """Token IDs submitted before the reply, and how many of them belong to the prompt."""
        ids = self.lab.encode(self._template(case), special=True)
        return ids + self._thought(case) + self._text(case.get("prefix")), len(ids)

    def _template(self, case):
        """The prompt text of a case, up to where its reply starts."""
        if "rendered" not in case:
            return render(case["turns"], system=case.get("system", ""), reasoning=self.reasoning)
        text, name = case["rendered"], f"the rendered prompt of case {case['id']}"
        if case.get("system"):
            raise ValueError(f"{name} already holds its system message, so give no system")
        ending = f"{TURN}assistant\n<think>" + (CLOSE if self.reasoning == "off" else "")
        if not text.endswith(ending):
            raise ValueError(f"{name} needs the ending {ending!r} when reasoning is {self.reasoning}")
        effort = re.match(r"<\|im_start\|>system\nReasoning effort is set to (\w+)\.", text)
        if effort and effort[1] != self.reasoning:
            raise ValueError(f"{name} sets reasoning to {effort[1]}, but the runner has {self.reasoning}")
        return text

    def _thought(self, case):
        """The end of the thinking, for a case that supplies something after it."""
        if self.reasoning == "off" or not {"thinking", "prefix", "continuations"} & set(case):
            return []
        return self._text(case.get("thinking")) + self.lab.encode(CLOSE, special=True)

    def regions(self, cases=None, *, system=""):
        """Schedules that divide a conversation: system, message, opening and reply.

        opening is the template that starts the assistant's turn. A push there reaches the first
        word of the reply, which a push on the reply cannot. With reasoning, reply starts with the
        thinking. Use schedule.after to skip it.

        Without cases, the schedules fit any one-turn case with this system message. With cases, each
        name has a list with one schedule per case, and message is the last one from the user. history
        then holds the turns before it, and calls the tool calls and results after it, if any case has them.
        """
        if cases is not None:
            if system:
                raise ValueError("the cases already say what their system messages are")
            return self._divide(list(cases))
        head, rest = render([""], system=system, reasoning=self.reasoning).split("<|im_start|>user")
        start = "<|im_start|>assistant" + rest.split("<|im_start|>assistant")[1]
        skip, last = (len(self.lab.encode(t, special=True)) for t in (head, start))
        return dict(
            system=positions(("prompt", 0, skip)),
            message=positions(("prompt", skip, -last)),
            opening=positions(("prompt", -last, None)),
            reply=reply_tokens,
        )

    def _divide(self, cases):
        """Regions of each case, from the turns in its prompt."""
        found = {k: [] for k in ("system", "history", "message", "calls", "opening")}
        for c in cases:
            parts = [TURN + p for p in self._template(c).split(TURN)[1:]]
            users = [i for i, p in enumerate(parts) if p.startswith(f"{TURN}user\n")]
            if not users:
                raise ValueError(f"case {c['id']} has no user turn")
            ids = [self.lab.encode(p, special=True) for p in parts]
            if sum(ids, []) != self.lab.encode("".join(parts), special=True):
                raise ValueError(f"the turns of case {c['id']} do not divide its tokens")
            ends = [0, *np.cumsum([len(x) for x in ids]).tolist()]
            first, last = users[0], users[-1]
            edges = [0, ends[first], ends[last], ends[last + 1], ends[-2], ends[-1]]
            for k, a, b in zip(found, edges[:-1], edges[1:], strict=True):
                found[k].append(positions(("prompt", a, b)) if a < b else never)
        found = {k: v for k, v in found.items() if any(s != never for s in v)}
        return found | dict(reply=[reply_tokens] * len(cases))

    def _text(self, text):
        return self.lab.encode(text) if text else []

    def _check(self, cases):
        if not cases:
            raise ValueError("at least one case required")
        if len({(c["id"], c.get("sample")) for c in cases}) != len(cases):
            raise ValueError("case ids must be unique")

    def _fits(self, case, size):
        if size > self.length:
            raise ValueError(f"case {case['id']} needs {size} tokens, which exceeds {self.length}")

    def _plan(self, intervention, cases, split):
        """Check a request and tokenize it, without running the model."""
        cases, program = list(cases), intervention or Intervention()
        self._check(cases)
        if len({c["id"] for c in cases}) != len(cases):
            raise ValueError("case ids must be unique. Give each question once, and set samples")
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
            if max(map(len, alternatives), default=0) > MAX_SCORED + 1:
                raise ValueError(f"case {c['id']} has a continuation of over {MAX_SCORED} tokens")
            self._fits(c, len(ids) + (max(map(len, alternatives)) if scored[0] else self.limit))
            thinks = self.reasoning != "off" and not self._thought(c)
            inputs.append(dict(ids=ids, prompt_length=boundary, continuations=alternatives, thinks=thinks))
        for e in program.edits:
            if not isinstance(e.schedule, Schedule) and len(e.schedule) != len(cases):
                raise ValueError("expected one schedule per case")
        applied = program.identity() if program.edits or program.adapters else None
        mode = dict(mode="scored") if scored[0] else dict(mode="greedy", limit=self.limit)
        if self.sampling and not scored[0]:
            mode = dict(mode="sampled", limit=self.limit, sampling=self.sampling)
            draws = range(self.sampling["samples"])
            seeds = [self._seed(c, i) for c in cases for i in draws]
            inputs = [x for x in inputs for _ in draws]
            inputs = [dict(x, seed=s) for x, s in zip(inputs, seeds, strict=True)]
            cases = [dict(c, sample=i) for c in cases for i in draws]
        request = dict(
            operation="run",
            code=CODE,
            split=split,
            inputs=fingerprint(inputs),
            intervention=applied,
            execution=dict(mode, slots=self.slots, length=self.length),
        )
        return cases, program, inputs, request

    def _seed(self, case, sample):
        """The seed of one reply. It depends on neither the slot, the other cases nor the arm."""
        return int(fingerprint([self.sampling["seed"], case["id"], sample])[:8], 16) % 0xFFFFFFFF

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
            identity = self._save(request, results, cost, len({c["id"] for c in cases}))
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
            return [sign * v for v in per_case(result.cases, values)]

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
            edits = [e.probe() for e in program.edits]
            for i, (*edit, s) in enumerate(edits):
                if not isinstance(s, Schedule):  # One for each case, and so for each of its samples
                    edits[i] = *edit, [x for x in s for _ in range(len(inputs) // len(s))]
            self.lab.steer(edits)
            lengths = [x["prompt_length"] for x in inputs]
            options = {}
            if "seed" in inputs[0]:
                settings = {k: self.sampling[k] for k in ("temperature", "top_k", "top_p", "min_p")}
                options = dict(sampling=settings, seeds=[x["seed"] for x in inputs])
            prompts = [x["ids"] for x in inputs]
            said = self.lab.generate(prompts, self.limit, prompt_lengths=lengths, **options)
            for x, r in zip(inputs, said, strict=True):
                row = dict(text=r["text"], tokens=r["out"], stopped=r["stopped"])
                if x["thinks"]:
                    row["thinking"], _, row["text"] = r["text"].partition(CLOSE)
                results.append([row, [asdict(e) for e in r.get("exposure", [])]])
        self.lab.steer([])
        return results

    def _log(self, request, cost, count, result, arrays=None, *, parents=()):
        edited = request.get("intervention")
        sampling = request.get("execution", {}).get("sampling")
        identity = self.commons.log(
            Evidence(
                kind="intervention" if edited else "baseline",
                status="observational",
                subject=dict(specification=self.session.specification.name, operation=request["operation"]),
                conditions=dict(split=request["split"], cases=count)
                | (dict(sampling=sampling) if sampling else {}),
                result=result,
                provenance=self.session.provenance,
                intervention=edited,
                cost=cost,
                request=request,
                parents=list(parents),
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

    def _locate(self, cases, where, average):
        """Token IDs of each case with its reply, and the chosen positions by region."""
        self._check(cases)
        named = isinstance(where, Mapping)
        regions = dict(where) if named else {"": where}
        regions = {k: [w] * len(cases) if isinstance(w, Schedule) else list(w) for k, w in regions.items()}
        if any(len(w) != len(cases) for w in regions.values()):
            raise ValueError("expected one schedule per case")
        inputs = []
        for i, c in enumerate(cases):
            ids, boundary = self.prompt(dict(c, thinking=c.get("thinking", "")) if c.get("reply") else c)
            ids = ids + self._text(c.get("reply"))
            self._fits(c, len(ids))
            chosen = {k: w[i].positions(boundary, len(ids)) for k, w in regions.items()}
            for k, found in chosen.items():
                if not found and (average or not named):
                    raise ValueError(f"case {c['id']} has no position to observe {k}".rstrip())
            inputs.append((ids, chosen))
        for k in regions:
            if not any(chosen[k] for _, chosen in inputs):
                raise ValueError(f"no case has a position in {k}")
        return inputs, list(regions)

    def observe(
        self, cases, sites, *, where=prompt_last, average=True, split="discovery", adapters=(), save=True
    ):
        """Activations by site, one row per case, averaged over the positions where selects.

        where is one Schedule, or a list with one per case. A case may add a reply, which follows
        its prompt. The rows can go straight to contrast. average=False keeps a row for every
        position, in case order, as export needs.

        where can also map region names to schedules. The result then holds rows by region and
        site, read in one pass per case. Without averaging, a region may be empty in some cases.
        The model is unedited unless adapters are given. save=False logs the cost without the rows,
        which can take gigabytes, so asking for them again runs the model again.
        """
        cases, sites, named = list(cases), list(sites), isinstance(where, Mapping)
        inputs, regions = self._locate(cases, where, average)
        request = dict(
            operation="observe",
            code=CODE,
            split=split,
            inputs=fingerprint(inputs),
            sites=sites,
            average=average,
            execution=dict(slots=self.slots, length=self.length),
        )
        if adapters:
            request["adapters"] = [digest(p) for p in adapters]

        def capture():
            self._open(adapters)
            self.lab.want(sites)
            kept = {(k, site): [] for k in regions for site in sites}
            for ids, chosen in inputs:
                rows = self.lab.trace(ids)
                for site in sites:
                    if site not in rows:
                        raise ValueError(f"the model has no tensor {site}")
                    for k in regions:
                        x = rows[site].reshape(len(ids), -1)[chosen[k]]
                        kept[k, site].append(x.mean(0) if average else x)
            self.lab.want([])
            join = np.stack if average else np.vstack
            return {f"{k}/{site}" if named else site: join(v) for (k, site), v in kept.items()}

        def arranged(d):
            if named:
                return {k: {site: d[f"{k}/{site}"] for site in sites} for k in regions}
            return {k: d[k] for k in sites}

        known = self.commons.reuse(request)
        if known is None:
            arrays, cost = self.session.measure("observe", capture)
            counts = {k: [len(chosen[k]) for _, chosen in inputs] for k in regions}
            result = dict(sites=sites, positions=counts if named else counts[""])
            if not save:
                self._log(dict(request, saved=False), cost, len(cases), result)
                return arranged(arrays)
            known = self._log(request, cost, len(cases), result, arrays)
        with self.commons.record_arrays(known) as d:
            return arranged(d)

    def fit(
        self,
        edits,
        cases,
        where,
        *,
        on,
        hold=5,
        by="id",
        priority=1.0,
        penalty=10.0,
        split="discovery",
        save=False,
    ):
        """Compile added pushes with a detector that is checked on cases left out of its fit.

        where maps region names to schedules, as in observe. The push acts in the regions named in
        on and stays quiet in the others, which each count as much as the firing rows. Tokens in no
        region train neither side. Every hold-th case is left out for the check. Cases that share a
        value of by are left out together. The returned adapter is then fitted again on all of them,
        and scaled so that the first region in on had a mean drive of 1 in the check.

        Raw rows are not saved unless save is True. The fitted readers always are, so an identical
        fit needs no model time. lab.export(edits, like=fit.adapter) reuses them, with their scale.
        """
        edits, cases, on = list(edits), list(cases), list(on)
        if not on or set(on) - set(where):
            raise ValueError(f"on needs the names of regions in where, not {on}")
        if type(hold) is not int or hold < 2:
            raise ValueError("hold must be at least 2, to leave cases on both sides")
        levels = list(dict.fromkeys(str(c[by]) for c in cases))
        out = set(levels[::hold])
        parts = [[i for i, c in enumerate(cases) if (str(c[by]) in out) == held] for held in (False, True)]
        plans = []
        for part in parts:
            use = {k: w if isinstance(w, Schedule) else [w[i] for i in part] for k, w in where.items()}
            plans.append(([cases[i] for i in part], use))
        located = [self._locate(use, w, False)[0] for use, w in plans]
        blocks = [_block(e) for e in edits]
        names = [f"final_output-{n}#0" for n in blocks]
        request = dict(
            operation="fit",
            code=CODE,
            split=split,
            inputs=fingerprint(located),
            sites=names,
            on=on,
            settings=[priority, penalty],
        )
        known = self.commons.reuse(request)
        if known is None:
            train, held = (
                self.observe(use, names, where=w, average=False, split=split, save=save) for use, w in plans
            )
            readers, checked = {}, {}
            for e, name in zip(edits, names, strict=True):

                def solve(rows, e=e, name=name):
                    quiet = [{name: x[name]} for k, x in rows.items() if k not in on]
                    fire = {name: np.vstack([rows[k][name] for k in on])}
                    options = dict(priority=priority, balance=True, penalty=penalty)
                    return export([e], fire, quiet=quiet, **options)

                first = solve(train)
                seen = {k: float(drive(first, {name: x[name]})[e.site].mean()) for k, x in held.items()}
                if seen[on[0]] < 0.1:
                    raise ValueError(f"the detector at {e.site} does not fire on held-out {on[0]} rows")
                both = {k: {name: np.vstack([x[name], held[k][name]])} for k, x in train.items()}
                [reader] = [v for k, v in read_lora(solve(both))[1].items() if k.endswith(".lora_a")]
                readers[name] = reader / seen[on[0]]
                checked[e.site] = {k: v / seen[on[0]] for k, v in seen.items()}
            known = self.commons.log(
                Evidence(
                    kind="synthesis",
                    status="observational",
                    subject=dict(specification=self.session.specification.name, operation="fit"),
                    conditions=dict(split=split, cases=len(cases), held=len(parts[1])),
                    result=dict(drive=checked),
                    provenance=self.session.provenance,
                    limitations=["The check covers the detector. Evaluate the adapter's behavior apart."],
                    request=request,
                ),
                arrays=readers,
            )
            self.commons.save()
        record = self.commons.records[known]
        with self.commons.record_arrays(known) as d:
            adapter = export_composition(
                *(
                    {f"blk.{n}.ssm_out.weight": (d[name], e.strength * e.direction[:, None])}
                    for n, name, e in zip(blocks, names, edits, strict=True)
                )
            )
        return Fit(adapter, record.result["drive"], record.conditions["held"])

    def drive(self, adapter, cases, *, where=reply_tokens, split="discovery", save=False):
        """Mean drive by site while the adapter itself runs, where 1 is the full push.

        An early edit changes what later readers see, so this can differ from drive on native rows.
        """
        data = Path(adapter).read_bytes()
        blocks = [re.fullmatch(r"blk\.(\d+)\.ssm_out\.weight\.lora_a", k) for k in read_lora(data)[1]]
        names = [f"final_output-{m[1]}#0" for m in blocks if m]
        rows = self.observe(
            cases, names, where=where, average=False, split=split, adapters=[adapter], save=save
        )
        return {k: float(v.mean()) for k, v in drive(data, rows).items()}
