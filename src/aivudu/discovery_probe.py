"""Batched generation, continuation scoring, and capture or steering of any named tensor."""

import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from aivudu.schedule import Schedule, always, expose


@dataclass
class Lab:
    """One model process. Counts every forward pass and evaluated token."""

    process: subprocess.Popen
    passes: int = 0
    tokens: int = 0
    seconds: float = 0.0
    applied: int = field(default=0)
    schedules: list | None = None

    _reserved: bool = field(default=False, init=False)

    def __post_init__(self):
        self.source, self.sink = self.process.stdout, self.process.stdin
        self._ready()

    def _ready(self):
        if self._line() != "ready":
            raise RuntimeError("probe failed")

    def _line(self):
        line = self.source.readline()
        if not line:
            raise RuntimeError("probe exited")
        return line.decode().strip()

    def _send(self, text, data=b""):
        if self._reserved and text.partition(" ")[0] not in ("encode", "chat", "branch"):
            raise RuntimeError("close the active history before using this context")
        self.sink.write(text.encode() + b"\n" + data)
        self.sink.flush()

    def context(self, *, slots=8, length=512, adapter=None, hooked=False):
        """Adapter is one path or several, which stock llama.cpp also accepts as a comma-separated --lora."""
        adapters = list(adapter) if isinstance(adapter, list | tuple) else [adapter] if adapter else []
        path = str(adapters[0]) if adapters else ""
        self._send(f"context {slots} {length} {int(hooked)} {len(path.encode())}", path.encode())
        self._ready()
        for extra in map(str, adapters[1:]):
            self._send(f"stack {len(extra.encode())}", extra.encode())
            self._ready()

    def arm(self, path):
        """Load an adapter for compare(). It stays inactive elsewhere."""
        data = str(path).encode()
        self._send(f"arm {len(data)}", data)
        return int(self._line())

    def trace(self, ids):
        """All rows of every wanted tensor for one sequence. Requires a hooked context."""
        self._unscheduled()
        t = time.monotonic()
        self._send(f"trace 0 {len(ids)} {' '.join(map(str, ids))}")
        rows = self._rows(int(self._line()))
        self._charge(1, len(ids), t)
        return rows

    def compare(self, ids, start, arms):
        """Next-token divergence from the base on one identical history, for tokens from start on.

        Each arm is a list of loaded adapters. Returns KL(base || arm), argmax tokens and
        the log probability of the actual token.
        """
        self._unscheduled()
        t = time.monotonic()
        sets = " ".join(f"{len(a)} {' '.join(map(str, a))}" for a in arms)
        self._send(f"compare {len(arms)} {start} {sets} {len(ids)} {' '.join(map(str, ids))}")
        base = np.array(self._line().split(), float).reshape(-1, 2)
        out = [np.array(self._line().split(), float).reshape(-1, 3) for _ in arms]
        self._charge(1 + len(arms), len(ids) * (1 + len(arms)), t)
        return dict(top=base[:, 0].astype(int), logp=base[:, 1]), [
            dict(kl=a[:, 0], top=a[:, 1].astype(int), logp=a[:, 2]) for a in out
        ]

    def _rows(self, count):
        rows = {}
        for _ in range(count):
            name, size = self._line().rsplit(" ", 1)
            rows[name] = np.frombuffer(self.source.read(4 * int(size)), "<f4")
        return rows

    def encode(self, text, *, special=False):
        data = text.encode()
        self._send(f"{'chat' if special else 'encode'} {len(data)}", data)
        return list(map(int, self._line().split()))

    def tensors(self, ids):
        """Names, types and shapes of every graph node for one prompt. Requires a hooked context."""
        self._send(f"list 0 {len(ids)} {' '.join(map(str, ids))}")
        return [self._line() for _ in range(int(self._line()))]

    def want(self, names):
        self._send(" ".join([f"want {len(names)}", *names]))
        self._ready()

    def steer(self, edits):
        """Replace all edits. Each is (tensor, vector, add, project): x += (add + project * x.v) v.

        A fifth item gives an edit its own Schedule, or a list with one Schedule per generated
        case. Edits act on every token without one.
        """
        self._send("clear 0")
        self._ready()
        given = [e[4] if len(e) > 4 else None for e in edits]
        self.schedules = (
            [always if s is None else s for s in given] if any(s is not None for s in given) else None
        )
        for name, v, add, project, *_ in edits:
            v = np.asarray(v, "<f4")
            if v.ndim != 1 or not np.isfinite(v).all():
                raise ValueError("finite steering vector required")
            self._send(f"edit {len(v)} {name} {float(add)!r} {float(project)!r}", v.tobytes())
            self._ready()

    def _unscheduled(self):
        if self.schedules is not None:
            raise ValueError("this operation does not support a schedule")

    def _when(self, lengths, tracks):
        """Send the pushed positions of every edit. A track is one sequence, given by its case."""
        plan = []
        for s in self.schedules:
            if not isinstance(s, Schedule) and len(s) != len(lengths):
                raise ValueError("expected one schedule per case")
            plan.append([s] * len(lengths) if isinstance(s, Schedule) else list(s))
        body = []
        for cases in plan:
            for c in tracks:
                spans = cases[c].absolute(lengths[c])
                body += [len(spans), *(-1 if x is None else x for span in spans for x in span)]
        self._send(f"when {len(tracks)} {' '.join(map(str, body))}")
        self._ready()
        return plan

    def _pushed(self):
        """Runs of positions the probe steered, by edit and track."""
        edits, tracks = map(int, self._line().split())
        found = []
        for _ in range(edits):
            rows = [list(map(int, self._line().split()))[1:] for _ in range(tracks)]
            found.append([list(zip(r[::2], r[1::2], strict=True)) for r in rows])
        return found

    def score(self, prefix, alternatives, *, prompt_length=None):
        """Per-token log probabilities of each continuation, plus captured last-token rows.

        With a schedule, prompt_length says where the prompt ends inside the prefix, and
        exposure holds one Exposure per continuation and edit.
        """
        t = time.monotonic()
        if self.schedules is not None:
            if prompt_length is None or not 0 < prompt_length <= len(prefix):
                raise ValueError("a schedule needs a prompt length within the prefix")
            plan = self._when([prompt_length], [0] * (1 + len(alternatives)))
        parts = [f"{len(ids)} {' '.join(map(str, ids))}" for ids in (prefix, *alternatives)]
        self._send(f"score {len(alternatives)} " + " ".join(parts))
        best, self.applied, count = map(int, self._line().split())
        logp = [list(map(float, self._line().split())) for _ in alternatives]
        rows = self._rows(count)
        pushed = self._pushed()
        extra = sum(len(a) - 1 for a in alternatives)
        self._charge(1 + sum(len(a) > 1 for a in alternatives), len(prefix) + extra, t)
        result = dict(best=best, logp=logp, rows=rows)
        if self.schedules is not None:
            result["exposure"] = [
                [
                    expose(s, runs[0] + runs[j], prompt_length, *[len(prefix) + len(a) - 1] * 2)
                    for (s,), runs in zip(plan, pushed, strict=True)
                ]
                for j, a in enumerate(alternatives, 1)
            ]
        return result

    def generate(self, prompts, limit, *, prompt_lengths=None, sampling=None, seeds=None):
        """Greedy replies, or sampled ones given sampling and a seed for each prompt.

        sampling is a dictionary of temperature, top_k, top_p and min_p. With a schedule, prompt_lengths
        says where each prompt ends. Later prompt tokens are a supplied reply opening, and each result
        then holds one Exposure per edit.
        """
        if sampling is None:
            sampling, seeds = dict(temperature=0.0, top_k=0, top_p=1.0, min_p=0.0), [0] * len(prompts)
        elif seeds is None or len(seeds) != len(prompts) or not all(0 <= s < 0xFFFFFFFF for s in seeds):
            raise ValueError("sampling needs one seed for each prompt, below 0xFFFFFFFF, which means random")
        t = time.monotonic()
        if self.schedules is not None:
            if prompt_lengths is None or len(prompt_lengths) != len(prompts):
                raise ValueError("a schedule needs a prompt length for each case")
            if any(not 0 < n <= len(ids) for n, ids in zip(prompt_lengths, prompts, strict=True)):
                raise ValueError("a prompt length must lie within its prompt")
            plan = self._when(prompt_lengths, range(len(prompts)))
        body = " ".join(
            f"{seed} {len(ids)} {' '.join(map(str, ids))}" for seed, ids in zip(seeds, prompts, strict=True)
        )
        settings = " ".join(str(sampling[k]) for k in ("temperature", "top_k", "top_p", "min_p"))
        self._send(f"generate {len(prompts)} {limit} {settings} {body}")
        result = []
        for _ in prompts:
            _, stopped, size = map(int, self._line().split())
            out = list(map(int, self._line().split()))
            text = self.source.read(size).decode(errors="replace")
            result.append(dict(out=out, stopped=bool(stopped), text=text))
        pushed = self._pushed()
        generated = sum(len(r["out"]) for r in result)
        # Logical sequence passes. Batching combines several of these into one decode call.
        self._charge(generated, sum(map(len, prompts)) + generated - len(prompts), t)
        if self.schedules is not None:
            for i, (ids, r) in enumerate(zip(prompts, result, strict=True)):
                ends = len(ids) + len(r["out"]) - 1, len(ids) + limit - 1
                r["exposure"] = [
                    expose(cases[i], runs[i], prompt_lengths[i], *ends)
                    for cases, runs in zip(plan, pushed, strict=True)
                ]
        return result

    @contextmanager
    def _prefix(self, ids, cap):
        """Own this context until release. A competing Runner must not reset it."""
        body = f" {len(ids)} " + " ".join(map(str, ids)) if ids else ""
        start = time.monotonic()
        self._send(f"prefix {int(bool(ids))} {cap}{body}")
        self._reserved = True
        try:
            size = self._line()
            if size.startswith("error "):
                raise RuntimeError(size[6:])
            self._charge(int(bool(ids)), len(ids), start)
            yield int(size)
        finally:
            self._reserved = False
            if self.process.poll() is None:
                self._send("release 0")
                self._ready()

    def _branch(self, ids, cut, mode, plan, limit, memory=(), timeline=(), regulation=()):
        """Run a fixed suffix, collect selected rows and optionally decode greedily."""
        if not self._reserved:
            raise RuntimeError("branch needs an open history")
        code = ("full", "split", "restore").index(mode)
        header = f"branch {code} {cut} {limit} {len(plan)} {len(memory) + len(regulation)} {len(timeline)}"
        body = bytearray((" ".join(map(str, timeline)) + "\n").encode())
        for (pos, layer), edits in plan.items():
            body.extend(f"{layer} {pos} {len(edits)}\n".encode())
            for address, action in edits.items():
                scale, data = (action, b"") if isinstance(action, float) else (1, action.data)
                body.extend(f"{address.kind} {address.index} {scale} {len(data) // 4}\n".encode())
                body.extend(data)
        for layer, seq in regulation:
            body.extend(f"{layer} 0 {len(seq)} -2\n".encode())
            for p in seq:
                body.extend(f"{p.offset} {p.head} {p.log_keep} {p.beta_drive}\n".encode())
        for layer, conv, start, data in memory:
            if isinstance(data, float):
                body.extend(f"{layer} {int(conv)} {start} -1 {data}\n".encode())
                continue
            body.extend(f"{layer} {int(conv)} {start} {len(data) // 4}\n".encode())
            body.extend(data)
        body.extend(f"{len(ids)} {' '.join(map(str, ids))}\n".encode())
        start = time.monotonic()
        self._send(header, body)
        count = self._line()
        if count.startswith("error "):
            raise RuntimeError(count[6:])
        rows = self._rows(int(count))
        n, stopped, size = map(int, self._line().split())
        tokens = list(map(int, self._line().split()))
        text = self.source.read(size).decode(errors="replace")
        if len(tokens) != n:
            raise RuntimeError("incomplete branch")
        extra = max(n - 1, 0)
        self._charge(
            1 + extra + int(bool(cut) and mode == "split"),
            len(ids) + extra - (cut if mode == "restore" else 0),
            start,
        )
        return rows, dict(tokens=tokens, text=text, stopped=bool(stopped))

    def _charge(self, passes, tokens, start):
        self.passes += passes
        self.tokens += tokens
        self.seconds += time.monotonic() - start


@contextmanager
def open_lab(model, *, device="cpu", prefix=Path("/opt/homebrew")):
    with tempfile.TemporaryDirectory() as temp:
        exe = Path(temp) / "probe"
        source = Path(__file__).with_name("discovery_probe.cpp")
        flags = [f"-I{prefix}/include", f"-L{prefix}/lib", f"-Wl,-rpath,{prefix}/lib"]
        libs = ["-lllama", "-lggml", "-lggml-base"]
        subprocess.run(["c++", "-O2", "-std=c++17", *flags, str(source), *libs, "-o", str(exe)], check=True)
        with subprocess.Popen([exe, model, device], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
            yield Lab(process)
