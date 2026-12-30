"""The probe against llama.cpp's own server, with a tiny random model on the CPU.

This covers prompts, sampling and long contexts. The model is random, so it says nothing about Qwen4.
"""

import json
import os
import socket
import struct
import subprocess
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from aivudu import discovery
from aivudu import schedule as when
from aivudu.lab import Edit, Intervention, Runner, render
from aivudu.probe import open_lab
from aivudu.resources import ResourceMap, Target

pytestmark = pytest.mark.skipif(not os.getenv("AIVUDU_CPU_INTEGRATION"), reason="requires llama.cpp")
SITE = "l_out-0#0"
TOOL = dict(name="look_up", description="Find a page. " * 30, parameters=dict(type="object", properties={}))
CHAT = dict(
    tools=[dict(type="function", function=dict(TOOL, name=f"look_up_{i}")) for i in range(6)],
    messages=[
        dict(role="system", content="You keep the harbor log. " * 40),
        dict(role="user", content="When does the ferry leave? " * 20),
        dict(role="assistant", content="At nine. " * 20),
        dict(role="user", content="And the one after it? Zoë asked. 船"),
    ],
)
ASKED = [dict(id=f"q{i}", turns=[t]) for i, t in enumerate(("tides", "a longer question about boats", "fog"))]


# A two-block random model with one token per byte and the chat markers.

SPECIAL = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
# The shape of the Qwen4 template: effort and tools first, then one turn per message.
TEMPLATE = """{%- set effort = reasoning_effort | default('off') -%}
{{- '<|im_start|>system\\nReasoning effort is set to ' + effort + '.' -}}
{%- if tools %}{{- '\\n\\n# Tools\\n' + (tools | tojson) -}}{% endif -%}
{{- '<|im_end|>\\n' -}}
{%- for m in messages -%}
{{- '<|im_start|>' + m.role + '\\n' -}}
{%- if m.role == 'assistant' %}{{- '<think></think>' -}}{% endif -%}
{{- m.content + '<|im_end|>\\n' -}}
{%- endfor -%}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>' -}}
{%- if effort == 'off' %}{{- '</think>' -}}{% endif %}{% endif -%}"""


def _string(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def _value(v):
    if isinstance(v, str):
        return struct.pack("<I", 8) + _string(v)
    if isinstance(v, bool):
        return struct.pack("<I?", 7, v)
    if isinstance(v, int):
        return struct.pack("<II", 4, v)
    if isinstance(v, float):
        return struct.pack("<If", 6, v)
    kind = 8 if not v or isinstance(v[0], str) else 5
    body = b"".join(map(_string, v)) if kind == 8 else struct.pack(f"<{len(v)}i", *v)
    return struct.pack("<IIQ", 9, kind, len(v)) + body


def tokenizer():
    """One token for each byte, spelled as GPT-2 vocabularies spell them, and the chat markers."""
    shown = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in shown]
    tokens = [chr(b) for b in shown] + [chr(256 + i) for i in range(len(rest))] + list(SPECIAL)
    return {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen2",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": [1] * 256 + [3] * len(SPECIAL),
        "tokenizer.ggml.merges": ["a b"],
        "tokenizer.ggml.eos_token_id": 257,
        "tokenizer.ggml.add_bos_token": False,
        "tokenizer.chat_template": TEMPLATE,
    }


def write_model(path, vocabulary=None, *, width=32, blocks=2, context=16384, seed=0):
    given = tokenizer() if vocabulary is None else vocabulary
    size, rng = len(given["tokenizer.ggml.tokens"]), np.random.default_rng(seed)
    meta = {
        "general.architecture": "llama",
        "llama.context_length": context,
        "llama.embedding_length": width,
        "llama.block_count": blocks,
        "llama.feed_forward_length": 2 * width,
        "llama.attention.head_count": 4,
        "llama.attention.layer_norm_rms_epsilon": 1e-5,
    } | given
    shapes = {"token_embd": (size, width), "output": (size, width), "output_norm": (width,)}
    for i in range(blocks):
        shapes |= {f"blk.{i}.{k}": (width, width) for k in ("attn_q", "attn_k", "attn_v", "attn_output")}
        shapes |= {f"blk.{i}.{k}": (2 * width, width) for k in ("ffn_gate", "ffn_up")}
        shapes |= {f"blk.{i}.ffn_down": (width, 2 * width)}
        shapes |= {f"blk.{i}.{k}": (width,) for k in ("attn_norm", "ffn_norm")}
    head = [b"GGUF", struct.pack("<IQQ", 3, len(shapes), len(meta))]
    head += [_string(k) + _value(v) for k, v in meta.items()]
    data, offset = [], 0
    for name, shape in shapes.items():
        x = np.ones(shape) if len(shape) == 1 else rng.normal(size=shape) / np.sqrt(width)
        raw = x.astype("<f4").tobytes()
        raw += b"\0" * (-len(raw) % 32)
        dims = struct.pack(f"<I{len(shape)}Q", len(shape), *shape[::-1])
        head.append(_string(f"{name}.weight") + dims + struct.pack("<IQ", 0, offset))
        data.append(raw)
        offset += len(raw)
    start = b"".join(head)
    Path(path).write_bytes(start + b"\0" * (-len(start) % 32) + b"".join(data))


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "tiny-F16.gguf"
    write_model(path)
    return path


@pytest.fixture(scope="module")
def server(model):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    options = f"--device none -ngl 0 -c 8192 -np 1 --host 127.0.0.1 --port {port} --jinja".split()
    quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def ask(route, **body):
        data = json.dumps(body).encode() if body else None
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/{route}", data, timeout=60) as r:
            return json.load(r)

    with subprocess.Popen(["llama-server", "-m", str(model), *options], **quiet) as process:
        try:
            for _ in range(100):
                try:
                    ask("health")
                    break
                except OSError:
                    time.sleep(0.1)
            yield ask
        finally:
            process.terminate()


@pytest.fixture(scope="module")
def plant(model):
    with open_lab(model, device="cpu") as q:
        yield q


def runner(plant, folder, **options):
    spec = discovery.Specification("toy", "a", "b", ("any",), (), {"on": ("min", 1)})
    exists = (folder / "inventory.json").exists()
    target = Target("tiny", "F16", "cpu", "1")
    commons = ResourceMap.load(folder, target=target) if exists else ResourceMap(target, folder)
    session = discovery.Session(spec, commons, plant, provenance=dict(run="tiny"))
    return Runner(session, **dict(dict(slots=3, length=512, limit=12), **options))


@pytest.fixture(scope="module")
def long(server):
    return dict(id="long", rendered=server("apply-template", **CHAT)["prompt"])


def push(schedule):
    return Intervention([Edit(SITE, np.eye(32)[0], 5.0, schedule=schedule)])


def test_a_long_prompt_has_the_tokens_of_the_server(server, plant, long, tmp_path):
    run = runner(plant, tmp_path, slots=1, length=8192)
    ids, length = run.prompt(long)
    assert length > 4096 and ids == server("tokenize", content=long["rendered"])["tokens"]
    assert "# Tools" in long["rendered"] and long["rendered"].count("<|im_start|>user") == 2


@pytest.mark.parametrize("system", ["", "You keep the harbor log."])
def test_turns_and_a_system_message_are_laid_out_as_the_server_does(server, system):
    turns = ["When does it leave?", "At nine.", "And then?"]
    roles = ("user", "assistant", "user")
    messages = [dict(role="system", content=system)] if system else []
    messages += [dict(role=k, content=t) for k, t in zip(roles, turns, strict=True)]
    assert render(turns, system=system) == server("apply-template", messages=messages)["prompt"]


def test_a_long_prompt_can_be_generated_scored_observed_and_steered(server, plant, long, tmp_path):
    run = runner(plant, tmp_path, slots=2, length=8192)
    [plain] = run(None, [long]).rows
    said = server("completion", prompt=long["rendered"], n_predict=12, temperature=0, return_tokens=True)
    assert plain["tokens"] == said["tokens"]
    at, size = run.regions([long]), run.prompt(long)[1]
    pushed = run(push(at["history"]), [long])
    assert pushed.exposures[0][0].prompt == len(at["history"][0].positions(size, size)) > 0
    everywhere = run(push(when.always), [long])
    assert everywhere.exposures[0][0].prompt == size and everywhere.rows[0]["tokens"] != plain["tokens"]
    scored = [dict(long, continuations=["harbor"])]
    logp = [run(p, scored).rows[0]["logp"][0] for p in (None, push(when.always))]
    assert len(logp[0]) == 6 and not np.allclose(*logp)
    parts = {k: v for k, v in at.items() if k != "reply"}
    rows = run.observe([long], [SITE], where=parts, average=False)
    assert sum(len(rows[k][SITE]) for k in parts) == size


def test_a_seed_repeats_a_reply_beside_other_cases(plant, tmp_path):
    options = dict(temperature=1.0, top_k=40, top_p=0.95, min_p=0.05, seed=3, samples=2)

    def said(folder, cases, **change):
        run = runner(plant, tmp_path / folder, **(options | change))(None, cases)
        return {(c["id"], c["sample"]): r["tokens"] for c, r in zip(run.cases, run.rows, strict=True)}

    whole = said("whole", ASKED)
    assert len(set(map(tuple, whole.values()))) == 6
    for folder, cases, change in (
        ("again", ASKED, {}),
        ("reversed", ASKED[::-1], {}),
        ("alone", ASKED[1:2], {}),
        ("slots", ASKED, dict(slots=1)),
    ):
        assert all(whole[k] == v for k, v in said(folder, cases, **change).items()), folder
    assert said("seed", ASKED, seed=4) != whole


def test_the_samplers_are_those_of_llama_cpp(server, plant):
    prompt = plant.encode(SPECIAL[0] + "user\nfog", special=True)
    plant.context(slots=8, length=256, hooked=True)
    plant.steer([])
    greedy = plant.generate([prompt], 1)[0]["out"]
    settings = dict(temperature=1.0, top_k=5, top_p=0.9, min_p=0.1)
    seeds = list(range(3000))
    out = plant.generate([prompt] * 3000, 1, sampling=settings, seeds=seeds)
    ours = Counter(r["out"][0] for r in out)
    one = plant.generate([prompt] * 5, 1, sampling=dict(settings, top_k=1), seeds=seeds[:5])
    assert all(r["out"] == greedy for r in one)
    said = server(
        "completion", prompt=prompt, n_predict=1, n_probs=5, post_sampling_probs=True, seed=1, **settings
    )
    rates = {p["id"]: p["prob"] for p in said["completion_probabilities"][0]["top_probs"] if p["prob"] > 0}
    assert set(ours) == set(rates) and len(rates) > 1
    for token, rate in rates.items():
        assert ours[token] / 3000 == pytest.approx(rate, abs=0.04)
