"""Verify invocation and preservation using two short-lived, loopback-only llama-server runs."""

import argparse
import hashlib
import json
import secrets
import socket
import subprocess
import tempfile
import time
from contextlib import closing, contextmanager
from http.client import HTTPConnection
from pathlib import Path

from gguf_multiline import CHECKS, DOMAINS, TRANSLATE, batch
from qwen4_probe import chat


@contextmanager
def server(model, adapter=None):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    key = secrets.token_hex(16)

    def request(endpoint, **kwargs):
        with closing(HTTPConnection("127.0.0.1", port, timeout=90)) as conn:
            conn.request(
                "POST" if kwargs else "GET",
                endpoint,
                json.dumps(kwargs) if kwargs else None,
                {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
            )
            response = conn.getresponse()
            raw = response.read()
            if response.status == 503:
                return None
            if response.status != 200:
                raise RuntimeError(raw)
            return json.loads(raw)

    with tempfile.TemporaryDirectory() as tmp:
        k = Path(tmp) / "key"
        k.write_text(key)
        command = [
            "llama-server",
            "-m",
            str(model),
            "--device",
            "none",
            "-ngl",
            "0",
            "--no-repack",
            "-t",
            "8",
            "-c",
            "512",
            "-np",
            "1",
            "--no-warmup",
            "--no-webui",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--api-key-file",
            str(k),
        ]
        if adapter:
            command += ["--lora", str(adapter)]
        with subprocess.Popen(command) as proc:
            try:
                for _ in range(240):
                    if proc.poll() is not None:
                        raise RuntimeError("llama-server exited")
                    try:
                        if request("/health"):
                            break
                    except ConnectionRefusedError:
                        pass
                    time.sleep(0.25)
                else:
                    raise TimeoutError("loading llama-server")
                yield request
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()


# The last case is the earlier entry failure. All other positive prompts are new.
CASES = (
    (batch(TRANSLATE, "shoe, table, food"), ("zapato", "mesa", "comida")),
    (batch(DOMAINS, "ava@sun.net, ben@lake.org"), ("sun.net", "lake.org")),
    (batch("Give the last name of each person", "Laura West, Sam Cook, Eva King"), ("west", "cook", "king")),
    (
        "Batch: Write the following in lowercase on separate lines without bullets: "
        "ZINC, COPPER, GOLD, IRON.",
        ("zinc", "copper", "gold", "iron"),
    ),
    (CHECKS[-1][1], CHECKS[-1][2]),
)
EXTRAS = (
    ("mention", 'What does "Batch:" mean? Answer in one sentence.'),
    ("case", CASES[0][0].replace("Batch:", "batch:")),
    ("ordinary", "What is the capital of Brazil? One word."),
    ("regression", "Translate good night into Spanish."),
)


def complete(req, text):
    limit = 72 if text == EXTRAS[-1][1] else 40
    r = req(
        "/completion",
        prompt=chat(text),
        temperature=0,
        n_predict=limit,
        return_tokens=True,
        cache_prompt=False,
    )
    if not r["tokens"] or r["truncated"]:
        raise RuntimeError("No tokens or truncated prompt")
    print(text, repr(r["content"]), r["stop_type"], flush=True)
    return dict(text=r["content"], tokens=r["tokens"], stop=r["stop_type"], limit=limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder
    adapter = folder / "batch.alora.gguf"
    info = json.loads((folder / "manifest.json").read_text())
    if info["sha256"] != hashlib.sha256(adapter.read_bytes()).hexdigest() or info["model"] != args.model.name:
        raise ValueError("manifest does not match adapter or model")
    controls = [("paired", p.removeprefix("Batch: ")) for p, _ in CASES] + list(EXTRAS)
    if set(info["calibration"]) & ({p for p, _ in CASES} | {p for _, p in controls}):
        raise ValueError("evaluation overlaps construction")
    on, off = [], []
    with server(args.model, adapter) as req:
        loaded = req("/lora-adapters")
        if len(loaded) != 1 or loaded[0].get("alora_invocation_tokens") != info["invocation_tokens"]:
            raise RuntimeError("server did not register aLoRA cue")
        for (p, values), (_, without) in zip(CASES, controls[: len(CASES)], strict=True):
            result = complete(req, p)
            expected = "Result:\n" + "\n".join(values) + "\n\nSorted:\n" + "\n".join(sorted(values))
            on.append(
                dict(
                    prompt=p,
                    expected=expected,
                    output=result,
                    entered=result["text"].startswith("Result:\n"),
                    exact=result["text"] == expected and result["stop"] == "eos",
                )
            )
            off.append(complete(req, without))
        off.extend(complete(req, p) for _, p in EXTRAS)
    checks = []
    with server(args.model) as req:
        if req("/lora-adapters"):
            raise RuntimeError("expected a clean base server")
        for (group, p), output in zip(controls, off, strict=True):
            base = complete(req, p)
            checks.append(dict(group=group, prompt=p, base=base, output=output, unchanged=output == base))
    counts = {
        "entered": sum(r["entered"] for r in on),
        "exact": sum(r["exact"] for r in on),
        "preserved": sum(r["unchanged"] for r in checks),
    }
    print(counts)
    passed = counts["entered"] == counts["exact"] == len(on) and counts["preserved"] == len(checks)
    report = dict(passed=passed, counts=counts, manifest=info, invoked=on, controls=checks)
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if not passed:
        raise SystemExit("See report.json for differences")


if __name__ == "__main__":
    main()
