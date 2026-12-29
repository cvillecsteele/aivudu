"""CPU-only llama.cpp bridge shared by the local Qwen4 examples."""

import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from aivudu.core import checked_text

VOCAB = 248320
EOS = 248046


def chat(text):
    checked_text(text, "user text")
    return (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )


class Probe:
    def save(self, slot=0):
        """Snapshot a single prefix for diagnostic branches in the same context."""
        self.send("save", slot)
        self.ready()

    def restore(self, slot=0):
        self.send("restore", slot)
        self.ready()

    def layer(self, layer, *, second=False):
        """Select a recurrent block for diagnostics on the observe path (-1 disables)."""
        self.send("layer2" if second else "layer", layer)
        self.ready()

    def patch(self, head, value, key, target, *, second=False):
        """Replace just one FP32 component immediately before the next GDN batch."""
        if not (0 <= head < 32 and 0 <= key < 128 and 0 <= value < 128 and np.isfinite(target)):
            raise ValueError("invalid coordinate")
        self.send(
            "patch2" if second else "patch", (head * 128 + value) * 128 + key, f"{float(target)}\n".encode()
        )
        self.ready()

    def dump(self, *, second=False):
        self.send("dump2" if second else "dump", 0)
        rows = {}
        for _ in range(int(self.source.readline())):
            name, size = self.source.readline().split()
            rows[name.decode()] = np.frombuffer(self.source.read(4 * int(size)), dtype="<f4")
        return rows

    def __init__(self, process):
        self.source = process.stdout
        self.sink = process.stdin
        self.ready()

    def ready(self):
        if self.source.readline() != b"ready\n":
            raise RuntimeError("llama.cpp failed to initialize")

    def send(self, op, n, data=b""):
        self.sink.write(f"{op} {n}\n".encode() + data)
        self.sink.flush()

    def context(self, mode, adapter=None):
        data = bytes(adapter) if adapter else b""
        self.send(mode, len(data), data)
        self.ready()

    def template_ids(self, text):
        """Tokenize trusted fragments of the raw chat template including special tokens."""
        return self._encode(text, "chat")

    def encode(self, text, *, prompt=False):
        return self._encode(chat(text) if prompt else text, "chat" if prompt else "encode")

    def _encode(self, text, op):
        data = text.encode()
        self.send(op, len(data), data)
        ids = tuple(map(int, self.source.readline().split()))
        if not ids:
            raise RuntimeError("tokenization failed")
        return ids

    def step(self, ids, *, start=False):
        self.send("start" if start else "next", len(ids), (" ".join(map(str, ids)) + "\n").encode())
        capture = int(self.source.readline())
        row = np.frombuffer(self.source.read(2048 * 4), dtype=np.float32, count=2048) if capture else None
        logits = np.frombuffer(self.source.read(VOCAB * 4), dtype=np.float32, count=VOCAB)
        if not np.isfinite(logits).all():
            raise RuntimeError("nonfinite logits")
        return row, logits

    def piece(self, token):
        """Return raw bytes and the runtime's end-of-generation flag."""
        self.send("piece", token)
        length, stop = map(int, self.source.readline().split())
        return self.source.read(length), bool(stop)

    def generate(self, prompt, *, limit=10):
        ids = self.encode(prompt, prompt=True)
        result, text = [], bytearray()
        for j in range(limit):
            _, logits = self.step(ids, start=j == 0)
            token = int(logits.argmax())
            piece, stop = self.piece(token)
            text += piece
            result.append(token)
            if stop:
                break
            ids = [token]
        return tuple(result), text.decode(errors="replace")


@contextmanager
def open_probe(model, prefix=Path("/opt/homebrew")):
    with tempfile.TemporaryDirectory() as temp:
        exe = Path(temp) / "probe"
        subprocess.run(
            [
                "c++",
                "-O2",
                "-std=c++17",
                f"-I{prefix}/include",
                f"-L{prefix}/lib",
                f"-Wl,-rpath,{prefix}/lib",
                str(Path(__file__).with_name("gguf_probe.cpp")),
                "-lllama",
                "-lggml",
                "-lggml-base",
                "-o",
                str(exe),
            ],
            check=True,
        )
        with subprocess.Popen([exe, model], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
            yield Probe(process)
