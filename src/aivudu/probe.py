"""Open the local Qwen4 model to generate, score, read or steer it. Names whatever is missing first.

The client and its C++ source are discovery_probe.py and discovery_probe.cpp beside this file. Their
contents are part of the identity of saved evidence, so an edit to either makes older inventories stale.
ResourceMap.history still reads those.
"""

import shutil
from contextlib import contextmanager
from pathlib import Path

from . import discovery_probe
from .discovery_probe import Lab

__all__ = ["SOURCES", "Lab", "missing", "open_lab"]

SOURCES = tuple(Path(__file__).with_name(f"discovery_probe.{x}") for x in ("cpp", "py"))
HOMEBREW = Path("/opt/homebrew")


def missing(model, *, prefix=HOMEBREW) -> list[str]:
    """What this machine lacks to run the probe, and how to supply it. Empty when it can start."""
    prefix, model, found = Path(prefix), Path(model), []
    if not shutil.which("c++"):
        found.append("the compiler c++ (on macOS, run xcode-select --install)")
    llama = "install llama.cpp, for example with brew install llama.cpp, or pass prefix="
    if not (prefix / "include/llama.h").exists():
        found.append(f"the header {prefix}/include/llama.h ({llama})")
    for name in ("libllama", "libggml", "libggml-base"):
        if not any((prefix / f"lib/{name}.{x}").exists() for x in ("dylib", "so")):
            found.append(f"the library {prefix}/lib/{name} ({llama})")
    if not model.exists():
        found.append(f"the model file {model} (give the first shard of a split GGUF)")
    return found


@contextmanager
def open_lab(model, *, device="cpu", prefix=HOMEBREW):
    """One model process, as a Lab. The probe is compiled on this machine each time."""
    if lacking := missing(model, prefix=prefix):
        raise FileNotFoundError("the probe needs " + "; ".join(lacking))
    with discovery_probe.open_lab(model, device=device, prefix=prefix) as lab:
        yield lab
