"""The packaged probe: found without the checkout, checked before it starts, and identified as before."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from aivudu import lab, probe
from aivudu.resources import digest, fingerprint

# The digests recorded by every inventory made while the files were in examples/.
CPP = "39f371346fc7b95a381dbf105bf58d660cc0fd588b5d5a28dafba0f110b3a069"
PY = "2957b5526c8ccaa5d662ece3259774a59b307f1f29154aa06dc07c7f63f011d2"


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A complete installation, from which a test can remove one part."""
    (tmp_path / "include").mkdir()
    (tmp_path / "lib").mkdir()
    (tmp_path / "include/llama.h").write_text("")
    for name in ("llama", "ggml", "ggml-base"):
        (tmp_path / f"lib/lib{name}.dylib").write_text("")
    (tmp_path / "m-Q5_K_M.gguf").write_text("weights")
    monkeypatch.setattr(probe.shutil, "which", lambda name: f"/bin/{name}")
    return tmp_path


def test_a_complete_machine_has_nothing_missing(machine):
    assert probe.missing(machine / "m-Q5_K_M.gguf", prefix=machine) == []


@pytest.mark.parametrize("part", ["include/llama.h", "lib/libggml.dylib", "m-Q5_K_M.gguf"])
def test_a_missing_part_is_named_before_anything_starts(machine, monkeypatch, part):
    (machine / part).unlink()
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("compiled"))
    name = Path(part).name.split(".")[0]
    with pytest.raises(FileNotFoundError, match=name):
        with probe.open_lab(machine / "m-Q5_K_M.gguf", prefix=machine):
            pass


def test_a_missing_compiler_is_named(machine, monkeypatch):
    monkeypatch.setattr(probe.shutil, "which", lambda name: None if name == "c++" else name)
    assert "c++" in probe.missing(machine / "m-Q5_K_M.gguf", prefix=machine)[0]


def test_the_default_target_keeps_the_identity_of_older_inventories(machine, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="version: 9", stderr=""))
    assert [digest(p) for p in probe.SOURCES] == [CPP, PY]
    found = lab.target(machine / "m-Q5_K_M.gguf", directory=machine / "commons")
    old = {"examples/discovery_probe.cpp": CPP, "examples/discovery_probe.py": PY}
    assert found.measurement == fingerprint(old)


def test_examples_still_import_the_same_probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    monkeypatch.delitem(sys.modules, "discovery_probe", raising=False)
    import discovery_probe

    assert discovery_probe.open_lab is probe.open_lab and discovery_probe.Lab is probe.Lab
