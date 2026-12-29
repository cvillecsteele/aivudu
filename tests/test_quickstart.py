"""Public, CPU-only paths from the README. No checkout-local adapters or probes."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from aivudu import composition, demos
from aivudu.latch import Latch, Register

ROOT = Path(__file__).resolve().parents[1]


def run_example(name, *args, cwd=None, check=True):
    return subprocess.run(
        [sys.executable, "-IB", ROOT / "examples" / name, *args],
        capture_output=True,
        text=True,
        cwd=cwd,
        check=check,
    )


def test_readme_program_reconstructs_the_recorded_adapter(tmp_path):
    snippet = (ROOT / "README.md").read_text().split("```python\n", 1)[1].split("```", 1)[0]
    run = subprocess.run(
        [sys.executable, "-IB", "-c", snippet], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert run.stdout.strip() == "4730016 True"
    records = json.loads((ROOT / "docs/composition-results/clean/stock.json").read_text())
    assert {row["sha256"] for row in records if row["variant"] == "F"} == {demos.WORKSHOP_SHA256}


def test_cached_projection_matches_raw_conditional_write():
    def latch(layer):
        return Latch(Register(layer, 0, 1, 2), np.zeros((4, 2048)), np.ones((8192, 4)))

    x = np.random.default_rng(3).normal(size=(8, 2048))
    event = np.array([True, False] * 4)
    guard = np.arange(8) < 4
    cached = composition.EventProjection.fit(x, event)
    source, target = latch(37), latch(38)
    for enabled in (guard, ~guard):
        expected = composition.conditional_write(source, target, x, event, enabled)
        actual = composition.conditional_write(source, target, cached, event, enabled)
        np.testing.assert_allclose(actual.readers, expected.readers, atol=1e-12)
    with pytest.raises(ValueError, match="calibration"):
        composition.conditional_write(source, target, cached, ~event, guard)
    with pytest.raises(ValueError, match="calibration"):
        composition.conditional_write(source, target, cached, event, guard, penalty=5)
    with pytest.raises(ValueError):
        composition.EventProjection.fit(x, event.astype(int))


def test_demo_has_no_prebuilt_set_and_does_not_share_mutations():
    case = demos.load_workshop()
    assert not case.workshop.readers[1].any()
    with pytest.raises(ValueError, match="workshop register"):
        case.compile(case.permit)
    case.workshop.readers[1] = 1
    assert not demos.load_workshop().workshop.readers[1].any()


def test_workshop_cli_changes_rule_and_preserves_output(tmp_path):
    out = tmp_path / "first.gguf"
    result = json.loads(run_example("workshop.py", "--output", out, cwd=tmp_path).stdout)
    assert result["matches_reference"] and result["sha256"] == demos.WORKSHOP_SHA256
    inverse = json.loads(run_example("workshop.py", "--invert", cwd=tmp_path).stdout)
    assert not inverse["matches_reference"] and inverse["sha256"] != result["sha256"]
    attempt = run_example("workshop.py", "--invert", "--output", out, cwd=tmp_path, check=False)
    assert attempt.returncode != 0
    assert hashlib.sha256(out.read_bytes()).hexdigest() == demos.WORKSHOP_SHA256


def test_replay_distinguishes_coupling_from_isolation(tmp_path):
    result = json.loads(run_example("measure_coupling.py", cwd=tmp_path).stdout)
    assert result["coupling"]["status"] == "verified"
    assert result["coupling"]["metrics"]["histories"] == 20
    assert result["coupling"]["metrics"]["slope"] == pytest.approx(1.389544)
    assert result["failed_controls"] == ["silent-source"]
