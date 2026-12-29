"""Check the standalone discovery and deployment examples without a model."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_discovery_examples_load(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    import first_experiment
    import screen_to_adapter

    assert set(first_experiment.CASES) == {"preferred", "written"}
    assert len(first_experiment.writer().edits) == 3
    for split in ("discovery", "development"):
        rows = screen_to_adapter.cases(split)
        assert rows and all(len(r["continuations"]) == 2 for r in rows)


def test_offline_adapters_match(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    import governor_rebuild as gov
    import spelling_rebuild as spelling

    manifest = json.loads((gov.RESULTS / "manifest.json").read_text())
    assert hashlib.sha256(gov.rebuild()).hexdigest() == manifest["hashes"]["D.gguf"]
    seal = json.loads((spelling.RESULTS / "seal.json").read_text())
    assert hashlib.sha256(spelling.rebuild("soft-0.3")).hexdigest() == seal["adapters"]["soft-0.3"]
