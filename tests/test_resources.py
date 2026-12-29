import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from aivudu.latch import Register, discover_registers
from aivudu.resource_discovery import characterize, impulse_response
from aivudu.resources import (
    Cost,
    RegisterRequirements,
    ResourceMap,
    Target,
    overlap,
    verify_allocation,
    verify_path,
)

ROOT = Path(__file__).resolve().parents[1]
TARGET = Target("checkpoint", "quant", "runtime", "measurement")
REG = Register(34, 0, 1, 2)


def example():
    rows = {
        k: np.zeros((2, n), np.float32)
        for k, n in [
            ("gate", 32),
            ("beta_sigmoid", 32),
            ("conv_output_silu", 8192),
            ("final_output", 4096),
            ("q_conv_predelta", 2048),
            ("k_conv_predelta", 2048),
        ]
    }
    rows["kernel"] = np.ones((8192, 4))
    rows["kernel"][[REG.address, REG.address + 2048, 4096 + REG.channel], 3] = 5
    rows["state_predelta"] = np.zeros((4096, 128))
    rows["new_state"] = rows["state_predelta"].copy()
    rows["gate"][:, 1:] = -0.1
    rows["beta_sigmoid"][:] = 1
    rows["k_conv_predelta"][0, REG.address] = 1
    return rows


def test_distinguish_decay_from_overwrite_and_observation():
    row = example()
    c = discover_registers(REG.layer, [row])[0]
    assert c.register == REG
    stats, arrays = characterize(c, [row], (2, 16))
    assert stats["predicted_retention"]["2"]["decay_only"] == 1
    assert stats["predicted_retention"]["2"]["replay"]["mean"] == 0
    assert stats["predicted_retention"]["16"]["replay"] is None
    assert stats["installed_retention"] is None
    np.testing.assert_array_equal(arrays["residual"], [0.0, 0.0])
    assert impulse_response(REG, row, overwrite=(0, 3))[-1] == 1
    row["new_state"][REG.channel, REG.key] = 1
    with pytest.raises(ValueError, match="replay"):
        characterize(c, [row])


def add(g, r):
    return g.add(
        "register",
        asdict(r),
        mechanisms=["qwen4-lora"],
        metrics=dict(
            screen=dict(mean_log_decay=-0.0001, key_isolation=2, value_isolation=3),
            native_step={"rms": 0.02},
            native_occupancy={"rms": 0.04},
            rank=4,
            sequences=1,
        ),
    )


def test_hard_constraints_overlap_cost_and_unknowns(tmp_path):
    g = ResourceMap(TARGET, tmp_path)
    a = add(g, REG)
    other = add(g, replace(REG, head=16, value=2))
    third = add(g, replace(REG, layer=36))
    assert "shared_qk_address" in overlap(REG, g.nodes[other].register)
    req = RegisterRequirements()
    pick = g.available(req, [a])
    assert pick.chosen == third
    assert all("overlapping_writes" in r["failed"] for r in pick.rejected)
    failure = g.available(replace(req, max_rank=2, max_interference=0.01))
    assert failure.status == "infeasible" and not failure.feasible
    assert all({"rank", "disturbance"} <= set(r["failed"]) for r in failure.rejected)
    with pytest.raises(ValueError):
        failure.compile(None, None, None)
    assert g.available(replace(req, max_measured_loss=0.05)).chosen is None
    assert g.available(req, costs={a: Cost(5, 3), third: Cost(2, 2)}, max_passes=6).chosen == third
    g.record(a, third, "incompatible", adapter="native", metrics={}, evidence=["trial"])
    assert g.available(req, [a]).chosen is None


def test_path_scope_promotion_and_negative_control(tmp_path):
    g = ResourceMap(TARGET, tmp_path)
    a = add(g, REG)
    b = g.add("writer", dict(layer=37), adapter="test")
    assert g.discover_paths(a, b, adapter="test")[0].kind == "topological"
    req = RegisterRequirements(adapter="test", reachable=b, evidence="causal")
    assert not g.available(req).chosen
    g.record(a, b, "observational", adapter="test", metrics={}, evidence=["samples"], latency=0)
    assert not g.available(req).chosen
    args = dict(adapter="test", controls={}, evidence=["diagnostic"], condition="OPEN")
    rows = [
        dict(
            id=i,
            pre=[i, 0],
            patched=[10 - i, 0],
            post=[i, i],
            counterfactual=[10 - i, 10 - i],
            patch_checked=True,
        )
        for i in (0, 10)
    ]
    assert verify_path(g, a, b, pairs=rows[:1], **args).kind == "failed_path"
    with pytest.raises(ValueError):
        verify_path(g, a, b, pairs=[dict(rows[0], patched=[10, 1])], **args)
    assert verify_path(g, a, b, pairs=rows, **args).kind == "causal"
    assert g.available(req).chosen == a
    assert not g.paths(a, b, adapter="different")
    assert not g.available(replace(req, adapter="different")).chosen
    assert (
        "matched_path_intervention" in g.review(a, adapter="other", destination=b)["requested_measurements"]
    )


def test_persistence_hashes_and_scoped_validation(tmp_path):
    graph = ResourceMap(TARGET, tmp_path / "map")
    k = add(graph, REG)
    q = graph.add(
        "reader", {"layer": 34}, arrays={"axis": np.eye(2)}, metrics={"distances": {64: 1, 1024: 2}}
    )
    assert add(ResourceMap(TARGET, tmp_path), REG) == k
    graph.save()
    for field in asdict(TARGET):
        with pytest.raises(ValueError, match="stale"):
            ResourceMap.load(graph.directory, target=replace(TARGET, **{field: "other"}))
    g = ResourceMap.load(graph.directory, target=TARGET).export(tmp_path / "copy")
    with g.arrays(q) as d:
        np.testing.assert_array_equal(d["axis"], np.eye(2))
    (g.directory / (g.nodes[q].artifact + ".npz")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="artifact"):
        g.arrays(q)
    a = g.available(RegisterRequirements())
    assert a.status == "provisional"
    checks = dict(synthesis=True, causal=True, behavior=True, preservation=True)
    with pytest.raises(ValueError):
        verify_allocation(g, a, adapter="x", report="hash", checks={})
    assert verify_allocation(g, a, adapter="x", report="report", checks=checks).status == "verified"
    assert (
        verify_allocation(g, a, adapter="y", report="report", checks=dict(checks, causal=False)).status
        == "failed"
    )
    assert g.installations["x"]["allocation"]["status"] == "verified"
    index = graph.directory / "inventory.json"
    data = json.loads(index.read_text())
    data["resources"][0]["kind"] = "changed"
    index.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="integrity"):
        ResourceMap.load(graph.directory, target=TARGET)
