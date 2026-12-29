"""General evidence in the commons, and applicability across tool versions."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from aivudu.resources import Evidence, ResourceMap, Target

ROOT = Path(__file__).resolve().parents[1]
TARGET = Target("checkpoint", "quant", "runtime", "measurement")


def association(**changes):
    fields = dict(
        kind="association",
        status="observational",
        subject=dict(site="residual", layer=20, concept="politeness"),
        conditions=dict(split="discovery", contexts=12),
        result=dict(auc=0.9),
        uncertainty=dict(auc95=[0.8, 0.97]),
        cost=dict(activity="capture", passes=12, tokens=300, seconds=4.5),
        provenance=dict(run="r1"),
    )
    return Evidence(**(fields | changes))


def test_records_need_no_register_and_round_trip(tmp_path):
    g = ResourceMap(TARGET, tmp_path)
    a = g.log(association(), arrays={"direction": np.eye(3)})
    b = g.log(
        association(
            kind="response",
            status="failed",
            intervention=dict(operation="add", strength=[0, 1, 2], position="all"),
            result=dict(changed=[0, 0, 0]),
            parents=[a],
            cost=dict(activity="intervention", passes=3, tokens=30, seconds=1),
        )
    )
    g.save()
    loaded = ResourceMap.load(tmp_path, target=TARGET)
    assert loaded.records == g.records and not loaded.nodes
    with loaded.record_arrays(a) as d:
        np.testing.assert_array_equal(d["direction"], np.eye(3))
    assert [k for k, _ in loaded.find(status="failed")] == [b]
    assert [k for k, _ in loaded.find(subject=dict(layer=20))] == [a, b]
    assert loaded.costs()["intervention"] == dict(records=1, passes=3, tokens=30, seconds=1)
    exported = g.export(tmp_path / "copy")
    with exported.record_arrays(a) as d:
        assert d["direction"].shape == (3, 3)


def test_causal_claims_need_an_intervention_and_a_control():
    with pytest.raises(ValueError, match="intervention"):
        association(status="causal")
    with pytest.raises(ValueError, match="control"):
        association(status="causal", intervention=dict(operation="add"))
    association(status="causal", intervention=dict(operation="add"), controls=dict(random=0.0))
    with pytest.raises(ValueError):
        association(kind="vibes")
    with pytest.raises(ValueError):
        association(status="probably")


def test_frozen_results_cannot_feed_discovery(tmp_path):
    g = ResourceMap(TARGET, tmp_path)
    frozen = g.log(association(conditions=dict(split="verification")))
    with pytest.raises(ValueError, match="verification"):
        g.log(association(parents=[frozen]))
    assert g.find(split="discovery") == []
    with pytest.raises(KeyError):
        g.log(association(parents=["missing"]))


def test_request_reuse_is_exact(tmp_path):
    g = ResourceMap(TARGET, tmp_path)
    request = dict(operation="capture", layers=[1, 2])
    assert g.reuse(request) is None
    k = g.log(association(request=request))
    assert g.reuse(request) == k
    assert g.reuse(dict(request, layers=[1])) is None


def test_applicability_separates_history_from_current_use(tmp_path):
    g = ResourceMap(TARGET, tmp_path)
    k = g.log(association())
    g.save()
    now = replace(TARGET, measurement="new tool")
    with pytest.raises(ValueError, match="stale"):
        ResourceMap.load(tmp_path, target=now)
    old = ResourceMap.history(tmp_path)
    assert old.target == TARGET and k in old.records
    assert old.applicability(TARGET)["status"] == "current"
    assert old.applicability(now) == dict(status="revalidate", differs=["measurement"])
    assert old.applicability(replace(now, checkpoint="other"))["status"] == "different_model"
    # Importing keeps the original identity, so a new tool never claims old measurements.
    fresh = ResourceMap(now, tmp_path / "new")
    fresh.include(old, k)
    assert fresh.records[k].target == vars(TARGET)
    assert fresh.applicability(now, k)["status"] == "revalidate"
