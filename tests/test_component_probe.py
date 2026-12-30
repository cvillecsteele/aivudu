"""Opt in with AIVUDU_COMPONENT_DEVICE=cpu or gpu and AIVUDU_MODEL=first-shard.gguf."""

import os
from pathlib import Path

import numpy as np
import pytest

from aivudu import components as c
from aivudu import discovery, lab, probe, resources, schedule

DEVICE = os.getenv("AIVUDU_COMPONENT_DEVICE")
pytestmark = pytest.mark.skipif(not DEVICE, reason="needs Qwen4 and llama.cpp")


def test_component_probe(tmp_path):
    model = os.environ["AIVUDU_MODEL"]
    folder = Path(os.getenv("AIVUDU_COMPONENT_RUN", tmp_path))
    target = lab.target(model, directory=folder, device=DEVICE)
    commons = resources.ResourceMap(target, folder)
    spec = discovery.Specification("components", "score", "reply", ["comparison"], [], {"score": ("min", 1)})
    case = dict(id="comparison", turns=["Which is larger, 11 or 3?"])
    with probe.open_lab(model, device=DEVICE) as q:
        session = discovery.Session(spec, commons, q, provenance=dict(test="test_component_probe"))
        run = lab.Runner(session, slots=1, length=512, limit=4)
        ids, boundary = run.prompt(case)
        token = q.encode("11")[0]
        settings = dict(watch=[24, 27, 39], tokens=[token], vectors=True, generate=True)
        with run.history(case) as h:
            assert h.snapshot_bytes > 0
            with pytest.raises(RuntimeError, match="active history"):
                q.steer([])
            base = h.branch(**settings)
            expert = c.expert(24, base.at(24).route[1])
            head = c.head(27, 2)
            print(DEVICE, "prefix tokens/bytes", h.position, h.snapshot_bytes, "expert", expert.index)
            assert base.reused_tokens == h.position == boundary - 1
            assert base.run.rows[0]["tokens"][0] == base.best
            assert base.at(27).writes[head].vector.shape == (256,)
            assert base.at(24).writes[c.head(24, 5)].vector.shape == (128,)
            assert not base.mismatches(h.branch(mode="split", **settings))
            sham = h.branch({expert: 1, head: 1}, **settings)
            assert sham.run.rows == base.run.rows
            half = h.branch({expert: 0.5}, **settings)
            assert half.at(24).writes[expert].after == pytest.approx(base.at(24).writes[expert].norm / 2)
            a = h.branch({expert: 0}, **settings)
            b = h.branch({head: 0}, **settings)
            both = h.branch({head: 0, expert: 0}, **settings)
            for arm in a, b, both:
                assert arm.logp[token] != base.logp[token]
                assert set(arm.exposure.values()) == {"changed"}
                assert all(arm.at(k.layer).writes[k].after == 0 for k in arm.exposure)
                assert arm.at(24).route == base.at(24).route
                for k, w in base.at(24).writes.items():
                    np.testing.assert_array_equal(w.vector, arm.at(24).writes[k].vector)
            assert not both.mismatches(h.branch({expert: 0, head: 0}, mode="split", **settings))
            assert not base.mismatches(h.branch(**settings))
            diff = a.differences(base)[h.position, 27]
            assert any(diff["norm_delta"].values())
            print(
                "base, half, A, B, AB logp",
                [x.logp[token] for x in (base, half, a, b, both)],
                "route +/-",
                diff["added"],
                diff["removed"],
            )
            absent = c.expert(24, next(i for i in range(256) if i not in base.at(24).route))
            miss = h.branch({absent: 0}, **settings)
            assert miss.exposure[absent] == "unrouted" and miss.run.rows == base.run.rows
            full = h.branch(mode="full", **settings)
            print("split vs full", base.mismatches(full)[:4], "full logp", full.logp[token])
            slot = 1
            site = c.expert(24, full.at(24).route[slot])
            arms = {scale: h.branch({site: scale}, mode="full", **settings) for scale in (1, 0.5, 0)}
        # Independent reference. Project one normalized routing weight before
        # multiplication via the original scheduled Edit path. No renormalization.
        assert q.generate([ids], run.limit)[0]["out"] == full.run.rows[0]["tokens"]
        q.want(["ffn_moe_out-24#0", "result_output#0"])
        for scale, arm in arms.items():
            edit = lab.Edit(
                "ffn_moe_weights_norm-24#0",
                np.eye(8)[slot],
                1 - scale,
                operation="project",
                schedule=schedule.prompt_last,
            )
            q.steer([edit.probe()])
            rows = q.score(ids, [], prompt_length=boundary)["rows"]
            z = rows["result_output#0"].astype(float)
            logp = z[token] - z.max() - np.log(np.exp(z - z.max()).sum())
            assert arm.logp[token] == pytest.approx(logp, abs=1e-4)
            expected = (
                sum(
                    w.vector * w.scale
                    for k, w in full.at(24).writes.items()
                    if k.kind == "expert" and k != site
                )
                + full.at(24).writes[site].vector * scale
            )
            np.testing.assert_allclose(rows["ffn_moe_out-24#0"], expected, rtol=1e-5, atol=1e-6)
            reply = q.generate([ids], run.limit, prompt_lengths=[boundary])[0]
            assert reply["out"] == arm.run.rows[0]["tokens"]
        # The very next supplied token is a readout, not a second edit.
        with run.history(dict(case, prefix="11")) as h:
            recurrent, shared = c.head(24, 5), c.shared(24)
            options = dict(watch=[24], later={h.position + 1: [24, 27]}, tokens=[token])
            base = h.branch(**options)
            changes = {recurrent: 0.5, shared: 0}
            arm = h.branch(changes, **options)
            assert not arm.mismatches(h.branch(changes, mode="split", **options))
            assert arm.at(24).writes[recurrent].after == pytest.approx(base.at(24).writes[recurrent].norm / 2)
            assert arm.at(24).writes[shared].after == 0
            assert arm.at(24, position=h.position + 1).writes[shared].scale == 1
            assert any(arm.differences(base)[h.position + 1, 27]["norm_delta"].values())
        print("probe passes/tokens/seconds", q.passes, q.tokens, q.seconds)
        # A second edit must resolve IDs against the route produced by the first.
        with run.history(case) as h:
            observed = h.branch({expert: 0}, watch=[27], vectors=True)
            responding = c.expert(27, (diff["added"] or observed.at(27).route)[0])
            joint = h.branch({expert: 0, responding: 0}, vectors=True)
            assert joint.at(27).route == observed.at(27).route
            assert joint.exposure[responding] == "changed"
            assert joint.at(27).writes[responding].after == 0
            np.testing.assert_array_equal(
                joint.at(27).writes[responding].vector, observed.at(27).writes[responding].vector
            )
        with pytest.raises(RuntimeError, match="prefix needs"), run.history(case, max_bytes=1):
            pass
        with run.history(case, max_bytes=0) as h:
            assert not h.snapshot_bytes
            assert h.branch(mode="full", **settings).run.rows == full.run.rows
