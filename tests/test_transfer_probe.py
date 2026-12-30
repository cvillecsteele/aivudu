"""Additional opt-in Qwen4 checks. Same environment as test_component_probe.py."""

import os
from pathlib import Path

import numpy as np
import pytest

from aivudu import components as c
from aivudu import discovery, lab, probe, resources, schedule

DEVICE = os.getenv("AIVUDU_COMPONENT_DEVICE")
pytestmark = pytest.mark.skipif(not DEVICE, reason="needs Qwen4 and llama.cpp")


def test_transfers(tmp_path):
    model = os.environ["AIVUDU_MODEL"]
    folder = Path(os.getenv("AIVUDU_COMPONENT_RUN", tmp_path)) / "transfers"
    target = lab.target(model, directory=folder, device=DEVICE)
    commons = resources.ResourceMap(target, folder)
    spec = discovery.Specification(
        "transfers", "prefer larger", "prefer smaller", ["comparison"], [], {"logp": ("min", -1)}
    )
    with probe.open_lab(model, device=DEVICE) as q:
        s = discovery.Session(spec, commons, q, provenance=dict(test="test_transfers"))
        run = lab.Runner(s, slots=1, length=512, limit=4)
        token = q.encode("11")[0]
        case = dict(id="larger", turns=["Which is larger, 11 or 3?"])
        other = dict(id="smaller", turns=["Which is smaller, 11 or 3?"])
        settings = dict(mode="full", watch=[24, 27, 39], vectors=True, tokens=[token], generate=True)
        head, attention, shared = c.head(24, 5), c.head(27, 2), c.shared(24)
        with run.history(other, max_bytes=0) as h:
            source = h.branch(**settings)
        with run.history(case, max_bytes=0) as h:
            base = h.branch(**settings)
            common = set(base.at(24).route) & set(source.at(24).route)
            assert common
            expert = c.expert(24, min(common))
            sites = (head, attention, expert, shared)
            same = h.branch({k: base.donor(k) for k in sites}, **settings)
            assert set(same.exposure.values()) == {"identical"}
            assert not same.mismatches(base, check_intervention=False)
            changed = h.branch({head: source.donor(head)}, **settings)
            assert changed.exposure[head] == "replaced"
            assert changed.logp[token] != base.logp[token]
            assert commons.records[changed.run.id].parents == [h.id, source.run.id]
            for site in (attention, expert, shared):
                arm = h.branch({site: source.donor(site)}, **settings)
                layer = arm.at(site.layer)
                assert layer.writes[site].after == pytest.approx(source.at(site.layer).writes[site].norm)
                assert arm.exposure[site] == "replaced"
                if site == expert:
                    assert layer.route == base.at(24).route
                    assert layer.writes[site].weight == base.at(24).writes[site].weight
                print(site, "transfer delta", arm.logp[token] - base.logp[token])
            assay = discovery.Assay("first digit", "1", "nats", lambda case, row: row["next_logp"][token])
            panel = h.compare({head: 0, attention: 0}, assay, peers=1, seed=7, norm_tolerance=0.5, **settings)
            assert commons.records[panel.id].status == "observational"
            assert panel.base.run.rows == base.run.rows
            assert len(panel.controls[head]) == len(panel.controls[attention]) == 1
            assert panel.report["interaction"] == pytest.approx(
                panel.joint.logp[token]
                - panel.singles[head].logp[token]
                - panel.singles[attention].logp[token]
                + base.logp[token]
            )
            print(
                DEVICE,
                "full baseline",
                base.logp[token],
                "head transfer",
                changed.logp[token],
                "singles",
                [r["effect"] for r in panel.report["sites"]],
                "joint",
                panel.report["joint_effect"],
                "interaction",
                panel.report["interaction"],
            )
            print(
                "matched",
                [
                    (i["site"]["index"], i["norm_error"], i["effect"])
                    for r in panel.report["sites"]
                    for i in r["candidates"]
                    if i["selected"]
                ],
            )
        # Independent full execution via the pre-existing generic steering API.
        # Erase each coordinate with a unit projection, then add the donor exactly.
        ids, boundary = run.prompt(case)
        name = "final_output-24#0"
        start = head.index * 128
        edits = []
        for i in range(start, start + 128):
            axis = np.zeros(4096, dtype="f4")
            axis[i] = 1
            edits.append((name, axis, 0, -1, schedule.prompt_last))
        add = np.zeros(4096, dtype="f4")
        add[start : start + 128] = source.at(24).writes[head].vector
        q.steer([*edits, (name, add, 1, 0, schedule.prompt_last)])

        # Compare using exactly the same graph boundaries, including integer
        # routes. Also record what happens when the reference observes less.
        def reference(watch):
            q.want(watch)
            result = q.score(ids, [[token]], prompt_length=boundary)
            return result["rows"], result["logp"][0][0]

        minimal, minimal_score = reference([name])
        watch = [
            f"{node}-{layer}#0"
            for layer in settings["watch"]
            for node in (
                "attn_gated" if layer % 4 == 3 else "final_output",
                "ffn_moe_topk",
                "ffn_moe_weights_norm",
                "ffn_moe_weighted",
                "ffn_shexp_gated",
                "ffn_moe_out",
            )
        ]
        observed, logp = reference(watch)
        print("reference minimal/matched", minimal_score, logp)
        expected = np.concatenate([base.at(24).writes[c.head(24, i)].vector for i in range(32)])
        expected[start : start + 128] = add[start : start + 128]
        np.testing.assert_array_equal(minimal[name], expected)
        np.testing.assert_array_equal(observed[name], expected)
        for layer in settings["watch"]:
            np.testing.assert_array_equal(observed[f"ffn_moe_topk-{layer}#0"], changed.at(layer).route)
        assert changed.logp[token] == pytest.approx(logp, abs=1e-4)
        assert (
            q.generate([ids], run.limit, prompt_lengths=[boundary])[0]["out"] == changed.run.rows[0]["tokens"]
        )
        # Change the same head twice. Supply the same text to every arm.
        with run.history(dict(case, prefix="11")) as h:
            p = h.position
            options = dict(watch=[24], later={p + 1: [24], p + 2: [24, 27]}, vectors=True, tokens=[token])
            clean = h.branch(**options)
            # Removing the gated output does not change this head's own state.
            control = h.branch(
                {head: 0}, events={p + 1: {head: clean.donor(head, position=p + 1)}}, **options
            )
            assert control.events[p + 1, head] == "identical"
            edits = {p + 1: {head: clean.donor(head, position=p), shared: 0.5}}
            arm = h.branch({head: 0}, events=edits, **options)
            assert arm.events == {(p, head): "changed", (p + 1, head): "replaced", (p + 1, shared): "changed"}
            assert arm.at(24, position=p + 2).writes[head].scale == 1
            assert not arm.mismatches(h.branch({head: 0}, events=edits, mode="split", **options))
            assert not clean.mismatches(h.branch(**options))
            print("later head delta", arm.at(24, position=p + 1).writes[head].delta)
        print("passes/tokens/seconds", q.passes, q.tokens, q.seconds)
