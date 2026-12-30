"""Opt-in Qwen4 tests. Run with the same environment as test_component_probe.py."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from aivudu import components as c
from aivudu import discovery, lab, probe, resources

DEVICE = os.getenv("AIVUDU_COMPONENT_DEVICE")
pytestmark = pytest.mark.skipif(not DEVICE, reason="needs Qwen4 and llama.cpp")


def test_aligned_probe(tmp_path):
    model = os.environ["AIVUDU_MODEL"]
    folder = Path(os.getenv("AIVUDU_COMPONENT_RUN", tmp_path)) / "aligned"
    commons = resources.ResourceMap(lab.target(model, directory=folder, device=DEVICE), folder)
    spec = discovery.Specification("aligned", "given", "missing", ["number"], [], {"digit": ("min", -1)})
    given = dict(id="given", turns=["The number is 7.\nWhat is the number?"])
    missing = dict(
        id="missing", turns=["There is no number available anywhere in this message.\nWhat is the number?"]
    )
    with probe.open_lab(model, device=DEVICE) as q:
        s = discovery.Session(spec, commons, q, provenance=dict(test="test_aligned_probe"))
        run = lab.Runner(s, slots=1, length=512, limit=3)
        token = q.encode("7")[0]
        state, conv = c.state(24, 5), c.convolution(24, 4096 + 5 * 128)
        head, attention = c.head(24, 5), c.head(27, 2)
        with run.align(
            given,
            missing,
            anchor="What is",
            watch=[24, 27],
            states=[state, conv],
            timeline=True,
            tokens=[token],
            generate=True,
        ) as pair:
            a, src, base = pair.alignment, pair.source, pair.base
            assert a.source != a.recipient and a.length == a.reply == len(base.timeline)
            print(DEVICE, a, "given", src.logp[token], "missing", base.logp[token])
            same = pair.branch(
                transplant={k: base.donor(k) for k in (state, conv)},
                events={0: {c.route(24): base.route_donor(24, weights="donor")}},
            )
            assert not same.mismatches(base, check_intervention=False)
            assert same.exposure[c.route(24)] == "identical"
            st = pair.transplant(state)
            fresh = pair.branch(transplant={state: src.donor(state)}, mode="split")
            assert not st.mismatches(fresh)
            cv = pair.transplant(conv)
            for k, arm, other in [(state, st, conv), (conv, cv, state)]:
                assert arm.memory[k].delta > 0 and arm.memory[other].delta == 0
                np.testing.assert_array_equal(arm.memory[k].applied, src.memory[k].before)
                difference = np.linalg.norm(arm.memory[state].end - base.memory[state].end)
                assert difference > 0
                print(
                    k, "injected", arm.memory[k].delta, "end distance", difference, "score", arm.logp[token]
                )
            selection = pair.reroute(24, weights="recipient")
            weighted = pair.reroute(24, weights="donor")
            new = 0
            for i in pair.offsets:
                p, r = a.positions(i)
                donor = src.at(24, position=p)
                native = base.at(24, position=r)
                selected, forced = (arm.at(24, position=r) for arm in (selection, weighted))
                assert selected.original_route == forced.original_route == native.route
                assert selected.route == forced.route == donor.route
                assert selected.recipient_weights == forced.recipient_weights
                for index in donor.route:
                    site = c.expert(24, index)
                    x, y, z = (row.writes[site] for row in (selected, forced, donor))
                    assert y.weight == z.weight
                    np.testing.assert_allclose(x.vector / x.weight, y.vector / y.weight, atol=1e-6, rtol=1e-5)
                    if index not in native.route:
                        new += 1
                        assert not np.allclose(y.vector, z.vector)
                    else:
                        original = native.writes[site]
                        np.testing.assert_allclose(
                            x.vector / x.weight, original.vector / original.weight, atol=1e-6, rtol=1e-5
                        )
            assert new > 0
            recruited = c.expert(24, min(set(src.at(24).route) - set(base.at(24).route)))
            joint = pair.branch(
                events={0: {c.route(24): src.route_donor(24, weights="recipient"), recruited: 0}}
            )
            assert joint.exposure[recruited] == "changed"
            assert joint.at(24).writes[recruited].after == 0
            print("new slots", new, "selected", selection.logp[token], "weighted", weighted.logp[token])
            assert not pair.branch().mismatches(base)
            output = pair.transfer(head)
            assert len(output.events) == a.length
            print("outputs", output.logp[token])
            assay = discovery.Assay("digit", "1", "nats", lambda case, row: row["next_logp"][token])
            ranking = pair.rank([head, attention], assay, offsets=[0], norm_tolerance=0.5, trace_token=token)
            for k, row in ranking.rows.items():
                assert len(row["trace"]) == a.length - 1
                assert row["missing_peers"] == 0
                print(
                    k,
                    {
                        j: row[j]
                        for j in [
                            "necessity",
                            "sufficiency",
                            "specificity",
                            "conditional",
                            "persistence",
                            "at_horizon",
                        ]
                    },
                )

        # Check the pre-update layout against ordinary prefix traces, independently of branching.
        q.context(slots=1, length=512, hooked=True)
        q.steer([])
        name = "new_state-24#0"
        q.want([name])

        def bank(case, arm):
            raw = q.trace(run.prompt(case)[0][: arm.position])[name].ravel()
            np.testing.assert_array_equal(raw[5 * 128 * 128 : 6 * 128 * 128], arm.memory[state].before)
            return raw

        expected = bank(missing, base).copy()
        expected[5 * 128 * 128 : 6 * 128 * 128] = bank(given, src)[5 * 128 * 128 : 6 * 128 * 128]
        banks = commons.records[st.run.id].result["banks"]
        assert (
            next(x["applied"] for x in banks if x["bank"] == "state-24")
            == hashlib.sha256(expected).hexdigest()
        )

        # Check the recipient policy against the router's full distribution.
        with run.align(
            given, missing, anchor="What is", watch=[24], offsets=[a.length - 1], mode="full"
        ) as pair:
            last = pair.reroute(24, weights="recipient").at(24, position=a.recipient + a.length - 1)
        q.context(slots=1, length=512, hooked=True)
        name = "ffn_moe_probs-24#0"
        q.want([name])
        probs = q.trace(run.prompt(missing)[0])[name].reshape(-1, 256)[-1, list(last.route)]
        np.testing.assert_allclose(last.recipient_weights, probs / probs.sum(), atol=1e-6, rtol=1e-5)

        small = [c.state(24, 5, 0, 0), c.state(24, 5, 1), c.convolution(24, 4736, 1)]
        with run.align(missing, given, anchor="What is", states=small) as pair:
            reverse = pair.transplant(*small)
            for k in small:
                assert reverse.memory[k].delta > 0
                np.testing.assert_array_equal(reverse.memory[k].applied, pair.source.memory[k].before)
            assert not pair.branch().mismatches(pair.base)
