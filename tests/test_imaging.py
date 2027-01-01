"""Alignment, map construction, unmeasured cells and replay, on a small model with known answers."""

import numpy as np
import pytest

from aivudu import discovery, imaging, lab

WIDTH, BLOCKS = 6, 3
SITES = [f"l_out-{i}#0" for i in range(BLOCKS)]


class Toy:
    """Token 1 opens and token 2 closes a state held in coordinate 0, which every block adds to.

    The answer reads the state at the last block. Like llama.cpp, tracing gives the last block's
    output at the final token only.
    """

    def __init__(self):
        self.edits, self.passes, self.tokens, self.seconds, self.names = [], 0, 0, 0.0, []

    def want(self, names):
        self.names = list(names)

    def steer(self, edits):
        self.edits = list(edits)

    def run(self, ids, boundary=None):
        x = np.random.default_rng(0).normal(size=(9, WIDTH))[np.asarray(ids)]
        x[:, 0] = 0
        out = {}
        for i, site in enumerate(SITES):
            if i == 0:
                state = 0.0
                for t, k in enumerate(ids):
                    state = {1: 1.0, 2: -1.0}.get(k, state)
                    x[t, 0] = state
            else:  # Every later block passes a change forward in time
                x = x + 0.5 * np.vstack([np.zeros(WIDTH), x[:-1]])
            for name, v, add, _, when in self.edits:
                if name == site:
                    at = when.positions(boundary or len(ids), len(ids))
                    x[at] += add * v
            out[site] = x.copy()
        return out

    def trace(self, ids):
        rows = self.run(ids)
        self.passes += 1
        return {k: (v[-1] if k == SITES[-1] else v.ravel()) for k, v in rows.items() if k in self.names}

    def score(self, prefix, alternatives, *, prompt_length=None):
        self.passes += 1
        logp = []
        for a in alternatives:
            rows = self.run([*prefix, *a[:-1]], prompt_length)
            m = rows[SITES[-1]][-1, 0]
            logp.append([0.0] * (len(a) - 1) + [m if a[-1] == 7 else -m])
        last = {k: v[-1] for k, v in self.run(prefix, prompt_length).items() if k in self.names}
        return dict(logp=logp, rows=last)


def history(name, first, final, middle=(3,)):
    ids = [5, first, 4, *middle, final, 6]
    n = len(ids)
    return imaging.Trajectory(
        id=f"{name} {final}",
        pair=name,
        ids=ids,
        pieces=list(map(str, ids)),
        landmarks=dict(first=1, before=n - 3, after=n - 2, decision=n - 1),
        states=dict(first=first == 1, before=first == 1, after=final == 1, decision=final == 1),
        correct=7 if final == 1 else 8,
        incorrect=8 if final == 1 else 7,
    )


@pytest.fixture
def histories():
    middles = dict(a=(3,), b=(3, 0), c=(0, 3), d=(0,))
    return [history(p, *s, m) for p, m in middles.items() for s in ((2, 1), (1, 2))]


def test_landmarks_come_from_text_and_a_merged_boundary_is_refused():
    def encode(text):
        return [len(w) for w in text.split("|") if w]

    ids, pieces, at = imaging.locate(encode, "aa|b|cccc", dict(one=3, end=9))
    assert ids == [2, 1, 4] and at == dict(one=0, end=2) and "".join(pieces) == "aa|b|cccc"
    with pytest.raises(ValueError, match="token boundary"):
        imaging.locate(encode, "aa|b|cccc", dict(one=7))


def test_alignment_follows_landmarks_and_leaves_extra_tokens_unmatched():
    a, b = history("p", 2, 1, (3, 0)), history("p", 1, 2, (3,))
    found = imaging.align(a, b)
    assert found.tolist() == [0, 1, 2, -1, 3, 4, 5]
    assert all(found[a.landmarks[k]] == b.landmarks[k] for k in a.landmarks)


def test_alignment_refuses_different_landmarks():
    a = history("p", 2, 1)
    b = imaging.replace(a, landmarks=dict(only=1), states=dict(only=True))
    with pytest.raises(ValueError, match="landmarks"):
        imaging.align(a, b)


def test_capture_fills_the_final_block_from_prefixes(histories):
    toy, t = Toy(), histories[0]
    rows = imaging.capture(toy, t.ids, SITES)
    assert all(np.allclose(rows[s], x) for s, x in toy.run(t.ids).items())
    assert toy.passes == len(t.ids)


@pytest.mark.parametrize("sites", [SITES[:1], SITES[:-1]])
def test_capture_only_intermediate_blocks(histories, sites):
    toy, t = Toy(), histories[0]
    rows = imaging.capture(toy, t.ids, sites)
    assert list(rows) == sites
    expected = toy.run(t.ids)
    for site in sites:
        np.testing.assert_allclose(rows[site], expected[site], rtol=1e-6)
    assert toy.passes <= 2


def test_capture_one_token_needs_no_prefix_replay(histories):
    toy, ids = Toy(), histories[0].ids[:1]
    rows = imaging.capture(toy, ids, SITES)
    assert all(np.allclose(rows[s], x) for s, x in toy.run(ids).items())
    assert toy.passes == 1


def test_activity_is_scaled_by_block_and_the_first_token_is_unmeasured(histories):
    toy = Toy()
    rows = {t.id: imaging.capture(toy, t.ids, SITES) for t in histories}
    maps = imaging.activity(rows, histories, SITES)
    t = histories[0]
    x = rows[t.id][SITES[1]]
    assert np.isnan(maps["change"][t.id][:, 0]).all()
    assert maps["change"][t.id][1, 2] == pytest.approx(np.linalg.norm(x[2] - x[1]) / maps["scale"][SITES[1]])
    assert maps["distance"][t.id][0, 0] == 0  # The same token before any state
    assert maps["distance"][t.id][0, 1] > 0


def test_readout_never_uses_the_scored_pair():
    rng = np.random.default_rng(1)
    x, y, g = rng.normal(size=(8, 5)), np.tile([True, False], 4), np.repeat(list("abcd"), 2)
    scores, fits = imaging.readout(x, y, g, x, g)
    assert np.allclose(scores, discovery.held_out_scores(x, y, g))
    changed = x.copy()
    changed[:2] += 100
    assert np.allclose(imaging.readout(changed, y, g, x, g)[1]["a"]["direction"], fits["a"]["direction"])


def test_semantic_map_finds_the_state_and_marks_an_early_transfer_unmeasured(histories):
    toy = Toy()
    rows = {t.id: imaging.capture(toy, t.ids, SITES) for t in histories}
    maps = imaging.semantic(rows, histories, histories, SITES, origin="after")
    assert maps["auc"][0].tolist() == [1, 1, 1, 1]
    assert (maps["separation"][0] > np.abs(maps["null"][0]).max(1)).all()
    names = list(histories[0].landmarks)
    early = [names.index("first"), names.index("before")]
    assert np.isnan(maps["transfer"][:, early]).all() and np.isfinite(maps["transfer"][:, 2:]).all()


def test_causal_map_signs_the_push_against_the_local_state(histories):
    toy = Toy()
    rows = {t.id: imaging.capture(toy, t.ids, SITES) for t in histories}
    maps = imaging.semantic(rows, histories, histories, SITES, origin="after")
    out = imaging.causal(toy, histories, SITES, maps["fits"], rows, controls=4, cap=0.5)
    last = list(histories[0].landmarks).index("decision")
    assert (out["effect"][:, 2, last] < 0).all()  # Opposing the final state at the readout hurts
    assert np.allclose(out["effect"][:, 2, 0], 0)  # The last block never sees an earlier token
    assert (np.abs(out["effect"][:, 2, last]) > np.abs(out["control"][:, 2, last]).max(1)).all()
    share = out["strength"] / out["local_norm"]
    assert np.nanmax(share) <= 0.5 + 1e-9


def test_an_exhausted_budget_leaves_cells_unmeasured_not_zero(histories):
    toy = Toy()
    rows = {t.id: imaging.capture(toy, t.ids, SITES) for t in histories}
    fits = imaging.semantic(rows, histories, histories, SITES, origin="after")["fits"]
    left = iter([True] * 5 + [False] * 10000)
    out = imaging.causal(toy, histories, SITES, fits, rows, controls=2, proceed=lambda: next(left))
    done = np.isfinite(out["effect"])
    assert done.sum() == 5 and np.array_equal(done, np.isfinite(out["control"]).all(-1))


def test_a_degenerate_direction_is_excluded(histories):
    toy, flat = Toy(), {t.id: {s: np.ones((len(t.ids), WIDTH)) for s in SITES} for t in histories}
    fits = imaging.semantic(flat, histories, histories, SITES, origin="after")["fits"]
    out = imaging.causal(toy, histories, SITES, fits, flat, controls=2)
    assert np.isnan(out["effect"]).all() and out["excluded"] == out["effect"].size


def test_replay_check_compares_the_landed_push_and_two_reconstructions(histories):
    toy, t = Toy(), histories[0]
    push = lab.Edit(SITES[1], np.eye(WIDTH)[0], 2.0, schedule=imaging.at(t.landmarks["after"]))
    got = imaging.check_replay(toy, t, push, t.landmarks["after"])
    assert got["landing_error"] < 1e-9 and got["upstream_change"] == 0
    assert got["full"] == pytest.approx(got["split"])
    assert toy.edits == []


def test_grid_is_even_in_depth():
    assert imaging.spaced(range(23), 6) == [0, 4, 9, 13, 18, 22]
