"""Co-registered activity, readout and causal maps of a whole model along token trajectories.

Nothing here knows about a task. A Trajectory gives fixed tokens, named landmarks, the state in
force at each landmark and the two answers to compare. The model is any probe client with
the want, steer, trace and score methods of examples/discovery_probe.py.
Every map holds NaN where nothing was measured. A measured zero stays zero.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from .discovery import control_labels
from .governor import pair_auc
from .lab import Edit
from .schedule import Schedule, pulse

__all__ = ["Trajectory", "activity", "align", "at", "capture", "causal", "check_replay", "locate"]
__all__ += ["margin", "opposing", "readout", "replace", "semantic", "spaced"]


@dataclass(frozen=True)
class Trajectory:
    """One history. Matched histories share a pair name. correct and incorrect are answer tokens."""

    id: str
    pair: str
    ids: Sequence[int]
    pieces: Sequence[str]
    landmarks: Mapping[str, int]
    states: Mapping[str, bool]
    correct: int
    incorrect: int

    def __post_init__(self):
        at = list(self.landmarks.values())
        if not at or at != sorted(set(at)) or at[0] < 0 or at[-1] >= len(self.ids):
            raise ValueError("landmarks must be distinct token positions in order")
        if set(self.states) != set(self.landmarks) or len(self.pieces) != len(self.ids):
            raise ValueError("each landmark needs a state and each token its text")
        if self.correct == self.incorrect:
            raise ValueError("the two answers need different tokens")


def locate(encode: Callable, text: str, ends: Mapping[str, int]):
    """Token IDs, the text of each token, and the last token before each character offset in ends."""
    ids, cuts = encode(text), {0: 0}
    for k in range(1, len(text) + 1):
        head = encode(text[:k])
        if head == ids[: len(head)]:
            cuts[len(head)] = k
    pieces, start = [], 0
    for n in range(1, len(ids) + 1):
        stop = cuts.get(n, start)  # A token that ends inside a character shows no text of its own
        pieces.append(text[start:stop])
        start = stop
    where = {k: n for n, k in cuts.items()}
    if any(e not in where for e in ends.values()):
        raise ValueError("a landmark does not fall on a token boundary")
    return ids, pieces, {name: where[e] - 1 for name, e in ends.items()}


def align(a: Trajectory, b: Trajectory) -> np.ndarray:
    """For each token of a, the corresponding token of b, or -1.

    Landmarks always correspond. Between two landmarks, tokens are matched from the start while they
    are identical and then from the end, so a length difference leaves unmatched tokens in between.
    """
    if list(a.landmarks) != list(b.landmarks):
        raise ValueError("matched histories need the same landmarks")
    out = np.full(len(a.ids), -1)
    ends = [(*x,) for x in zip(a.landmarks.values(), b.landmarks.values(), strict=True)]
    ends.append((len(a.ids) - 1, len(b.ids) - 1))
    i = j = 0
    for p, q in ends:
        n, m = p + 1 - i, q + 1 - j
        if n == m:
            out[i : p + 1] = np.arange(j, q + 1)
        else:
            head = 0
            while head < min(n, m) - 1 and a.ids[i + head] == b.ids[j + head]:
                head += 1
            tail = min(n, m) - head
            out[i : i + head] = np.arange(j, j + head)
            out[p + 1 - tail : p + 1] = np.arange(q + 1 - tail, q + 1)
        i, j = p + 1, q + 1
    return out


def capture(lab, ids: Sequence[int], sites: Sequence[str]) -> dict[str, np.ndarray]:
    """Every site at every token of the unedited model.

    llama.cpp computes the last block and the final representation only where it needs logits.
    Those sites are read at the end of every prefix instead, one pass each.
    """
    lab.steer([])
    lab.want(sites)
    try:
        got, n = lab.trace(ids), len(ids)
        if set(got) != set(sites):
            raise ValueError("the model did not produce every requested site")
        # A flat trace may contain one row or n rows. Measure each width on a single token.
        first = got if n == 1 else lab.score(ids[:1], [[ids[0]]])["rows"]
        rows, late = {}, []
        for site in sites:
            width = first[site].size
            if not width or got[site].size not in (width, n * width):
                raise ValueError(f"unexpected trace size for {site}")
            rows[site] = np.array(got[site], "<f4").reshape(-1, width)
            if len(rows[site]) != n:
                late.append(site)
        if late:
            lab.want(late)
            ends = [first]
            ends.extend(lab.score(ids[:k], [[ids[0]]])["rows"] for k in range(2, n))
            for site in late:
                rows[site] = np.vstack([*(e[site] for e in ends), rows[site]])
        return rows
    finally:
        lab.want([])


def partners(trajectories):
    out = {}
    for t in trajectories:
        others = [u for u in trajectories if u.pair == t.pair and u.id != t.id]
        if len(others) != 1:
            raise ValueError("each history needs exactly one match")
        out[t.id] = others[0]
    return out


def activity(rows, trajectories, sites):
    """Change from the preceding token, and distance to the matched history, by site and token.

    Both are divided by the site's scale, the median norm over every token but the first of each
    history. The first token has no predecessor and an extreme norm in many models.
    """
    scale = {
        s: float(np.median(np.concatenate([np.linalg.norm(rows[t.id][s][1:], axis=1) for t in trajectories])))
        for s in sites
    }
    change, distance, match = {}, {}, partners(trajectories)
    for t in trajectories:
        u, there = match[t.id], align(t, match[t.id])
        change[t.id], distance[t.id] = (np.full((len(sites), len(t.ids)), np.nan) for _ in range(2))
        for i, s in enumerate(sites):
            x, y = rows[t.id][s], rows[u.id][s]
            change[t.id][i, 1:] = np.linalg.norm(np.diff(x, axis=0), axis=1) / scale[s]
            ok = there >= 0
            distance[t.id][i, ok] = np.linalg.norm(x[ok] - y[there[ok]], axis=1) / scale[s]
    return dict(change=change, distance=distance, scale=scale)


def readout(x, labels, pairs, test, test_pairs):
    """Score test rows on mean-difference directions fitted without each row's own pair.

    Returns the scores, and for each test pair its direction, midpoint and median projection gap
    between the two histories of a fitted pair. Pairs that were never fitted get the full fit.
    """
    x, y, g, test = np.asarray(x, float), np.asarray(labels, bool), np.asarray(pairs), np.asarray(test, float)
    scores, fits = np.zeros(len(test)), {}
    for k in dict.fromkeys(test_pairs):
        use = g != k
        a, b = x[use & y].mean(0), x[use & ~y].mean(0)
        v = (a - b) / max(np.linalg.norm(a - b), 1e-12)
        gaps = [(x[(g == p) & y].mean(0) - x[(g == p) & ~y].mean(0)) @ v for p in np.unique(g[use])]
        fits[k] = dict(direction=v, middle=(a + b) / 2, gap=float(np.median(gaps)))
        own = np.asarray(test_pairs) == k
        scores[own] = (test[own] - fits[k]["middle"]) @ v
    return scores, fits


def semantic(rows, fitted, tested, sites, *, origin, shuffles=16, seed=0):
    """How well the state in force can be read at each site and landmark, on histories left out of the fit.

    transfer applies the direction fitted at the origin landmark to later ones. It is unmeasured
    before the origin. null refits with labels shuffled within pairs.
    """
    marks = list(fitted[0].landmarks)
    shape, start = (len(sites), len(marks)), marks.index(origin)
    out = {k: np.full(shape, np.nan) for k in ("separation", "auc", "transfer", "transfer_auc")}
    out["null"], out["null_auc"] = (np.full((*shape, shuffles), np.nan) for _ in range(2))
    out["scores"], out["transfer_scores"] = (np.full((*shape, len(tested)), np.nan) for _ in range(2))
    fits, pairs, asked = {}, [t.pair for t in fitted], [t.pair for t in tested]

    def stack(group, site, mark):
        return np.stack([rows[t.id][site][t.landmarks[mark]] for t in group]).astype(float)

    def judge(s, truth):
        return s[truth].mean() - s[~truth].mean(), pair_auc(s[truth], s[~truth])

    for i, s in enumerate(sites):
        for j, m in enumerate(marks):
            x, test = stack(fitted, s, m), stack(tested, s, m)
            y, truth = (np.array([t.states[m] for t in g]) for g in (fitted, tested))
            score, fits[s, m] = readout(x, y, pairs, test, asked)
            size = np.median(np.linalg.norm(test, axis=1))
            out["scores"][i, j] = score / size
            out["separation"][i, j], out["auc"][i, j] = judge(score / size, truth)
            for k, z in enumerate(control_labels(y, pairs, count=shuffles, seed=seed)):
                wrong = readout(x, z, pairs, test, asked)[0] / size
                out["null"][i, j, k], out["null_auc"][i, j, k] = judge(wrong, truth)
            if j >= start:
                y0 = np.array([t.states[origin] for t in fitted])
                moved = readout(stack(fitted, s, origin), y0, pairs, test, asked)[0] / size
                # Centered here, since the overall level of a projection drifts between landmarks
                out["transfer_scores"][i, j] = moved - moved.mean()
                out["transfer"][i, j], out["transfer_auc"][i, j] = judge(moved, truth)
    return dict(out, fits=fits)


def spaced(blocks: Sequence[int], count: int) -> list[int]:
    """Blocks evenly spaced in depth, including the first and the last."""
    blocks = list(blocks)
    return [blocks[round(i)] for i in np.linspace(0, len(blocks) - 1, count)]


def at(position: int) -> Schedule:
    """One token of a fixed history."""
    return pulse("prompt", position, 1)


def margin(lab, t: Trajectory, edits=()) -> float:
    """log P(correct) - log P(incorrect) after the whole history, replayed from an empty cache."""
    lab.steer([e.probe() for e in edits])
    good, bad = lab.score(t.ids, [[t.correct], [t.incorrect]], prompt_length=len(t.ids))["logp"]
    return good[0] - bad[0]


def opposing(t: Trajectory, site, landmark, fits, rows, *, cap=0.05) -> tuple[Edit | None, float]:
    """A push against the state in force at a landmark, and the local norm. None if it has no size.

    Its size is half the median projection gap of the fitted pairs, at most cap times the local norm.
    """
    fit, position = fits[site, landmark][t.pair], t.landmarks[landmark]
    norm = float(np.linalg.norm(rows[t.id][site][position]))
    size = min(fit["gap"] / 2, cap * norm)
    if not size > 1e-6 * norm:
        return None, norm
    return Edit(site, fit["direction"], -size if t.states[landmark] else size, schedule=at(position)), norm


def causal(lab, trajectories, sites, fits, rows, *, controls=8, cap=0.05, seed=0, proceed=None):
    """Change in the final answer margin after one push at one site and landmark, for each history.

    The push comes from opposing. The controls are random directions of the same size, fixed by seed
    and shared by all histories. proceed is asked before each cell. Once it returns False the
    remaining cells stay NaN.
    """
    marks = list(trajectories[0].landmarks)
    shape = (len(trajectories), len(sites), len(marks))
    out = {k: np.full(shape, np.nan) for k in ("effect", "strength", "local_norm")}
    out["control"], excluded = np.full((*shape, controls), np.nan), 0
    rng = np.random.default_rng(seed)
    width = rows[trajectories[0].id][sites[0]].shape[1]
    random = rng.normal(size=(len(sites), len(marks), controls, width))
    lab.want([])
    base = np.array([margin(lab, t) for t in trajectories])
    going = True
    for n, t in enumerate(trajectories):
        for i, s in enumerate(sites):
            for j, m in enumerate(marks):
                edit, norm = opposing(t, s, m, fits, rows, cap=cap)
                if edit is None:
                    excluded += 1
                    continue
                going = going and (proceed is None or proceed())
                if not going:
                    continue
                size = abs(edit.strength)
                shams = [Edit(s, v, size, schedule=edit.schedule) for v in random[i, j]]
                change = [margin(lab, t, [e]) - base[n] for e in (edit, *shams)]
                out["strength"][n, i, j], out["local_norm"][n, i, j] = size, norm
                out["effect"][n, i, j], out["control"][n, i, j] = change[0], change[1:]
    lab.steer([])
    return dict(out, margin=base, excluded=excluded)


def check_replay(lab, t: Trajectory, edit: Edit, position: int) -> dict:
    """Does a push land exactly, and do two ways of recomputing what follows agree?

    full replays the whole history. split processes the unedited tokens before the push once, then
    everything from the pushed token on from a copy of that state.
    """
    if not 0 < position < len(t.ids) - 1:
        raise ValueError("the push needs a token before and after it")
    ids = list(t.ids)
    lab.want([edit.site])
    lab.steer([])
    before = lab.score(ids[:position], [[ids[position]]])["rows"][edit.site]
    plain = lab.score(ids[: position + 1], [[ids[0]]])["rows"][edit.site]
    lab.steer([edit.probe()])
    n = position + 1
    pushed = lab.score(ids[:n], [[ids[0]]], prompt_length=n)["rows"][edit.site]
    early = lab.score(ids[:position], [[ids[position]]], prompt_length=position)["rows"][edit.site]
    lab.want([])
    full = margin(lab, t, [edit])
    lab.steer([replace(edit, schedule=pulse("reply", 0, 1)).probe()])
    rest = ids[position:]
    ends = [[*rest, t.correct], [*rest, t.incorrect]]
    good, bad = (x[-1] for x in lab.score(ids[:position], ends, prompt_length=position)["logp"])
    lab.steer([])
    want = edit.strength * edit.direction
    return dict(
        landing_error=float(np.linalg.norm(pushed - plain - want) / np.linalg.norm(want)),
        upstream_change=float(np.abs(early - before).max()),
        full=full,
        split=good - bad,
        unedited=margin(lab, t),
    )
