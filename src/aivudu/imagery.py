"""Observation-only image and number packages from the maps of aivudu.imaging, for an outside reader.

export writes two folders. images holds PNG atlases, numbers holds the same plotted values as CSV, and
both hold a manifest, a token map for each matched pair and a README. Only the fields named in FIELDS
are read from a recording, so no other result can reach either folder. Color limits come from the first
run alone. Needs matplotlib, which the imagery extra installs.
"""

import csv
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .imaging import Trajectory, align

__all__ = ["FIELDS", "METRICS", "Run", "color", "export"]

FIELDS = ("change", "distance", "scores", "transfer_scores", "separation", "auc")
FIELDS += ("transfer", "transfer_auc", "null", "null_auc")
METRICS = dict(
    change="Euclidean norm of the difference between a site's activation at this token and at the token "
    "before it, divided by the site scale. The first token has no predecessor and is not measured.",
    distance="Euclidean norm of the difference between the two matched histories' activations at aligned "
    "tokens, divided by the site scale. Tokens without a counterpart are not measured.",
    refitted="Signed projection on a state direction fitted separately at each site and landmark. The "
    "direction is the mean activation of calibration histories in the second state minus the mean in the "
    "first, scaled to length one. A pair's own histories are never in its fit. The midpoint of the two "
    "means is subtracted, and the result is divided by the median activation norm at that site and landmark.",
    fixed="The same projection with one direction for each site, fitted at the origin landmark and applied "
    "there and at later landmarks. The mean over the run's histories is subtracted at each landmark, so the "
    "overall level is not meaningful. Not measured before the origin.",
    refitted_auc="Chance that a history in the second state scores above one in the first, refitted "
    "direction. 0.5 is no discrimination.",
    fixed_auc="The same for the fixed direction.",
    shuffled_auc="Largest such value among refits whose state labels were shuffled within pairs.",
    refitted_separation="Mean refitted score in the second state minus the mean in the first.",
    fixed_separation="The same for the fixed direction.",
    shuffled_separation="Largest absolute separation among the refits with shuffled labels. A magnitude.",
)
MISSING = 150  # The gray of a cell that was not measured, in all three channels
WIDTH = 1500
BLUES = ("#f7fbff", "#9ecae1", "#3182bd", "#08306b", "#03122b")
BLUE_ORANGE = ("#08306b", "#2f7fc1", "#a9cfe8", "#f7f7f7", "#fdc38d", "#e2711d", "#7f2704")
INK, SOFT = "#1a1a1a", "#555555"


@dataclass(frozen=True)
class Run:
    """One recorded split. maps holds what imaging.activity and imaging.semantic returned.

    Trajectories come in matched pairs, first history A and then history B. spans names each stretch of a
    history and its last token. conditions gives each pair's level of every experimental factor.
    """

    code: str
    name: str
    trajectories: Sequence[Trajectory]
    texts: Mapping[str, str]
    spans: Mapping[str, Sequence[tuple[str, int]]]
    conditions: Mapping[str, Mapping[str, str]]
    maps: Mapping
    site_scale: Mapping[str, float]

    def __post_init__(self):
        absent = [k for k in FIELDS if k not in self.maps]
        if absent:
            raise ValueError(f"the recording lacks {', '.join(absent)}")
        object.__setattr__(self, "maps", {k: self.maps[k] for k in FIELDS})
        if any(a.pair != b.pair for a, b in self.pairs()):
            raise ValueError("matched histories must be adjacent")

    def pairs(self):
        return list(zip(self.trajectories[::2], self.trajectories[1::2], strict=True))

    def pair_id(self, n):
        return f"{self.code}{n + 1:02d}"

    def groups(self):
        """Every pooled set of pairs that the metadata defines, in its own order."""
        rows = [self.conditions[a.pair] for a, _ in self.pairs()]
        out = {"all": list(range(len(rows)))}
        for factor in rows[0]:
            for level in dict.fromkeys(r[factor] for r in rows):
                out[f"{factor}={level}"] = [n for n, r in enumerate(rows) if r[factor] == level]
        return out


@dataclass(frozen=True)
class Panel:
    title: str
    metric: str
    scale: str
    values: np.ndarray
    columns: Sequence[str]
    ticks: Sequence[tuple[int, str]]
    spans: Sequence[tuple[str, int]] = ()


@dataclass(frozen=True)
class Sheet:
    id: str
    title: str
    grid: Sequence[Sequence[Panel]]
    about: dict = field(default_factory=dict)
    heads: Sequence[str] = ()  # With heads, columns of panels share a heading and rows a side label
    sides: Sequence[str] = ()


def limit(values):
    """The 99th percentile of the measured sizes, rounded up to two digits."""
    x = np.abs(np.concatenate([np.ravel(v) for v in values]))
    top = float(np.percentile(x[np.isfinite(x)], 99))
    if not top > 0:
        raise ValueError("the calibration run has no variation to set a scale from")
    step = 10.0 ** (np.floor(np.log10(top)) - 1)
    return float(f"{np.ceil(top / step - 1e-9) * step:.6g}")


def scales(run):
    m, n = run.maps, range(len(run.pairs()))
    both = [contrast(run, k, i) for k in ("scores", "transfer_scores") for i in n]
    wide = limit(both)
    level = limit([m["scores"], m["transfer_scores"]])
    pooled = {k: limit([m[k][t.id] for t in run.trajectories]) for k in ("change", "distance")}

    def scale(kind, low, high, label):
        return dict(kind=kind, low=low, high=high, label=label)

    return dict(
        change=scale("sequential", 0.0, pooled["change"], "change from previous token (site scale = 1)"),
        distance=scale("sequential", 0.0, pooled["distance"], "distance between A and B (site scale = 1)"),
        readout=scale("diverging", -level, level, "signed readout (fraction of norm)"),
        contrast=scale("diverging", -wide, wide, "signed difference (fraction of norm)"),
        size=scale("sequential", 0.0, wide, "size, unsigned (fraction of norm)"),
        auc=scale("diverging", 0.0, 1.0, "AUC (0.5 = no discrimination)"),
    )


def palette(scale):
    from matplotlib.colors import LinearSegmentedColormap

    stops = BLUES if scale["kind"] == "sequential" else BLUE_ORANGE
    return LinearSegmentedColormap.from_list(scale["kind"], stops).with_extremes(bad=[MISSING / 255] * 3)


def color(value, scale):
    """The 8-bit color of a measured value. Values beyond the limits get the end color."""
    x = np.clip((value - scale["low"]) / (scale["high"] - scale["low"]), 0, 1)
    return np.array(palette(scale)(float(x), bytes=True)[:3])


def contrast(run, name, n):
    """The history in the second state minus the one in the first, at each landmark of one pair."""
    a, b = run.pairs()[n]
    x, y = run.maps[name][:, :, 2 * n], run.maps[name][:, :, 2 * n + 1]
    s, t = (np.array([h.states[m] for m in a.landmarks], float) for h in (a, b))
    sign = np.where(s == t, np.nan, s - t)
    return (x - y) * sign


def mean(stack):
    """Mean over pairs of the measured values, missing where no pair has one."""
    x = np.stack(stack)
    ok = np.isfinite(x)
    n = ok.sum(0)
    return np.where(n > 0, np.where(ok, x, 0).sum(0) / np.maximum(n, 1), np.nan)


def landmark_ticks(run, which, words, short=False):
    """L1, L2 and so on, with the state in force there for one history or several."""
    out = []
    for j, mark in enumerate(run.trajectories[0].landmarks):
        text = f"L{j + 1}"
        if which:
            found = {t.states[mark] for t in which}
            name = words[found.pop()] if len(found) == 1 else "mixed"
            text += f"\n{name[0].upper() if short and name != 'mixed' else '±' if short else name}"
        out.append((j, text))
    return out


def activity_sheet(run, n, words):
    a, b = run.pairs()[n]
    there = align(a, b)
    exact = len(a.ids) == len(b.ids) and (there == np.arange(len(a.ids))).all()

    def panel(title, metric, t):
        names = [f"L{j + 1} {words[t.states[m]]}" for j, m in enumerate(t.landmarks)]
        ticks = list(zip(t.landmarks.values(), names, strict=True))
        columns = [str(i) for i in range(len(t.ids))]
        return Panel(title, metric, metric, run.maps[metric][t.id], columns, ticks, run.spans[t.id])

    grid = [[panel(f"Change from previous token, history {k}", "change", t)] for k, t in (("A", a), ("B", b))]
    if exact:
        grid.append([panel("Distance between histories A and B at each token", "distance", a)])
    else:
        grid += [
            [panel(f"Distance between A and B, on the tokens of {k}", "distance", t)]
            for k, t in (("A", a), ("B", b))
        ]
    return grid


def landmark_panels(run, use, words, metric, prefix="", short=False):
    """History A, history B and their comparison at the landmarks, averaged over the pairs in use."""
    pairs, m = run.pairs(), run.maps
    columns = [f"L{j + 1}" for j in range(len(pairs[0][0].landmarks))]
    sides = [[pairs[n][k] for n in use] for k in (0, 1)]
    ticks = [landmark_ticks(run, s, words, short) for s in sides]
    bare = landmark_ticks(run, (), words)
    if metric == "activity":

        def at(name, t):
            return m[name][t.id][:, list(t.landmarks.values())]

        rows = [
            (f"change, history {k}", "change", "change", [at("change", t) for t in s])
            for k, s in zip("AB", sides, strict=True)
        ]
        rows.append(
            ("distance between A and B", "distance", "distance", [at("distance", t) for t in sides[0]])
        )
    else:
        name = dict(refitted="scores", fixed="transfer_scores")[metric]
        rows = [
            (f"{metric} readout, history {k}", metric, "readout", [m[name][:, :, 2 * n + i] for n in use])
            for i, k in enumerate("AB")
        ]
        rows.append(
            (
                f"{metric}, {words[1]} minus {words[0]}",
                metric,
                "contrast",
                [contrast(run, name, n) for n in use],
            )
        )
    return [
        Panel(prefix + title, kind, scale, mean(values), columns, tick)
        for (title, kind, scale, values), tick in zip(rows, [*ticks, bare], strict=True)
    ]


def discrimination(run, words):
    m = run.maps
    columns = [f"L{j + 1}" for j in range(m["auc"].shape[1])]
    rows = [
        [
            ("AUC, refitted direction", "refitted_auc", "auc", m["auc"]),
            ("AUC, largest with shuffled labels", "shuffled_auc", "auc", m["null_auc"].max(-1)),
            ("AUC, fixed direction", "fixed_auc", "auc", m["transfer_auc"]),
        ],
        [
            ("Separation, refitted direction", "refitted_separation", "contrast", m["separation"]),
            ("Separation, largest size, shuffled", "shuffled_separation", "size", np.abs(m["null"]).max(-1)),
            ("Separation, fixed direction", "fixed_separation", "contrast", m["transfer"]),
        ],
    ]
    bare = landmark_ticks(run, (), words)
    return [[Panel(t, k, s, np.asarray(v), columns, bare) for t, k, s, v in row] for row in rows]


def sheets(run, words):
    """Every image of a run, decided by its metadata alone."""
    pairs, out = run.pairs(), []

    def both(use):
        return [landmark_panels(run, use, words, k) for k in ("refitted", "fixed")]

    for n, (a, b) in enumerate(pairs):
        name, facts = run.pair_id(n), run.conditions[a.pair]
        told = ", ".join(f"{k}: {v}" for k, v in facts.items())
        about = dict(run=run.name, histories=[a.id, b.id], condition=dict(facts))
        out.append(
            Sheet(f"{name}-activity", f"{name} activity. {told}", activity_sheet(run, n, words), about)
        )
        out.append(Sheet(f"{name}-semantic", f"{name} state readout. {told}", both([n]), about))
    groups = run.groups()
    for name, use in groups.items():
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
        about = dict(run=run.name, histories=[t.id for n in use for t in pairs[n]], condition=name)
        head = f"{run.name}, mean of pairs: {name} (n={len(use)})"
        grid = [landmark_panels(run, use, words, "activity")]
        out.append(Sheet(f"{run.code}-pooled-{slug}-activity", f"Activity at landmarks. {head}", grid, about))
        out.append(Sheet(f"{run.code}-pooled-{slug}-semantic", f"State readout. {head}", both(use), about))
    about = dict(run=run.name, histories=[t.id for t in run.trajectories], condition="all")
    title = f"Discrimination of the state. {run.name}, {len(run.trajectories)} histories"
    out.append(Sheet(f"{run.code}-discrimination", title, discrimination(run, words), about))
    sets = {run.pair_id(n): [n] for n in range(len(pairs))} | groups
    labels = [
        f"{k}\n" + "\n".join(run.conditions[pairs[v[0]][0].pair].values()) if k not in groups
        else f"mean n={len(v)}\n" + k.replace("=", "\n") for k, v in sets.items()
    ]  # fmt: skip
    for metric in ("activity", "refitted", "fixed"):
        parts = [landmark_panels(run, v, words, metric, f"{k}: ", short=True) for k, v in sets.items()]
        grid = [list(row) for row in zip(*parts, strict=True)]
        sides = [p.title.split(": ", 1)[1] for p in parts[0]]
        title = f"Conditions compared, {metric}. {run.name}"
        out.append(Sheet(f"{run.code}-conditions-{metric}", title, grid, about, labels, sides))
    return out


def site_name(site):
    found = re.fullmatch(r"l_out-(\d+)#0", site)
    return found[1] if found else "final" if site.startswith("result_norm") else site


def legend(used, words, *, tokens, short):
    """The footer's line on rows, columns and signs."""
    out = ["Rows: block output, first at the bottom, then the final representation."]
    if tokens:
        out.append("Columns: token number.")
    if short:
        out.append(f"{words[0][0].upper()} = {words[0]}, {words[1][0].upper()} = {words[1]}, ± = mixed.")
    if {"readout", "contrast"} & set(used):
        out.append(f"Sign: positive is toward {words[1]}, negative toward {words[0]}.")
    return "   ".join(out)


def canvas(width, height):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(width / 72, height / 72), dpi=72, facecolor="white")
    FigureCanvasAgg(figure)

    def text(x, y, words, size=17, **more):
        """Pixels from the top left. One point is one pixel here."""
        more = dict(color=INK, va="top", family="DejaVu Sans", parse_math=False) | more
        return figure.text(x / width, 1 - y / height, words, fontsize=size, **more)

    def box(x, y, w, h):
        return figure.add_axes([x / width, 1 - (y + h) / height, w / width, h / height])

    return figure, text, box


def pixels(figure):
    from PIL import Image

    figure.canvas.draw()
    return Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[:, :, :3].copy())


def ruler(axes, spans, count, size=15):
    """Named stretches of tokens along the top of an axes, one shade after another."""
    start = 0
    axes.set(xlim=(-0.5, count - 0.5), ylim=(0, 1), xticks=[], yticks=[])
    for k, (name, last) in enumerate(spans):
        axes.axvspan(start - 0.5, last + 0.5, color=("#dddddd", "#f2f2f2")[k % 2], lw=0)
        axes.text((start + last) / 2, 0.45, name, ha="center", va="center", fontsize=size, color=INK)
        start = last + 1
    for s in axes.spines.values():
        s.set_visible(False)


def render(sheet, sites, known, landmarks, words):
    """The image, and where each panel's cells are in it."""
    grid, names = sheet.grid, [site_name(s) for s in sites]
    left, gap, side = 74, 8 if sheet.heads else 66, 34 if sheet.sides else 0
    left += side
    across = max(len(r) for r in grid)
    count = max(len(p.columns) for r in grid for p in r)
    room = (WIDTH - left - 24 - gap * (across - 1)) // across
    cw = max(2, min(room // count, 160))
    ch = max(3, min((780 if len(grid) > 1 else 560) // len(grid) // len(sites), 40))
    tall = ch * len(sites)
    above = 4 if sheet.heads else 64 if any(p.spans for r in grid for p in r) else 34
    below = 60 if not any(p.spans for r in grid for p in r) else 56
    top = 128 if sheet.heads else 58
    height = top + len(grid) * (above + tall + below) + 150
    figure, text, box = canvas(max(WIDTH, left + across * cw * count + (across - 1) * gap + 24), height)
    text(20, 14, sheet.title, 24, weight="bold")
    placed, used = [], []
    for k, head in enumerate(sheet.heads):
        text(left + k * (room + gap) + cw * count / 2, 56, head, 14, ha="center")
    for r, row in enumerate(grid):
        y = top + r * (above + tall + below) + above
        if sheet.sides:
            text(6, y + tall / 2, sheet.sides[r], 17, rotation=90, va="center")
        for c, p in enumerate(row):
            x, wide, scale = left + c * (room + gap), cw * len(p.columns), known[p.scale]
            used += [p.scale] if p.scale not in used else []
            if not sheet.heads:
                text(x, y - above + 4, p.title, 18, weight="bold")
            if p.spans:
                ruler(box(x, y - 28, wide, 26), p.spans, len(p.columns))
            axes = box(x, y, wide, tall)
            axes.imshow(
                np.ma.masked_invalid(p.values), cmap=palette(scale), vmin=scale["low"], vmax=scale["high"],
                aspect="auto", origin="lower", interpolation="nearest",
            )  # fmt: skip
            for _, last in p.spans[:-1]:
                axes.axvline(last + 0.5, color=INK, lw=1)
            for s in axes.spines.values():
                s.set_visible(False)
            # Every fourth block, a round step that no result chose
            marks = [i for i in range(len(sites)) if i % 4 == 0 and i < len(sites) - 1] + [len(sites) - 1]
            axes.set_yticks(marks, [names[i] for i in marks] if c == 0 else [], fontsize=15)
            if p.spans:
                step = next(s for s in (1, 2, 5, 10, 20, 50, 100, 500) if s * cw >= 40)
                axes.set_xticks(range(0, len(p.columns), step), range(0, len(p.columns), step), fontsize=15)
                for at, name in p.ticks:
                    edge = at > 0.95 * len(p.columns)
                    text(x + (at + 0.5) * cw + (12 if edge else 0), y + tall + 25, f"▲{name}", 15,
                         ha="right" if edge else "center", weight="bold")  # fmt: skip
            else:
                size = 13 if sheet.heads else 17
                axes.set_xticks([t for t, _ in p.ticks], [t for _, t in p.ticks], fontsize=size)
            axes.tick_params(length=3, pad=2)
            seen = p.values[np.isfinite(p.values)]
            placed.append(
                dict(
                    title=p.title, metric=p.metric, scale=p.scale, columns=list(p.columns),
                    box=dict(left=x, top=y, cell_width=cw, cell_height=ch),
                    missing=int(np.isnan(p.values).sum()),
                    clipped=int(((seen > scale["high"]) | (seen < scale["low"])).sum()),
                )
            )  # fmt: skip
    foot = height - 138
    for k, name in enumerate(used):
        scale, x = known[name], 74 + k * 420
        text(x, foot, scale["label"], 16)
        axes = box(x, foot + 24, 330, 18)
        axes.imshow(np.linspace(0, 1, 330)[None], cmap=palette(scale), aspect="auto", extent=(0, 1, 0, 1))
        middle = (scale["low"] + scale["high"]) / 2
        ends = [f"{v:.3g}" for v in (scale["low"], middle, scale["high"])]
        if name != "auc":
            ends = [("≤" if scale["low"] < 0 else "") + ends[0], ends[1], "≥" + ends[2]]
        axes.set(yticks=[])
        axes.set_xticks([0, 0.5, 1], ends, fontsize=15)
    swatch = box(1340, foot + 24, 26, 18)
    swatch.set(xticks=[], yticks=[], facecolor=[MISSING / 255] * 3)
    text(1372, foot + 23, "not measured", 15)
    tokens = any(p.spans for r in grid for p in r)
    text(20, foot + 74, legend(used, words, tokens=tokens, short=bool(sheet.heads)), 15, color=SOFT)
    marks = ",  ".join(f"L{j + 1} {name}" for j, name in enumerate(landmarks))
    text(20, foot + 98, f"Landmarks: {marks}", 15, color=SOFT)
    return pixels(figure), placed


def steps(a, b):
    """Aligned token pairs in order, with None on the side that has no counterpart."""
    out, done = [], 0
    for i, j in enumerate(align(a, b)):
        if j >= 0:
            out += [(None, k) for k in range(done, j)]
            done = int(j) + 1
        out.append((i, int(j) if j >= 0 else None))
    return out + [(None, k) for k in range(done, len(b.ids))]


def where(spans, position):
    return next(name for name, last in spans if position <= last)


def frames(run, n, sites, known, words):
    """One image for each aligned token pair: depth profiles of every metric for both histories."""
    pair, depth = run.pairs()[n], np.arange(len(sites))
    figure, text, box = canvas(WIDTH, 900)
    title = text(20, 14, "", 24, weight="bold")
    kinds = (("change", "change"), ("distance", "distance"), ("refitted", "readout"), ("fixed", "readout"))
    parts = []
    for k, t in enumerate(pair):
        x0, count = 74 + k * 730, len(t.ids)
        text(x0, 58, f"History {'AB'[k]}", 20, weight="bold")
        label, lines, notes = text(x0, 88, "", 17), [], []
        for c, (metric, name) in enumerate(kinds):
            scale, axes = known[name], box(x0 + c * 165, 210, 145, 510)
            axes.set(xlim=(scale["low"], scale["high"]), ylim=(-0.7, len(sites) - 0.3))
            axes.set_xticks([scale["low"], (scale["low"] + scale["high"]) / 2, scale["high"]])
            axes.xaxis.set_major_formatter(lambda v, _: f"{v:.3g}")
            for tick, side in zip(axes.get_xticklabels(), ("left", "center", "right"), strict=True):
                tick.set_ha(side)
            marks = [i for i in depth if i % 4 == 0 and i < len(sites) - 1] + [len(sites) - 1]
            axes.set_yticks(marks, [site_name(sites[i]) for i in marks] if c == 0 else [])
            axes.tick_params(labelsize=13)
            axes.grid(color="#e4e4e4", lw=1)
            axes.set_title(metric, fontsize=17)
            lines += axes.plot([], [], "o-", color="#1f5f9e", lw=2, ms=5, clip_on=False)
            notes.append(axes.text(0.5, 0.5, "not measured\nat this token", ha="center", fontsize=15,
                                   color=SOFT, transform=axes.transAxes))  # fmt: skip
        track = box(x0, 770, 640, 30)
        ruler(track, run.spans[t.id], count, 12)
        cursor = track.axvline(0, color="#c04a00", lw=4)
        for j, at in enumerate(t.landmarks.values()):
            text(x0 + (at + 0.5) / count * 640, 804, f"L{j + 1}", 14, ha="center")
        parts.append((label, lines, notes, cursor))
    text(20, 838, "Depth runs upwards, first block at the bottom. Readouts exist only at landmarks. "
         "Values beyond an axis are drawn at its edge.", 15, color=SOFT)  # fmt: skip
    text(20, 862, f"Positive readout: toward '{words[1]}'. Negative: toward '{words[0]}'.", 15, color=SOFT)
    order = steps(*pair)
    for f, both in enumerate(order):
        title.set_text(f"{run.pair_id(n)}, step {f} of {len(order) - 1}")
        for k, (t, position, part) in enumerate(zip(pair, both, parts, strict=True)):
            label, lines, notes, cursor = part
            cursor.set_visible(position is not None)
            if position is None:
                label.set_text("no corresponding token")
                values = [None] * 4
            else:
                cursor.set_xdata([position, position])
                named = {v: (j, m) for j, (m, v) in enumerate(t.landmarks.items())}
                j, landmark = named.get(position, (None, None))
                mark = "between landmarks"
                if j is not None:
                    mark = f"landmark L{j + 1}, state {words[t.states[landmark]]}"
                piece = json.dumps(t.pieces[position], ensure_ascii=False)
                label.set_text(f"token {position}: {piece}\nspan: {where(run.spans[t.id], position)}\n{mark}")
                values = [run.maps[m][t.id][:, position] for m in ("change", "distance")]
                values += [
                    None if j is None else run.maps[m][:, j, 2 * n + k] for m in ("scores", "transfer_scores")
                ]
            for v, line, note, (_, name) in zip(values, lines, notes, kinds, strict=True):
                ok = v is not None and np.isfinite(v).any()
                note.set_visible(not ok)
                line.set_data(
                    *((np.clip(v, known[name]["low"], known[name]["high"]), depth) if ok else ([], []))
                )
        yield pixels(figure).quantize(64)


def plain(x):
    """Six digits, and an empty cell where nothing was measured."""
    return f"{x:.6g}" if np.isfinite(x) else ""


def write_csv(path, head, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(head)
        out.writerows(rows)


def token_map(path, run, n):
    a, b = run.pairs()[n]
    head = ["step", "span", "landmark"] + [f"{k}_{s}" for s in "AB" for k in ("token", "id", "text")]
    marks = [{v: f"L{j + 1}" for j, v in enumerate(t.landmarks.values())} for t in (a, b)]
    rows = []
    for f, both in enumerate(steps(a, b)):
        t, p, m = next((t, p, m) for t, p, m in zip((a, b), both, marks, strict=True) if p is not None)
        row = [f, where(run.spans[t.id], p), m.get(p, "")]
        for t, p in zip((a, b), both, strict=True):
            row += (
                [p, t.ids[p], json.dumps(t.pieces[p], ensure_ascii=False)] if p is not None else ["", "", ""]
            )
        rows.append(row)
    write_csv(path, head, rows)


def fingerprint(run):
    """A digest of exactly the recorded values that were read."""
    h = hashlib.sha256()
    for k in FIELDS:
        v = run.maps[k]
        for name, x in v.items() if isinstance(v, Mapping) else [("", v)]:
            x = np.asarray(x, "<f8")
            h.update(f"{k}/{name}/{x.shape}".encode() + x.tobytes())
    return h.hexdigest()


def described(runs, sites, origin, about, known):
    """What both packages say about the task, the histories and the measurements."""
    words, marks = about["states"], list(runs[0].trajectories[0].landmarks)
    trials = []
    for run in runs:
        for n, pair in enumerate(run.pairs()):
            for side, t in zip("AB", pair, strict=True):
                trials.append(
                    dict(
                        id=t.id, image_prefix=run.pair_id(n), history=side, run=run.name, pair=t.pair,
                        condition=dict(run.conditions[t.pair]), prompt=run.texts[t.id], tokens=len(t.ids),
                        landmarks={f"L{j + 1}": p for j, p in enumerate(t.landmarks.values())},
                        states={f"L{j + 1}": words[t.states[m]] for j, m in enumerate(t.landmarks)},
                        spans=[dict(name=k, last_token=v) for k, v in run.spans[t.id]],
                        token_map=f"tokens/{run.pair_id(n)}.csv",
                    )
                )  # fmt: skip
    return dict(
        title=about["title"],
        status="Pilot pack from data that has already been explored. Not a prospective validation set.",
        task=about["task"],
        model=about["model"],
        states=dict(first=words[0], second=words[1]),
        landmarks={f"L{j + 1}": name for j, name in enumerate(marks)},
        origin_landmark=f"L{marks.index(origin) + 1}",
        sites=[dict(row=i, name=site_name(s), tensor=s) for i, s in enumerate(sites)],
        metrics=METRICS,
        scales=known,
        scale_rule=f"99th percentile of absolute values in {runs[0].name}, rounded up to two digits, then "
        "reused for every run. AUC runs from 0 to 1. Larger values are drawn in the end color.",
        runs=[
            dict(
                name=r.name, code=r.code, histories=len(r.trajectories), observation_sha256=fingerprint(r),
                site_scale={k: float(f"{v:.6g}") for k, v in r.site_scale.items()},
            )
            for r in runs
        ],
        site_scale="median activation norm at the site, over all tokens but the first of the run's histories",
        trials=trials,
    )  # fmt: skip


README = """# {title}: {kind}

Pilot pack, made from data that has already been explored. It is not a prospective validation set.
It holds recorded observations of a model reading short prompts, and nothing else.

{task}

## Files

{files}
- `tokens/`: the exact token at every position, one table for each matched pair.
- `manifest.json`: prompts, conditions, landmarks, metric definitions, units and color limits.

## Reading them

- **IDs.** {codes}. A and B are the two matched histories of a pair.
- **Rows** are depth: the output of each block, and last the final representation. {rows}
- **Columns** are token numbers, or landmarks L1 to L{marks}: {names}.
- **Change** and **distance** are sizes, never negative. The unit is the site's typical activation norm.
- **Readouts** are signed: positive toward "{second}", negative toward "{first}". *Refitted* fits a new
  direction at every landmark. *Fixed* reuses the direction fitted at {origin}, so it does not exist earlier.
- **"{second} minus {first}"** compares the two histories by the state in force at that landmark.
- {missing}
- `pooled` averages pairs. `conditions` puts every pair next to every average the metadata defines.
{extra}
## Reproducing

```bash
{reproduce}
```
"""


def readme(kind, shared, about):
    images = kind == "images"
    s, marks = shared["states"], shared["landmarks"]
    files = (
        "- `*.png`: one image for each ID in the manifest, with the pixel box of every panel.\n"
        "- `frames/`, if present: one numbered image for each token, and the same steps as a GIF."
        if images
        else "- `*.csv`: one table for each image ID of the image package, with the values it plots."
    )
    first = shared["runs"][0]["name"]
    return README.format(
        title=shared["title"], kind=kind, task=shared["task"], files=files,
        codes=", ".join(f"`{r['code']}`: {r['name']}" for r in shared["runs"]),
        rows="They run upwards, first block at the bottom." if images else "The `site` column names them.",
        marks=len(marks), names=", ".join(f"{k} {v}" for k, v in marks.items()),
        first=s["first"], second=s["second"], origin=shared["origin_landmark"],
        missing="**Gray** was not measured. The palest blue is a measured zero, and near-white is the middle "
        "of a signed scale." if images else "**An empty cell** was not measured. A 0 is a measured zero.",
        extra=f"- **Color limits** come from {first} and never change between images. Values beyond them\n"
        "  get the end color. The manifest counts them for each panel.\n" if images else "",
        reproduce=about["reproduce"],
    )  # fmt: skip


def finish(folder, shared, kind, about, **more):
    """README first, then the manifest with a digest of every other file."""
    (folder / "README.md").write_text(readme(kind, shared, about), encoding="utf-8")
    found = {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }
    data = dict(shared, package=kind, **more, files=found)
    (folder / "manifest.json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def export(out, runs: Sequence[Run], sites: Sequence[str], *, origin: str, about: Mapping, frames=True):
    """Write out/images and out/numbers. The first run sets the color limits.

    about needs title, task, model, reproduce, and states, the names of the False and the True state.
    frames also writes one numbered image for each token of each pair, and a GIF of them.
    """
    import matplotlib

    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already holds files")
    images, numbers = out / "images", out / "numbers"
    for folder in (images, numbers):
        (folder / "tokens").mkdir(parents=True)
    known, words = scales(runs[0]), about["states"]
    landmarks = list(runs[0].trajectories[0].landmarks)
    shared, listed = described(runs, sites, origin, about, known), []
    for run in runs:
        for n in range(len(run.pairs())):
            for folder in (images, numbers):
                token_map(folder / "tokens" / f"{run.pair_id(n)}.csv", run, n)
        for sheet in sheets(run, words):
            picture, placed = render(sheet, sites, known, landmarks, words)
            picture.save(images / f"{sheet.id}.png", optimize=True)
            listed.append(
                dict(id=sheet.id, file=f"{sheet.id}.png", title=sheet.title, **sheet.about, panels=placed)
            )
            panels = [p for row in sheet.grid for p in row]
            head = max((p.columns for p in panels), key=len)
            rows = [
                [p.title, p.metric, s, *map(plain, v)]
                for p in panels
                for s, v in zip(sites, p.values, strict=True)
            ]
            write_csv(numbers / f"{sheet.id}.csv", ["panel", "metric", "site", *head], rows)
        if frames:
            for n in range(len(run.pairs())):
                animate(images / "frames", run, n, sites, known, words)
    drawing = dict(
        matplotlib=matplotlib.__version__, width=WIDTH, missing_gray=MISSING, interpolation="none",
        palettes=dict(sequential=BLUES, diverging=BLUE_ORANGE),
    )  # fmt: skip
    finish(images, shared, "images", about, rendering=drawing, images=listed)
    kept = ("id", "title", "run", "histories", "condition")
    tables = [dict({k: i[k] for k in kept}, file=f"{i['id']}.csv") for i in listed]
    finish(numbers, shared, "numbers", about, tables=tables)


def animate(folder, run, n, sites, known, words):
    name = run.pair_id(n)
    (folder / name).mkdir(parents=True)
    shown = list(frames(run, n, sites, known, words))
    for k, picture in enumerate(shown):
        picture.save(folder / name / f"{name}-frame-{k:03d}.png", optimize=True)
    shown[0].save(folder / f"{name}.gif", save_all=True, append_images=shown[1:], duration=600, loop=0)
