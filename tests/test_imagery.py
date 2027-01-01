"""The observation exporter on a toy recording. No model needed."""

import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from aivudu import imagery, imaging

pytest.importorskip("matplotlib")
from PIL import Image  # noqa: E402

SITES = ["l_out-0#0", "l_out-1#0", "l_out-2#0", "result_norm#0"]
MARKS = {"told": 2, "event": 5, "asked": 7}


def recording(code, seed, size=1.0, longer=0):
    """Two matched pairs with random activations, mapped by aivudu.imaging."""
    rng = np.random.default_rng(seed)
    ts, rows = [], {}
    for p in range(2):
        for k, final in enumerate((True, False)):
            n = 8 + (longer if k else 0)
            marks = {m: v + (longer if k and m != "told" else 0) for m, v in MARKS.items()}
            t = imaging.Trajectory(
                f"{code}{p}{k}", f"{code} pair {p}", list(range(n)), [f" w{i}" for i in range(n)], marks,
                dict(told=not final, event=final, asked=final), 1, 2,
            )  # fmt: skip
            ts.append(t)
            rows[t.id] = {s: rng.normal(size=(n, 6)) * size + final for s in SITES}
    maps = imaging.activity(rows, ts, SITES)
    scale = maps.pop("scale")
    maps |= imaging.semantic(rows, ts, ts, SITES, origin="event", shuffles=4)
    return imagery.Run(
        code=code,
        name=f"split {code}",
        trajectories=ts,
        texts={t.id: "".join(t.pieces) for t in ts},
        spans={
            t.id: [("statement", 2), ("event", t.landmarks["event"]), ("question", len(t.ids) - 1)]
            for t in ts
        },
        conditions={f"{code} pair {p}": dict(question=("open", "closed")[p]) for p in range(2)},
        maps=maps,
        site_scale=scale,
    )  # fmt: skip


ABOUT = dict(
    title="toy", task="a toy task", model=dict(name="toy"), reproduce="run it", states=("shut", "open")
)


def write(folder, runs, frames=False):
    imagery.export(folder, runs, SITES, origin="event", about=ABOUT, frames=frames)
    return folder


def files(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def manifest(folder, kind="images"):
    return json.loads((folder / kind / "manifest.json").read_text())


@pytest.fixture(scope="module")
def runs():
    return [recording("C", 0), recording("H", 1, size=5.0)]


@pytest.fixture(scope="module")
def pack(runs, tmp_path_factory):
    return write(tmp_path_factory.mktemp("pack"), runs)


def test_export_is_deterministic(pack, runs, tmp_path):
    assert files(write(tmp_path, runs)) == files(pack)


def test_export_uses_landmark_order_even_when_states_are_reversed(pack, runs, tmp_path):
    reordered = []
    for run in runs:
        histories = [replace(t, states=dict(reversed(t.states.items()))) for t in run.trajectories]
        changed = replace(run, trajectories=histories)
        np.testing.assert_equal(imagery.contrast(changed, "scores", 0), imagery.contrast(run, "scores", 0))
        reordered.append(changed)
    assert files(write(tmp_path, reordered)) == files(pack)


def test_only_allowlisted_maps_reach_the_packages(pack, runs, tmp_path):
    extra = [replace(r, maps=r.maps | dict(push_effect=np.ones(3), secret=np.ones(3))) for r in runs]
    assert files(write(tmp_path, extra)) == files(pack)


def test_a_missing_observation_is_an_error(runs):
    with pytest.raises(ValueError, match="auc"):
        replace(runs[0], maps={k: v for k, v in runs[0].maps.items() if k != "auc"})


def test_scales_come_from_the_first_run_only(pack, runs, tmp_path):
    other = write(tmp_path, [runs[0], recording("H", 5, size=50.0)])
    assert manifest(pack)["scales"] == manifest(other)["scales"]
    known = manifest(pack)["scales"]
    used = {p["scale"] for i in manifest(pack)["images"] for p in i["panels"]}
    assert used <= set(known)


def test_every_pixel_block_shows_its_recorded_value(pack):
    """Decode each cell's color and compare it with the numeric package."""
    found = manifest(pack)
    for image in found["images"]:
        pixels = np.asarray(Image.open(pack / "images" / image["file"]).convert("RGB"))
        with open(pack / "numbers" / f"{image['id']}.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        for panel in image["panels"]:
            x0, y0, cw, ch = (panel["box"][k] for k in ("left", "top", "cell_width", "cell_height"))
            own = [r for r in rows if r["panel"] == panel["title"]]
            assert [r["site"] for r in own] == SITES
            for i, r in enumerate(own):
                for j, name in enumerate(panel["columns"]):
                    y = y0 + (len(SITES) - 1 - i) * ch + ch // 2
                    seen = pixels[y, x0 + j * cw + cw // 2]
                    if r[name] == "":
                        assert len(set(seen.tolist())) == 1  # Gray, which no measured cell can be
                    else:
                        want = imagery.color(float(r[name]), found["scales"][panel["scale"]])
                        assert np.abs(seen.astype(int) - want).max() <= 2, (image["id"], panel["title"], i, j)


def test_missing_and_measured_zero_differ_in_both_packages(pack, runs):
    with open(pack / "numbers/C01-activity.csv", newline="") as f:
        first = next(csv.DictReader(f))
    assert first["0"] == "" and float(first["1"]) == pytest.approx(
        runs[0].maps["change"]["C00"][0, 1], rel=1e-5
    )
    zero = imagery.color(0.0, manifest(pack)["scales"]["change"])
    assert len(set(zero.tolist())) > 1


def test_no_measured_color_is_the_gray_of_a_missing_cell():
    for s in (dict(kind="sequential", low=0, high=1), dict(kind="diverging", low=-1, high=1)):
        for v in np.linspace(s["low"], s["high"], 401):
            assert np.abs(imagery.color(v, s).astype(int) - imagery.MISSING).max() > 12


def test_fixed_direction_is_unmeasured_before_its_origin(pack):
    with open(pack / "numbers/H01-semantic.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["metric"] == "fixed"]
    assert rows and all(r["L1"] == "" and r["L2"] != "" and r["L3"] != "" for r in rows)


def test_contrast_is_open_minus_shut_at_each_landmark(pack, runs):
    with open(pack / "numbers/C01-semantic.csv", newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["metric"] == "refitted" and "minus" in r["panel"])
    s = runs[0].maps["scores"][0]
    # The first history is shut at L1 and open afterwards
    assert float(row["L1"]) == pytest.approx(s[0, 1] - s[0, 0], rel=1e-5)
    assert float(row["L3"]) == pytest.approx(s[2, 0] - s[2, 1], rel=1e-5)


def test_pooled_contrast_equals_the_recorded_separation(pack, runs):
    with open(pack / "numbers/H-pooled-all-semantic.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["metric"] == "refitted" and "minus" in r["panel"]]
    got = np.array([[float(r[k]) for k in ("L1", "L2", "L3")] for r in rows])
    np.testing.assert_allclose(got, runs[1].maps["separation"], rtol=1e-4)


def test_histories_that_do_not_align_get_a_distance_panel_each(tmp_path):
    folder = write(tmp_path, [recording("C", 0, longer=2)])
    image = next(i for i in manifest(folder)["images"] if i["id"] == "C01-activity")
    assert [len(p["columns"]) for p in image["panels"]] == [8, 10, 8, 10]
    assert sum(p["missing"] for p in image["panels"][2:]) == 2 * len(SITES)
    with open(folder / "images/tokens/C01.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert sum(r["token_A"] == "" for r in rows) == 2
    marks = {r["landmark"]: (r["token_A"], r["token_B"]) for r in rows if r["landmark"]}
    assert marks == {"L1": ("2", "2"), "L2": ("5", "7"), "L3": ("7", "9")}


def test_images_carry_no_text_metadata_and_match_the_manifest(pack):
    found = manifest(pack)
    assert found["images"] and {i["id"] for i in found["images"]} == {
        p.stem for p in (pack / "images").glob("*.png")
    }
    for i in found["images"]:
        with Image.open(pack / "images" / i["file"]) as im:
            assert not im.text and 1200 <= im.width <= 1600
    assert {p.stem for p in (pack / "numbers").glob("*.csv")} == {i["id"] for i in found["images"]}


def test_conditions_are_all_shown_in_metadata_order(pack):
    image = next(i for i in manifest(pack)["images"] if i["id"] == "H-conditions-refitted")
    heads = list(dict.fromkeys(p["title"].split(":")[0] for p in image["panels"]))
    assert heads == ["H01", "H02", "all", "question=open", "question=closed"]


def test_one_frame_for_each_observed_token(runs, tmp_path):
    folder = write(tmp_path, [replace(runs[0])], frames=True)
    assert len(list((folder / "images/frames/C01").glob("C01-frame-*.png"))) == 8
    with Image.open(folder / "images/frames/C01.gif") as im:
        assert im.n_frames == 8


def test_export_refuses_a_folder_with_files_in_it(runs, tmp_path):
    (tmp_path / "note.txt").write_text("mine")
    with pytest.raises(FileExistsError):
        write(tmp_path, runs)


def test_the_footer_states_the_sign_only_where_values_are_signed():
    assert "positive is toward open" in imagery.legend(
        ["readout"], ("shut", "open"), tokens=False, short=False
    )
    assert "Sign" not in imagery.legend(["change", "auc"], ("shut", "open"), tokens=True, short=False)
