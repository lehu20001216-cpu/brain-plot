"""Factorial designs: names with "/", split=, within=, keys, and one value per subject."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

import brainplot as bp
from brainplot._themes import COLOR_THEMES
from brainplot._design import design_colors, design_dashes, factors_of, key_columns, shown, without_subjects

T = np.linspace(-0.2, 0.6, 41)
FOUR = ["Face/Intact", "Face/Scrambled", "Car/Intact", "Car/Scrambled"]
COLORS = ["#11a08c", "#d08600", "#4b2c83", "#7b3a16", "#a08fe0", "#6b7788", "#6f8f2a", "#b03060"]


@pytest.fixture(autouse=True)
def close():
    yield
    plt.close("all")


def curves(names=FOUR, n=8):
    r = np.random.default_rng(0)
    own = r.normal(0, 5, (n, 1))  # subjects differ far more than conditions
    return {k: own + i + r.normal(0, 0.3, (n, T.size)) for i, k in enumerate(names)}


def table(groups=("Older", "Younger"), n=(8, 5)):
    r = np.random.default_rng(1)
    rows = []
    for g, size in zip(groups, n):
        for s in range(size):
            own = r.normal(0, 5)
            for i, name in enumerate(FOUR):
                obj, img = name.split("/")
                y = own + i + r.normal(0, 0.3)
                rows.append({"subject": f"{g}{s}", "Group": g, "Object": obj, "Image": img, "y": y})
    return pd.DataFrame(rows)


def data_axes(d):
    return [a for a in d.fig.axes if getattr(a, "_colorbar", None) is None]


def heat(ax):
    return next(m for m in (*ax.images, *ax.collections) if m.get_array() is not None)


# ---- names, colours, keys


def test_factors_are_read_only_from_crossed_names():
    assert factors_of(FOUR)[1] == ("Face", "Scrambled")
    assert factors_of(["w/o mask", "with mask"]) is None
    assert factors_of(["A", "B", "C", "D"]) is None
    assert shown(FOUR)[0] == "Face, Intact"


def test_first_factor_is_the_colour_and_the_second_its_tint():
    c = [to_hex(v) for v in design_colors(FOUR, COLORS)]
    assert len(set(c)) == 4
    assert [c[0], c[2]] == COLORS[:2]


def test_unrelated_conditions_get_unrelated_colours():
    assert [to_hex(c) for c in design_colors(list("ABCD"), COLORS)] == COLORS[:4]


def test_more_curves_than_colours_differ_by_dash():
    names = [f"c{i}" for i in range(10)]
    pairs = list(zip(map(to_hex, design_colors(names, COLORS)), map(str, design_dashes(names, COLORS))))
    assert len(set(pairs)) == 10


@pytest.mark.parametrize(
    "draw",
    [
        lambda c: bp.erp.waveform(c, times=T, unit="uV"),
        lambda c: bp.erp.gfp(c, times=T),
        lambda c: bp.decoding.decoding(c, times=T, ylabel="d′", chance=0),
        lambda c: bp.tfr.psd(c, freqs=np.arange(1.0, 42.0), db=False),
        lambda c: bp.behavior.quantiles(c, times=np.arange(41)),
    ],
)
def test_no_two_of_nine_conditions_look_the_same(draw):
    lines = draw(curves([f"c{i}" for i in range(9)])).parts["line"]
    assert len({(to_hex(h.get_color()), str(h.get_linestyle())) for h in lines}) == len(lines) == 9


@pytest.mark.parametrize("n, best", [(2, [2, 1]), (3, [3, 1]), (4, [4, 2, 1]), (6, [6, 3, 2, 1])])
def test_key_rows_are_full(n, best):
    assert key_columns(range(n)) == best


def test_one_key_row_holds_one_colour():
    assert key_columns(FOUR) == [2, 1]


# ---- within


def test_within_error_is_the_one_of_cousineau_and_morey():
    x = np.stack(list(curves().values()))
    new = np.stack(without_subjects(list(x)))
    c = len(x)
    by_hand = (x - x.mean(0) + x.mean((0, 1))).std(1, ddof=1) * np.sqrt(c / (c - 1))
    np.testing.assert_allclose(new.std(1, ddof=1), by_hand)
    np.testing.assert_allclose(new.mean(1), x.mean(1))


def band_height(d):
    path = d.parts["band"][0].get_paths()[0].vertices
    return np.ptp(path[np.isclose(path[:, 0], path[len(path) // 4, 0]), 1])


def test_within_narrows_the_band_and_the_caption_says_so():
    a, b = bp.erp.gfp(curves(), times=T, ci=0.95), bp.erp.gfp(curves(), times=T, within=True)
    assert band_height(b) < 0.3 * band_height(a)
    assert "within subjects (Cousineau–Morey)" in b.caption()
    assert "within subjects" not in a.caption()


def test_mixed_design_needs_the_within_factor_by_name():
    data = {**curves([f"Older/{i}" for i in "AB"], 8), **curves([f"Younger/{i}" for i in "AB"], 5)}
    with pytest.raises(ValueError, match="name the within ones"):
        bp.erp.gfp(data, times=T, within=True)
    bp.erp.gfp(data, times=T, within="Image", factors=("Group", "Image"))
    with pytest.raises(ValueError, match="nothing varies within"):
        bp.erp.gfp({"Older": data["Older/A"], "Younger": data["Younger/A"]}, times=T, within=())


def bars(d):
    """Lengths of the error bars, shortest first."""
    out = []
    for c in d.parts["errorbar"]:
        lines = c.get_segments() if hasattr(c, "get_segments") else [c.get_xydata()] if hasattr(c, "get_xydata") else []
        out += [np.ptp(np.asarray(s)[:, 1]) for s in lines if len(s) > 1]
    return sorted(v for v in out if v > 0)


def test_within_of_a_table():
    df = table()
    kw = dict(x="Object", y="y", hue="Image")
    plain, inside = bp.behavior.points(df, **kw), bp.behavior.points(df, **kw, within=True)
    assert max(bars(inside)) < 0.4 * max(bars(plain))
    assert "within subjects" in inside.caption()
    with pytest.raises(ValueError, match="one condition only"):
        bp.behavior.points(df[(df.subject != "Older0") | (df.index == 0)], **kw, within=True)


def test_trials_are_averaged_per_subject_first():
    df = table()
    trials = pd.concat([df.assign(y=df.y + e) for e in (-1, 0, 1)])
    kw = dict(x="Object", y="y", hue="Image")
    a, b = bp.behavior.points(df, **kw), bp.behavior.points(trials, **kw)
    np.testing.assert_allclose(bars(a), bars(b))
    assert "values were averaged first" in b.caption()
    assert "averaged first" not in a.caption()


def test_curves_have_no_band_unless_asked():
    r = np.random.default_rng(0)
    one = {"A": 0.5 + r.random((8, T.size)) / 10}
    for draw in (bp.erp.gfp, bp.erp.difference, bp.stats.timecourse, bp.microstate.tanova, bp.decoding.decoding):
        assert "band" not in draw(one, times=T).parts
        assert draw(one, times=T, ci=0.95).parts["band"]
    d = bp.eye.looks(one, times=T)
    assert "band" not in d.parts and "n = 8" in d.caption() and "Shading" not in d.caption()


# ---- split


def test_split_panels_share_the_scale_and_the_key():
    d = bp.erp.gfp(curves(), times=T, split="Object", factors=("Object", "Image"))
    a, b = data_axes(d)
    assert a.get_ylim() == b.get_ylim() and a.get_xlim() == b.get_xlim()
    assert [t.get_text() for t in d.fig.legends[0].get_texts()] == ["Intact", "Scrambled"]
    assert a.get_legend() is None


def test_split_by_two_factors_gives_rows_and_columns():
    d = bp.behavior.points(table(), x="Object", y="y", split=("Group", "Image"))
    boxes = [a.get_position() for a in data_axes(d)]
    assert len(boxes) == 4
    assert len({round(b.y0, 3) for b in boxes}) == len({round(b.x0, 3) for b in boxes}) == 2


def test_caption_counts_the_subjects_of_each_panel():
    text = bp.behavior.points(table(), x="Object", y="y", split="Group").caption()
    assert "Older: n = 8" in text and "Younger: n = 5" in text


def test_histogram_panels_use_the_same_bins():
    d = bp.behavior.histogram(table(), x="y", split="Group")
    edges = [np.concatenate([p.get_path().vertices[:, 0] for p in a.patches]) for a in data_axes(d)]
    assert edges[0].min() == edges[1].min() and edges[0].max() == edges[1].max()


def test_one_dataset_figures_draw_one_panel_per_condition():
    r = np.random.default_rng(0)
    d = bp.stats.heatmap({k: r.normal(0, i + 1, (6, 6)) for i, k in enumerate(FOUR)})
    maps = [heat(a) for a in data_axes(d)]
    assert len(maps) == 4 and len({m.get_clim() for m in maps}) == 1


def test_transition_panels_share_the_colour_scale_and_need_no_bar():
    d = bp.microstate.transitions({"A": list("ABABAC"), "B": list("AABBCC")})
    a, b = d.fig.axes
    assert heat(a).get_clim() == heat(b).get_clim()


def test_maps_of_conditions_share_one_colour_bar():
    info = mne.create_info(["Fz", "Cz", "Pz", "C3", "C4", "O1", "O2"], 100.0, "eeg")
    info.set_montage("biosemi64")
    r = np.random.default_rng(0)
    d = bp.topo.topomap({k: r.normal(size=7) for k in FOUR}, info, unit="uV")
    assert len(data_axes(d)) == 4 and len(d.fig.axes) == 5


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: bp.erp.gfp(curves(), times=T, split="Objekt", factors=("Object", "Image")), "Object"),
        (lambda: bp.erp.gfp(curves(list("AB")), times=T, split=1), "split"),
        (lambda: bp.erp.gfp(curves(), times=T, split=0, ax=plt.subplots()[1]), "ax="),
        (lambda: bp.behavior.points(table(), x="Object", y="y", split="Sex"), "Sex"),
    ],
)
def test_errors_say_what_is_wrong(call, message):
    with pytest.raises((ValueError, KeyError), match=message):
        call()


# ---- figures that used to take one condition or drop the rest


def test_qq_draws_every_group():
    assert len(bp.behavior.qq(table(), x="y", hue="Group", split=False).parts["fit"]) == 2


def test_decoding_and_psd_take_conditions():
    r = np.random.default_rng(0)
    auc = {k: 0.5 + r.random((8, T.size)) / 10 for k in "AB"}
    assert len(bp.decoding.decoding(auc, times=T).parts["line"]) == 2
    freqs = np.arange(2.0, 40.0)
    assert len(bp.tfr.psd({k: r.random((8, freqs.size)) for k in "AB"}, freqs=freqs, unit="µV²/Hz").parts["line"]) == 2


SIX, EIGHT = [f"{a}/{b}" for a in "AB" for b in "123"], [f"{n}/{s}" for n in FOUR for s in "LR"]


@pytest.mark.parametrize("names", [FOUR, SIX, EIGHT], ids=len)
def test_crossed_conditions_can_be_saved(names, tmp_path):
    """The lighter tint of the second factor is meant to be light; the checks of ``save`` used to refuse it."""
    data = curves(names)
    values = {k: v.mean(1) for k, v in data.items()}
    drawn = [bp.stats.timecourse(data, times=T), bp.erp.waveform(data, times=T, unit="uV"), bp.behavior.ecdf(values)]
    for i, d in enumerate([*drawn, bp.behavior.points(values)]):
        d.save(tmp_path / f"{i}.png", dpi=80)


def evoked_table():
    """Two groups of people, 3 x 2 conditions within, an Evoked each."""
    info = mne.create_info(["Fz", "Cz", "Pz"], 50, "eeg").set_montage("biosemi64")
    r, rows = np.random.default_rng(0), []
    for s in range(8):
        for name in ("Met/High", "Met/Low", "Lit/High", "Lit/Low", "Rep/High", "Rep/Low"):
            kind, density = name.split("/")
            ev = mne.EvokedArray(r.normal(0, 2e-6, (3, T.size)), info, tmin=T[0])
            group = ("Older", "Younger")[s % 2]
            rows.append({"subject": f"s{s}", "group": group, "type": kind, "density": density, "evoked": ev})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("figure", ["waveform", "waveform_topomap"])
def test_two_factors_within_two_groups_can_be_saved(figure, tmp_path):
    d = getattr(bp.erp, figure)(evoked_table())
    key = [t for own in d.fig.legends for t in own.get_texts()]
    assert {t.get_text() for t in key} == {"Met", "Lit", "Rep", "High", "Low"}
    d.save(tmp_path / "a.png")
    next(t for t in key if t.get_text() == "Low").set_visible(False)
    with pytest.raises(ValueError, match="missing_legend"):  # the dashes are not explained any more
        d.save(tmp_path / "b.png")


@pytest.mark.parametrize("theme", sorted(COLOR_THEMES))
def test_every_theme_can_be_saved(theme, tmp_path):
    with bp.theme(theme=theme):
        bp.stats.timecourse(curves(list("ABCDEF")), times=T).save(tmp_path / "a.png", dpi=80)


def test_invisible_colours_of_the_callers_own_are_still_refused(tmp_path):
    d = bp.stats.timecourse(curves(["A", "B"]), times=T, palette=["#12A594", "#FDF6D0"])
    with pytest.raises(ValueError, match="palette_accessibility"):
        d.save(tmp_path / "a.png", dpi=80)


def test_a_cumulative_curve_ends_at_one():
    d = bp.behavior.ecdf({k: np.random.default_rng(i).normal(3 * i, 1, 30) for i, k in enumerate(FOUR)})
    assert d.ax.get_ylim()[1] < 1.05
    colors = [to_hex(line.get_color()) for line in d.ax.lines]
    assert colors == design_colors(FOUR, [colors[0], colors[2]])


def test_limits_leave_negative_up_alone():
    t = np.linspace(-0.1, 0.5, 61)
    data = {f"{a}/{b}": np.sin(9 * t + i)[None] for i, (a, b) in enumerate((a, b) for a in "XY" for b in "AB")}
    look = {"times": t, "unit": "uV", "invert_y": True}
    one = {k[2:]: v for k, v in data.items() if k[0] == "X"}
    drawn = [
        bp.erp.waveform(one, ylim=(-3, 2), **look),
        bp.erp.waveform(data, split=0, **look),
        bp.compose([bp.erp.waveform.panel(one, **look), bp.erp.waveform.panel(one, **look)]),
    ]
    assert all(ax.yaxis_inverted() for d in drawn for ax in d.fig.axes)
