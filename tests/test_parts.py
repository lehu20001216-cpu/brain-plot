"""Every visible part can be changed; a setting changes the picture or is refused, and never passes unnoticed."""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import mne

import brainplot as bp
from brainplot._parts import LOOKS, PARTS
from brainplot._pipeline import STYLE_OVERRIDE_KEYS

T = np.linspace(-0.2, 0.8, 101)
NAMES = ["Fp1", "Fp2", "F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "O2"]


def info():
    out = mne.create_info(NAMES, 100.0, "eeg")
    out.set_montage("biosemi64")
    return out


def subjects(shift):
    rng = np.random.default_rng(int(shift * 10))
    wave = 4 * np.exp(-(((T - 0.35) / 0.1) ** 2)) * (1 + shift)
    return wave + rng.normal(0, 1.0, (12, T.size))


def people():
    rng = np.random.default_rng(1)
    rows = [
        {"Group": g, "Condition": c, "RT": 600 + 60 * i + 40 * j + rng.normal(0, 50)}
        for i, g in enumerate("AB")
        for j, c in enumerate(["met", "lit"])
        for _ in range(12)
    ]
    return pd.DataFrame(rows)


VALUES = np.cos(np.arange(13))
MASK = np.arange(13) < 4


def waveform(**kw):
    data = {"met": subjects(0.0), "lit": subjects(0.5)}
    window = [(0.3, 0.45, "N400")]
    kw = {"windows": window, "significance_mask": (T > 0.3) & (T < 0.4), "band": "se", "roi_label": "Cz, Pz", **kw}
    return bp.erp.waveform(data, times=T, unit="uV", **kw)


def topomap(**kw):
    return bp.topo.topomap(VALUES, **{"info": info(), "unit": "uV", "mask": MASK, "label": "met", **kw})


def topomap_row(**kw):
    maps = np.stack([VALUES, 0.5 * VALUES])
    kw = {"info": info(), "unit": "uV", "mask": MASK, "times": [0.1, 0.2], **kw}
    return bp.topo.topomap(maps, **kw)


def points(**kw):
    return bp.behavior.points(people(), **{"x": "Condition", "y": "RT", **kw})


def points_by_hue(**kw):
    return points(**{"x": "Group", "hue": "Condition", **kw})


def interaction(**kw):
    return bp.behavior.interaction(people(), x="Group", y="RT", hue="Condition", **kw)


DRAW = {
    "waveform": waveform,
    "topomap": topomap,
    "topomap row": topomap_row,
    "points": points,
    "points by hue": points_by_hue,
    "interaction": interaction,
}
SAMPLE = {
    "color": "#C81E6E",
    "edgecolor": "#C81E6E",
    "alpha": 0.55,
    "linewidth": 3.1,
    "linestyle": ":",
    "size": 7.3,
    "font_size": 11.0,
    "font_weight": "bold",
    "marker": "s",
    "capsize": 6.0,
    "capwidth": 3.0,
    "ncol": 1,
    "length": 0.4,
    "label": "Amplitude",
    "cmap": "viridis",
    "y": 0.5,
}
LOC = {"waveform": "lower right", "topomap": "above"}


def image(d):
    d.fig.canvas.draw()
    out = np.asarray(d.fig.canvas.buffer_rgba()).copy()
    d.close()
    return out


@pytest.fixture(scope="module")
def plain():
    return {n: image(f()) for n, f in DRAW.items()}


def differs(a, b):
    return a.shape != b.shape or (a != b).any()


def settings():
    for name in DRAW:
        for part, props in LOOKS[name.replace(" row", "")].items():
            if (name, part) != ("topomap", "image") and (name, part) != ("topomap row", "image"):
                yield name, part, False
            for prop in props:
                if prop == "show":
                    continue
                value = SAMPLE.get(prop, LOC.get(name.split()[0], "center left"))
                if part == "legend" and prop == "loc":
                    value = "center left"
                if (part, prop) == ("window_label", "font_weight"):
                    value = "normal"
                yield name, part, {prop: value}


@pytest.mark.parametrize("name,part,value", list(settings()), ids=str)
def test_every_part_setting_shows(plain, name, part, value):
    if value is False and part == "sensor":
        pytest.skip("electrodes are off by default")
    assert differs(plain[name], image(DRAW[name](parts={part: value})))


STYLE_SAMPLE = {
    "style": "seaborn-paper",
    "palette": ["#C81E6E", "#1E6EC8"],
    "tone": "warm",
    "visual_tone": "warm",
    "panel_label_case": "upper",
    "polarity": "negative_up",
    "cmap": "viridis",
    "accessible": True,
    "topomap_sensors": True,
    "facecolor": "#FFEEDD",
    "axes_facecolor": "#FFEEDD",
    "text_color": "#C81E6E",
    "linewidth": 3.0,
    "grid": True,
    "spines": ("left", "bottom", "top"),
    "ppt_theme": "dark",
    "font_size": 11.0,
    "marker_size": 7.0,
    "size_mm": (90, 70),
}


def test_every_style_argument_is_covered_here():
    # mode and ppt_transparent change how a style is applied or saved, parts has its own test above
    assert set(STYLE_SAMPLE) == STYLE_OVERRIDE_KEYS - {"mode", "ppt_transparent", "parts"}


@pytest.mark.parametrize("name", DRAW)
@pytest.mark.parametrize("key", STYLE_SAMPLE)
def test_a_style_argument_shows_or_is_refused(plain, name, key):
    try:
        d = DRAW[name](**{key: STYLE_SAMPLE[key]})
    except (TypeError, ValueError) as e:
        assert key in str(e)
        return
    assert differs(plain[name], image(d)), f"{name} took {key} without an effect"


@pytest.mark.parametrize(
    "name,kw",
    [
        ("waveform", {"legend": False}),
        ("waveform", {"legend": "center left"}),
        ("waveform", {"colors": {"lit": "red"}}),
        ("waveform", {"colors": ["red", "blue"]}),
        ("points", {"colors": {"lit": "red"}}),
        ("points by hue", {"colors": ["red", "blue"]}),
        ("points by hue", {"legend": False}),
        ("interaction", {"legend": "center left"}),
        ("topomap", {"colorbar": False}),
        ("topomap row", {"colorbar": False}),
        ("topomap", {"vlim": (-3, 3)}),
        ("waveform", {"xlim": (0, 0.5)}),
        ("waveform", {"title": "Title"}),
    ],
    ids=str,
)
def test_short_arguments_show(plain, name, kw):
    assert differs(plain[name], image(DRAW[name](**kw)))


def test_every_look_uses_a_known_part():
    assert {p for fig in LOOKS.values() for p in fig} <= set(PARTS)


# ---------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    "parts,says",
    [
        ({"lines": {"color": "red"}}, "unknown part 'lines'.*line, band"),
        ({"line": {"colour": "red"}}, "no 'colour'.*alpha, color"),
        ({"line": {"color": "reddish"}}, "not a colour"),
        ({"band": {"alpha": 3}}, "between 0 and 1"),
        ({"line": {"linewidth": [1, 2, 3]}}, "3 values for 2 items"),
        ({"line": 3}, "True, False or a dict"),
    ],
)
def test_wrong_names_and_values_are_named_in_the_error(parts, says):
    with pytest.raises(ValueError, match=says):
        waveform(parts=parts)


def test_styling_a_part_that_is_not_drawn_is_refused_before_saving(tmp_path):
    with pytest.raises(ValueError, match="'window' had no effect"):
        waveform(windows=None, parts={"window": {"color": "red"}}, save=tmp_path / "a.png")
    assert not list(tmp_path.iterdir())
    waveform(windows=None, parts={"window": False}).close()  # nothing to hide is fine


def test_figures_without_parts_say_so():
    with pytest.raises(ValueError, match="not available for this figure yet"):
        bp.behavior.box(people(), x="Condition", y="RT", parts={"box": False})


def test_colors_name_the_conditions():
    with pytest.raises(ValueError, match="'literal'.*met, lit"):
        waveform(colors={"literal": "red"})


# ---------------------------------------------------------------- who wins


def width(d):
    out = d.parts["line"][0].get_linewidth()
    d.close()
    return out


def test_order_library_paper_call_part():
    assert width(waveform()) == 1.2
    with bp.theme(parts={"line": {"linewidth": 2.0}}):
        assert width(waveform()) == 2.0
        assert width(waveform(linewidth=3.0)) == 3.0
        assert width(waveform(linewidth=3.0, parts={"line": {"linewidth": 4.0}})) == 4.0
    assert width(waveform()) == 1.2


def test_paper_can_switch_a_part_off_and_a_call_can_bring_it_back():
    with bp.theme(parts={"legend": False}):
        d = waveform()
        assert "legend" not in d.parts
        assert "legend" in waveform(legend=True).parts
        assert "legend" in waveform(parts={"legend": True}).parts


def test_older_arguments_rank_below_parts():
    d = waveform(band_alpha=0.3, parts={"band": {"alpha": 0.6}})
    assert d.parts["band"][0].get_alpha() == 0.6
    assert waveform(band_alpha=0.3).parts["band"][0].get_alpha() == 0.3


def test_font_size_keeps_proportions():
    d = waveform(font_size=14.0)
    assert d.ax.xaxis.label.get_size() == 14.0
    assert d.parts["legend"][0].get_texts()[0].get_size() == pytest.approx(12.0)


def test_list_gives_one_value_per_curve():
    d = waveform(parts={"line": {"linewidth": [2.5, 0.8]}})
    assert [ln.get_linewidth() for ln in d.parts["line"]] == [2.5, 0.8]


# ---------------------------------------------------------------- objects, combined figures


def test_parts_give_the_matplotlib_objects():
    d = waveform()
    d.parts["band"][0].set_alpha(0.4)
    assert len(d.parts["line"]) == 2
    with pytest.raises(KeyError, match="no part 'dots'.*line"):
        d.parts["dots"]
    assert hasattr(topomap().parts["colorbar"][0], "set_label")


def test_contour_color_does_not_fill_the_rings():
    lines = topomap(parts={"contour": {"color": "white"}}).parts["contour"][0]
    assert not lines.get_facecolor().size or (lines.get_facecolor()[:, 3] == 0).all()


def evokeds():
    amp = np.outer(VALUES, np.exp(-(((T - 0.35) / 0.1) ** 2))) * 3e-6
    return {n: mne.EvokedArray(amp * k, info(), tmin=T[0]) for n, k in (("met", 1.0), ("lit", 0.6))}


def combined(**kw):
    return bp.erp.waveform_topomap(evokeds(), picks=["Pz"], window=(0.3, 0.45), component="N400", **kw)


def test_combined_figure_passes_parts_to_the_panel_named():
    d = combined(parts={"waveform": {"line": {"linewidth": 3.0}}, "topomap": {"head": {"linewidth": 1.7}}})
    assert {ln.get_linewidth() for ln in d.parts["line"]} == {3.0}
    assert {ln.get_linewidth() for ln in d.parts["head"]} == {1.7}


def test_combined_figure_reaches_one_panel_by_number():
    d = combined(parts={"topomap.2": {"head": {"linewidth": 1.7}}})
    widths = [ln.get_linewidth() for ln in d.parts["head"]]
    assert 0 < widths.count(1.7) < len(widths)


def test_combined_figure_refuses_a_panel_it_lacks():
    with pytest.raises(ValueError, match=r"'topomap\.9' had no effect.*topomap\.1"):
        combined(parts={"topomap.9": {"head": False}})


# ---------------------------------------------------------------- meaning stays visible


def test_caption_names_interval_and_counts():
    assert "standard error of the mean" in waveform().caption()
    assert "n = 12 per condition" in waveform().caption()
    assert "95% confidence interval" in waveform(band="ci95").caption()
    assert "Shading" not in waveform(parts={"band": False}).caption()
    given = waveform(band=np.ones((2, T.size)), band_label="95% CI, within subjects")
    assert "95% CI, within subjects" in given.caption()
    assert "supplied by the author" in waveform(band=np.ones((2, T.size))).caption()
    assert "n = 24 per condition" in points().caption()
    assert "single observations" not in points(parts={"point": False}).caption()
    assert waveform(caption="Mine").caption() == "Mine"


def test_caption_states_the_colour_range_and_what_it_cuts():
    assert "−2 to 2 µV." in topomap(vlim=(-2, 2)).caption()
    assert "take the end colours" in topomap(vlim=(-0.5, 0.5)).caption()
    assert "the same for all maps" in topomap_row().caption()


def test_maps_of_a_row_cannot_get_ranges_of_their_own():
    with pytest.raises(ValueError, match="no 'vlim'"):
        topomap_row(parts={"image": {"vlim": (-1, 1)}})


# ---------------------------------------------------------------- style files


@pytest.mark.parametrize("name", DRAW)
def test_saved_style_draws_the_same_picture(tmp_path, name, monkeypatch):
    parts = {"head": {"linewidth": 1.2}, "point": {"alpha": 0.9}, "band": {"alpha": 0.4}}
    with bp.theme(font_size=8.0, palette=["#C81E6E", "#1E6EC8"], parts=parts) as active:
        want = image(DRAW[name]())
        path = active.save(tmp_path / "paper.json")
    looks = {f: {p: {**v, "linewidth": 5.0} for p, v in ps.items()} for f, ps in LOOKS.items()}
    monkeypatch.setattr("brainplot._parts.LOOKS", looks)  # a later release with other defaults
    with bp.theme(bp.Style.load(path)):
        assert not differs(want, image(DRAW[name]()))


def test_other_files_are_refused(tmp_path):
    path = tmp_path / "x.json"
    path.write_text('{"brainplot_style": 99}', encoding="utf-8")
    with pytest.raises(ValueError, match="version 1"):
        bp.Style.load(path)
