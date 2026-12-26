"""``colors=`` and ``size_mm=`` are written the same way for every figure."""

from __future__ import annotations

import re
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import brainplot as bp
from test_parts import DRAW as SINGLE
from test_parts import differs, image
from test_parts_as_drawn import DRAW as OTHERS

FIGURES = {**{k: v for k, v in SINGLE.items() if k not in OTHERS}, **OTHERS}
RED, BLUE = "#C8321E", "#1E50C8"
CONDITIONS = {
    **dict.fromkeys(("waveform", "points", "points by hue", "interaction"), ("met", "lit")),
    **dict.fromkeys(
        (
            *("difference", "gfp", "timecourse", "tanova", "quantiles", "pupil", "looks"),
            *("psd", "psd fit", "decoding", "sweep", "scatter", "saccades"),
            *("raincloud", "box", "violin", "bar", "paired", "histogram", "ecdf"),
            *("waveform_tfr", "tanova_gfp_topomap"),
        ),
        ("A", "B"),
    ),
    "erpimage_waveform": ("Fast 20%", "Slow 20%"),
    "position": ("Horizontal", "Vertical"),
}


@pytest.mark.parametrize("name", CONDITIONS)
def test_colors_by_name_or_in_order(name):
    draw, (first, second) = FIGURES[name], CONDITIONS[name]
    by_name = image(draw(colors={second: BLUE, first: RED}))  # the order of a dict means nothing
    assert not differs(by_name, image(draw(colors=[RED, BLUE])))
    assert differs(by_name, image(draw()))
    with pytest.raises(ValueError, match="'nobody'.*it shows"):
        draw(colors={"nobody": RED})
    with pytest.raises(ValueError, match="colors has 1 values for 2"):
        draw(colors=[RED])


def test_one_color_by_name_leaves_the_others_as_they_are():
    d = FIGURES["timecourse"]()
    lines = {ln.get_label(): ln.get_color() for ln in d.ax.lines}
    d = FIGURES["timecourse"](colors={"B": RED})
    assert {ln.get_label(): ln.get_color() for ln in d.ax.lines} == {**lines, "B": RED}


def test_figures_of_one_color_say_which_word_changes_it():
    with pytest.raises(ValueError, match="estimate_color="):
        FIGURES["forest"](colors=[RED, BLUE])
    with pytest.raises(ValueError, match="line_color="):
        FIGURES["envelope"](colors=[RED])


def test_colors_of_numbered_groups():
    import pandas as pd

    df = pd.DataFrame({"sub": np.arange(20), "load": [1, 2] * 10, "rt": np.random.default_rng(0).normal(size=20)})
    look = {"x": "load", "y": "rt"}
    named = image(bp.behavior.box(df, **look, colors={1: RED, 2: BLUE}))
    assert not differs(named, image(bp.behavior.box(df, **look, colors=[RED, BLUE])))


def test_curves_in_one_color_stay_apart():
    d = FIGURES["timecourse"](colors=[RED, RED])
    a, b = (ln for ln in d.ax.lines if ln.get_label() in "AB")
    assert a.get_linestyle() != b.get_linestyle()


@pytest.mark.parametrize("place", ["side", "inset"])
def test_combined_figure_takes_the_names_of_the_data(place):
    from test_parts import combined

    given = {"map_placement": place, "overlay": "conditions", "cond_labels": {"met": "Metaphor"}}
    by_name = image(combined(colors={"lit": BLUE, "met": RED}, **given))
    assert not differs(by_name, image(combined(colors=[RED, BLUE], **given)))
    assert not differs(by_name, image(combined(colors={"lit": BLUE, "Metaphor": RED}, **given)))


def test_colors_of_one_waveform_per_electrode():
    from test_parts import info, NAMES

    waves = np.random.default_rng(0).normal(size=(2, len(NAMES), 50)) * 1e-6
    look = {"by": "electrode", "times": np.arange(50) / 100, "info": info(), "unit": "V", "labels": ["met", "lit"]}
    named = image(bp.erp.waveform(waves, **look, colors={"lit": BLUE, "met": RED}))
    assert not differs(named, image(bp.erp.waveform(waves, **look, colors=[RED, BLUE])))
    assert differs(named, image(bp.erp.waveform(waves, **look)))


# ---------------------------------------------------------------- microstates

T = np.arange(40) / 100
LABELS = np.repeat(["S3", "Unassigned", "S1", "S3"], 10)  # S3 comes first and S2 never
ROWS = np.stack([LABELS, LABELS])
STATES = {
    "coverage": lambda **k: bp.microstate.coverage(LABELS, **k),
    "ribbon": lambda **k: bp.microstate.ribbon(LABELS, times=T, **k),
    "ribbon rows": lambda **k: bp.microstate.ribbon(ROWS, times=T, **k),
    "ribbon by subject": lambda **k: bp.microstate.ribbon(ROWS, times=T, by="subject", **k),
    "share": lambda **k: bp.microstate.share(ROWS, times=T, **k),
    "gfp": lambda **k: bp.microstate.gfp(np.ones((2, 40)) * [[1], [2]], times=T, unit="uV", labels=LABELS, **k),
    "templates": lambda **k: bp.microstate.templates(
        np.random.default_rng(0).normal(size=(3, 13)), _info(), labels=["S1", "S2", "S3"], **k
    ),
}


def _info():
    from test_parts import info

    return info()


def _state_colors(d):
    """The colours in the figure: of fills, frames, names, and maps of a few colours."""
    from matplotlib.colors import is_color_like, to_hex

    found = set()
    for a in d.fig.findobj():
        for get in ("get_facecolor", "get_edgecolor", "get_color"):
            c = getattr(a, get, lambda: None)()
            for one in [c] if is_color_like(c) else [] if c is None else c:
                found.add(to_hex(one))
        if type(getattr(a, "cmap", None)).__name__ == "ListedColormap" and a.cmap.N < 10:
            found |= {to_hex(c) for c in a.cmap.colors}
    return found


@pytest.mark.parametrize("name", STATES)
def test_a_state_has_one_color_in_every_figure(name):
    first, _, third = (c.lower() for c in bp.microstate.STATE_COLOURS[:3])
    found = _state_colors(STATES[name]())
    assert {first, third} <= found


@pytest.mark.parametrize("name", STATES)
def test_state_colors_by_name(name):
    found = _state_colors(STATES[name](colors={"S3": RED}))
    assert RED.lower() in found and bp.microstate.STATE_COLOURS[2].lower() not in found
    with pytest.raises(ValueError, match="'S9'.*it shows"):
        STATES[name](colors={"S9": RED})


def test_samples_without_a_state_get_no_color_in_gfp():
    d = STATES["gfp"]()
    assert "Unassigned" not in {t.get_text() for t in d.fig.legends or [] for t in t.get_texts()}
    assert "belong to no microstate" in d.caption()


def test_the_order_of_named_states_does_not_follow_the_data():
    a, b = (bp.microstate.coverage(np.repeat(names, 10)) for names in (["MS D", "MS B"], ["MS B", "MS D"]))
    assert not differs(image(a), image(b))


def test_transitions_shows_no_state_colors():
    with pytest.raises(ValueError, match="cmap="):
        bp.microstate.transitions(LABELS, colors=[RED])


def test_state_colors_is_the_old_name():
    with pytest.warns(FutureWarning, match="colors="):
        d = bp.microstate.coverage(LABELS, state_colors=[RED, BLUE, "#111111"])
    assert RED.lower() in _state_colors(d)


# ---------------------------------------------------------------- sizes


def _volume():
    grid = np.indices((15, 18, 15)).astype(float) - np.array([5, 7, 8])[:, None, None, None]
    affine = np.diag([12.0, 12.0, 12.0, 1.0])
    affine[:3, 3] = (-87, -120, -70)
    return {"data": 8 * np.exp(-(grid**2).sum(0) / 4), "affine": affine}


def _waves():
    return np.random.default_rng(0).normal(size=(13, 50)) * 1e-6


def _cortex(**k):
    from test_p2_parity_source_3d import _make_stc, _MockBrainRenderer

    return bp.source.cortex(_make_stc(), hemi="both", views="lateral", time=0.1, renderer=_MockBrainRenderer(), **k)


def _cluster_maps(**k):
    values = np.random.default_rng(0).normal(size=(13, 50))
    values[8:11, 20:30] += 4
    return bp.stats.topomap(values, times=np.arange(50) / 100, info=_info(), mask=values > 3, **k)


def _ica(**k):
    from test_parts_as_drawn import ica_sources

    return bp.ica.topomap(ica_sources()[0], **k)


def _factors(**k):
    rng = np.random.default_rng(0)
    data = {f"{a}/{b}": rng.normal(size=(8, 41)) for a in ("Face", "Car") for b in ("Intact", "Scrambled")}
    return bp.stats.timecourse(data, times=np.linspace(-0.2, 0.6, 41), split=1, **k)


def _wave_and_maps(**k):
    from test_parts import combined

    return combined(**k)


def _maps(**k):
    from test_parts import evokeds

    return bp.topo.topomap(evokeds(), **k)


LAYOUTS = {
    "waveform by electrode": lambda **k: bp.erp.waveform(
        _waves(), by="electrode", times=np.arange(50) / 100, info=_info(), unit="V", **k
    ),
    "waveform_topomap": _wave_and_maps,
    "waveform_topomap below": lambda **k: _wave_and_maps(map_placement="below", **k),
    "waveform_topomap inset": lambda **k: _wave_and_maps(map_placement="inset", **k),
    "maps of one window": lambda **k: _maps(windows=(0.3, 0.45), **k),
    "maps of several windows": lambda **k: _maps(windows=[(0.1, 0.2), (0.3, 0.45)], **k),
    "split": _factors,
    "stats.topomap": _cluster_maps,
    "stats.topomap with curves": lambda **k: _cluster_maps(show_waveform=True, **k),
    "ica.topomap": _ica,
    "cortex": _cortex,
    "ortho": lambda **k: bp.source.ortho(**_volume(), **k),
    "glassbrain": lambda **k: bp.source.glassbrain(**_volume(), **k),
}


def _size(d):
    return tuple(float(v) for v in d.fig.get_size_inches() * 25.4)


@pytest.mark.parametrize("name", [*FIGURES, *LAYOUTS])
def test_size_of_the_page_is_the_one_asked(name):
    d = {**FIGURES, **LAYOUTS}[name](size_mm=(150, 110))
    assert _size(d) == pytest.approx((150, 110), abs=0.05)


def test_a_small_spectrogram_is_as_small_as_asked():
    assert _size(FIGURES["tfr"](size_mm=(60, 45))) == pytest.approx((60, 45), abs=0.05)


def _content(d):
    """Size of the page and the left, low, right and top edge of what stands on it, in pixels."""
    d.fig.canvas.draw()
    box, dpi = d.fig.get_tightbbox(), d.fig.dpi
    return (*d.fig.bbox.size, *(dpi * edge for edge in box.extents))


@pytest.mark.parametrize("size", [(110, 60), (180, 60), (120, 120), (220, 90)], ids=str)
def test_panels_fill_the_page(size):
    width, height, left, low, right, top = _content(_wave_and_maps(size_mm=size))
    assert right - left > 0.85 * width and top - low > 0.75 * height


PAGES = {**FIGURES, **LAYOUTS}
SEVERAL = [n for n in PAGES if "_" in n or n in ("split", "maps of several windows")]


@pytest.mark.slow
@pytest.mark.parametrize("size", [(110, 95), (180, 110), (190, 160)], ids=str)
@pytest.mark.parametrize("name", SEVERAL)
def test_nothing_leaves_the_page(name, size):
    width, height, left, low, right, top = _content(PAGES[name](size_mm=size))
    assert left >= 0 and low >= 0 and right <= width and top <= height


def test_a_page_too_small_says_what_it_needs():
    with pytest.raises(ValueError, match="too small: .* at least size_mm=.[0-9]+, [0-9]+"):
        _wave_and_maps(size_mm=(30, 20))


@pytest.mark.slow
@pytest.mark.parametrize("name", ["waveform_topomap", "templates_gfp", "tanova_gfp_topomap", "split"])
def test_the_smallest_page_holds_everything(name):
    size, d = (20, 20), None
    for _ in range(5):  # as a reader would: take the size the message gives
        try:
            d = PAGES[name](size_mm=size)
            break
        except ValueError as refused:
            size = [int(n) for n in re.findall("[0-9]+", str(refused).split("at least size_mm=")[1])]
    width, height, left, low, right, top = _content(d)
    assert left >= 0 and low >= 0 and right <= width and top <= height


def test_the_colorbar_of_components_is_no_taller_than_the_maps():
    d = PAGES["ica.topomap"](size_mm=(90, 80))
    d.fig.canvas.draw()
    head, *_, bar = (ax.get_window_extent().height for ax in d.fig.axes)
    assert bar < 1.5 * head


def test_size_of_a_composed_figure():
    data = {n: np.random.default_rng(0).normal(size=(6, 41)) for n in "AB"}
    panel = bp.stats.timecourse.panel(data, times=np.linspace(-0.2, 0.6, 41))
    assert _size(bp.compose([panel, panel], size_mm=(160, 50))) == pytest.approx((160, 50), abs=0.05)


def test_size_of_a_figure_in_given_axes_is_refused():
    from matplotlib.figure import Figure

    with pytest.raises(ValueError, match="size_mm= has no effect"):
        FIGURES["timecourse"](ax=Figure().add_subplot(), size_mm=(80, 60))
