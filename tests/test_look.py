"""bp.look: a figure with a known style is drawn, read back, and drawn again."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest

import brainplot as bp

T = np.linspace(-0.1, 0.6, 351)
COLORS = ("#0072BD", "#D95319", "#00A900")


@pytest.fixture(scope="module")
def picture(tmp_path_factory):
    """Two plots over one image with a colour bar, 180 mm wide."""
    fig = plt.figure(figsize=(180 / 25.4, 110 / 25.4), facecolor="white")
    for x0, n in ((0.08, 3), (0.56, 2)):
        ax = fig.add_axes((x0, 0.6, 0.36, 0.34))
        for i in range(n):
            ax.plot(T, np.sin(9 * T + i), color=COLORS[i], lw=1.4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_linewidth(0.8)
    ax = fig.add_axes((0.08, 0.1, 0.74, 0.34))
    im = ax.imshow(np.outer(np.arange(40.0), np.ones(80)), aspect="auto", cmap="viridis", origin="lower")
    ax.set_axis_off()
    fig.colorbar(im, cax=fig.add_axes((0.87, 0.1, 0.02, 0.34)))
    path = tmp_path_factory.mktemp("look") / "paper.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


@pytest.fixture(scope="module")
def look(picture):
    return bp.look.read(picture, width_mm=180)


def _far(a, b):
    a, b = (np.array(matplotlib.colors.to_rgb(c)) for c in (a, b))
    return np.abs(a - b).max()


def test_read_measures_colours_bar_frame_and_strokes(look):
    assert all(min(_far(c, m) for m in look.colors) < 0.03 for c in COLORS)
    ends = matplotlib.colormaps["viridis"]([0.0, 1.0])
    assert _far(look.cmap[0], ends[0]) < 0.08 and _far(look.cmap[-1], ends[1]) < 0.08 and look.cmap_steps is None
    assert set(look.spines) == {"left", "bottom"} and look.grid is None and look.background == "#FFFFFF"
    assert look.linewidth == pytest.approx(1.4, abs=0.35)


def test_read_finds_the_layout(look):
    assert [p.kind for p in look.panels] == ["axes", "axes", "image"]
    assert look.layout() == [["a", "b"], ["c", "c"]]
    assert look.panels[0].box[2] == pytest.approx(0.36 * 180, abs=4)
    assert "panel c" in look.describe()


def test_look_survives_saving_and_correction(look, tmp_path):
    assert bp.look.load(look.save(tmp_path / "a.json")) == look
    assert look.change(font="Times New Roman").style().font == "Times New Roman"


def test_apply_changes_the_figure_and_then_steps_back(look):
    from brainplot._style import resolve_active_style

    before = resolve_active_style()
    with look.apply():
        d = bp.erp.plot(np.stack([np.sin(9 * T), np.cos(9 * T)]), times=T, labels=["A", "B"], unit="uV")
        drawn = [ln.get_color() for ln in d.ax.lines if len(ln.get_xdata()) > 2]
        d.close()
    assert [matplotlib.colors.to_hex(c).upper() for c in drawn[:2]] == list(look.colors[:2])
    assert resolve_active_style() == before


def test_mosaic_fills_every_panel(look):
    line = lambda ax: ax.plot(T, np.sin(9 * T))
    d = look.mosaic({"a": line, "b": line, "c": line})
    try:
        w, h = np.array(d.fig.get_size_inches()) * 25.4
        assert w > h
    finally:
        d.close()
    with pytest.raises(ValueError, match="has panels"):
        look.mosaic({"a": line})


def test_curves_keep_clear_of_the_maps_inside_a_plot(look):
    from dataclasses import replace

    boxes = ((0.6, 0.7, 0.2, 0.25), (0.6, 0.05, 0.2, 0.25))
    one = look.change(panels=(replace(look.panels[0], insets=boxes),))
    fig, ax = plt.subplots()
    y = np.sin(20 * T)
    ax.plot(T, y)
    assert len(one.inset_axes(ax, "a")) == 2
    at = ax.transLimits.transform(np.c_[T, y])
    under = at[(at[:, 0] > 0.6) & (at[:, 0] < 0.8), 1]
    assert under.max() < 0.7 and under.min() > 0.3
    plt.close(fig)


def test_scalp_map_details_follow_the_look(look):
    info = mne.create_info(["Fz", "Cz", "Pz", "C3", "C4", "Oz", "F3", "F4"], 100.0, "eeg")
    info.set_montage("spherical_1020" if "spherical_1020" in mne.channels.get_builtin_montages() else "standard_1020")
    v = np.linspace(-3, 3, 8)
    with look.change(contours="none", sensors=True).apply():
        d = bp.topo.plot(v, info=info, unit="uV", vlim=(-3, 3))
    try:
        dots = [c for c in d.ax.collections if type(c).__name__ == "PathCollection"]
        assert len(dots) == 1 and dots[0].get_facecolor()[0, 3] == 1  # solid, never a hollow ring
        assert d.ax.images[0].get_cmap().N == 256
    finally:
        d.close()


def test_source_traces_and_envelope_are_different_figures():
    m = np.abs(np.random.default_rng(0).normal(size=(12, len(T))))
    a, b = (bp.source.plot(m, times=T, kind=k) for k in ("traces", "envelope"))
    try:
        assert len(a.ax.collections[0].get_segments()) == 12  # every vertex
        assert any(t.get_text() == "Min–Max" for t in b.ax.get_legend().get_texts())
    finally:
        a.close()
        b.close()


def test_read_refuses_what_it_cannot_measure():
    with pytest.raises(ValueError, match="larger copy"):
        bp.look.read(np.zeros((40, 40, 3), np.uint8))
    with pytest.raises(ValueError, match="no panels"):
        bp.look.Look().layout()
