"""Group panels (time course, null, network, confusion, aperiodic) and scalp maps with uncertainty: drawn numbers are right."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest
from scipy import stats as st

import brainplot as bp
from brainplot._render import topo_uncertainty as tu
from brainplot._render.group_panels import fit_aperiodic

RNG = np.random.default_rng(0)
T = np.linspace(-0.1, 0.5, 61)
X = RNG.normal(size=(12, T.size)).cumsum(1)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def info():
    i = mne.create_info(mne.channels.make_standard_montage("colin27_1020").ch_names[:32], 250.0, "eeg")
    i.set_montage("colin27_1020")
    return i


def _band_edges(ax):
    v = ax.collections[0].get_paths()[0].vertices
    return np.array([[v[v[:, 0] == x, 1].min(), v[v[:, 0] == x, 1].max()] for x in T]).T


def test_timecourse_band_is_the_t_interval_over_subjects():
    ax = bp.stats.plot({"d": X}, kind="timecourse", times=T, band="ci95").ax
    lo, hi = _band_edges(ax)
    want = st.t.interval(0.95, 11, X.mean(0), st.sem(X))
    assert np.allclose([lo, hi], want)
    assert np.allclose(ax.lines[0].get_ydata(), X.mean(0))


def test_timecourse_gives_each_series_its_own_significance_bar():
    on = T > 0.2
    ax = bp.stats.plot({"a": X, "b": X + 1}, kind="timecourse", times=T, sig_mask={"a": on, "b": T > 0.3}).ax
    bars = [ln for ln in ax.lines if getattr(ln, "_brainplot_sig_bar", False)]
    assert len(bars) == 2 and bars[0].get_color() != bars[1].get_color()
    assert bars[0].get_xdata()[0] == pytest.approx(T[on][0], abs=0.011)
    assert len({b.get_ydata()[0] for b in bars}) == 2


def test_timecourse_rejects_mask_for_unknown_series():
    with pytest.raises(ValueError, match="unknown series"):
        bp.stats.plot({"a": X}, kind="timecourse", times=T, sig_mask={"z": T > 0})


def test_other_ordered_axis_keeps_its_own_numbers():
    ax = bp.stats.plot(
        {"a": X[:, :5]}, kind="timecourse", times=[10, 20, 30, 40, 50], time_unit=None, xlabel="Percentile"
    ).ax
    ax.figure.canvas.draw()
    assert ax.get_xlabel() == "Percentile" and max(float(v.get_text()) for v in ax.get_xticklabels()) <= 50


def test_point_ci_hue_draws_every_level_unjoined():
    import pandas as pd

    df = pd.DataFrame({"s": ["a", "b"] * 6, "c": ["x"] * 6 + ["y"] * 6, "v": range(12)})
    ax = bp.behavior.plot(df, x="s", y="v", hue="c", kind="points").ax
    means = [ln for ln in ax.lines if ln.get_label() in ("x", "y")]
    assert [ln.get_label() for ln in means] == ["x", "y"] and len(ax.containers) == 2
    assert all(ln.get_linestyle() == "None" for ln in means)
    assert np.allclose(means[1].get_ydata(), [8, 9])
    with pytest.raises(ValueError, match="no hue"):
        bp.behavior.plot(df, x="s", y="v", hue="c", kind="violin")


@pytest.mark.parametrize("kind", ["bar", "box"])
def test_levels_of_hue_stand_side_by_side(kind):
    import pandas as pd

    df = pd.DataFrame({"s": ["a", "b"] * 6, "c": ["x"] * 6 + ["y"] * 6, "v": range(12)})
    df = df[(df.s != "b") | (df.c != "y")]  # a pair without values leaves its place empty
    ax = bp.behavior.plot(df, x="s", y="v", hue="c", kind=kind).ax
    boxes = [p.get_window_extent() for p in ax.patches]
    middles = [ax.transData.inverted().transform((b.x0 + b.width / 2, 0))[0] for b in boxes]
    assert len(boxes) == 3 and middles[0] < 0 < middles[1] and np.isclose(middles[0] + 1, middles[2])
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["x", "y"]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b"]
    assert sum(len(c.get_offsets()) for c in ax.collections if hasattr(c, "get_offsets")) >= len(df)


@pytest.mark.parametrize("kind", ["points", "bar", "box", "violin", "raincloud", "paired", "histogram", "ecdf"])
def test_behavior_figures_are_wider_than_high(kind):
    ax = getattr(bp.behavior, kind)({"A": np.arange(9.0), "B": np.arange(9.0) + 1}).ax
    ax.figure.canvas.draw()
    box = ax.get_window_extent()
    assert box.width > 1.2 * box.height


def test_box_shows_every_person_or_only_those_beyond_the_whiskers():
    values = {"A": [1.0, 2, 3, 4, 30], "B": [2.0, 3, 4, 5, 6]}
    assert sum(len(c.get_offsets()) for c in bp.behavior.box(values).ax.collections) == 10
    ax = bp.behavior.box(values, show_points=False).ax
    assert not ax.collections and [30.0] in [list(ln.get_ydata()) for ln in ax.lines]


def test_marked_sensors_are_not_joined_by_a_line(info):
    n = len(info["ch_names"])
    d = bp.topo.plot(np.arange(n, dtype=float), info=info, unit="uV", mask=np.arange(n) % 2 == 0)
    marks = [ln for ln in d.ax.lines if ln.get_marker() == "o" and len(ln.get_xdata()) == (n + 1) // 2]
    assert marks and all(ln.get_linewidth() == 0 for ln in marks)


def test_null_p_value_counts_permutations_at_least_as_large():
    null = np.arange(1, 1001.0)
    ax = bp.stats.plot(null, kind="null", observed=981.0).ax
    assert any("p = .020" in t.get_text() for t in ax.texts)
    assert ax.lines[0].get_xdata()[0] == pytest.approx(np.quantile(null, 0.95))
    ax = bp.stats.plot(null, kind="null", observed=5000.0).ax
    assert any("p = .001" in t.get_text() for t in ax.texts)  # never zero


def test_network_draws_only_the_strongest_edges(info):
    n = len(info["ch_names"])
    m = RNG.uniform(0, 0.2, (n, n))
    m = (m + m.T) / 2
    m[2, 9] = m[9, 2] = 0.9
    m[4, 20] = m[20, 4] = 0.8
    ax = bp.stats.network(m, info, n_edges=2).ax
    segs = ax.collections[0].get_segments()
    pos = tu_positions(info)
    assert len(segs) == 2
    assert np.allclose(segs[-1], pos[[2, 9]])
    with pytest.raises(ValueError, match="symmetric"):
        bp.stats.network(np.triu(m), info)


def tu_positions(info):
    from brainplot._render._scalp import _project_scalp_positions

    p = _project_scalp_positions(info)
    return np.asarray(p[0] if isinstance(p, tuple) else p)[:, :2]


def test_confusion_prints_row_shares():
    ax = bp.decoding.plot([[0.5, 0.5], [0.25, 0.75]], kind="confusion", labels=["A", "B"]).ax
    assert [t.get_text() for t in ax.texts] == ["50%", "50%", "25%", "75%"]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Predicted", "True")


def test_aperiodic_fit_recovers_the_slope_despite_a_peak():
    f = np.arange(2, 41.0)
    p = 10 ** (1.5 - 1.3 * np.log10(f)) * (1 + 2.0 * np.exp(-((f - 10) ** 2) / 4))
    off, exp = fit_aperiodic(f, p)
    assert exp == pytest.approx(1.3, abs=0.05) and off == pytest.approx(1.5, abs=0.06)
    assert np.polyfit(np.log10(f), np.log10(p), 1)[1] - 1.5 > 0.06  # an ordinary line is biased by the same peak
    ax = bp.tfr.plot(f, {"m": p}, kind="psd", aperiodic=True).ax
    assert ax._brainplot_stats["m"]["exponent"] == pytest.approx(exp)


def test_uncertainty_summary_matches_scipy():
    x = RNG.normal(1, 2, (20, 32))
    mean, se, half, name = tu.summarise(x)
    lo, hi = st.t.interval(0.95, 19, x.mean(0), st.sem(x))
    assert name == "95% CI" and np.allclose([mean - half, mean + half], [lo, hi]) and np.allclose(se, st.sem(x))


@pytest.mark.parametrize("method", tu.METHODS)
def test_every_uncertainty_map_draws_without_touching_the_data(info, method):
    x = RNG.normal(1, 2, (20, 32))
    before = x.copy()
    d = bp.topo.topomap(x, info, method=method, unit="uV")
    d.fig.canvas.draw()
    assert np.array_equal(x, before) and len(d.fig.axes) >= 2


def test_hop_frames_resample_people_not_channels():
    x = np.repeat(np.arange(5.0)[:, None], 32, 1)  # each person has one flat value
    f = tu.hop_frames(x, 6, seed=1)
    assert f.shape == (6, 32) and np.allclose(f, f[:, :1])


def test_animation_has_one_frame_per_time_and_moves(tmp_path):
    import mne
    from PIL import Image, ImageChops

    info = mne.create_info(["Fz", "Cz", "Pz", "C3", "C4", "Oz", "F3", "F4"], 100.0, "eeg")
    info.set_montage("colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020")
    x = np.sin(np.linspace(0, 6, 50) + np.arange(8)[:, None]) * 2e-6
    ev = mne.EvokedArray(x, info, tmin=0.0)
    for data in (ev, {"A": ev, "B": mne.EvokedArray(-x, info, tmin=0.0)}):
        with Image.open(
            bp.erp.waveform_topomap(data, gif=tmp_path / "a.gif", times=[0.1, 0.2, 0.3], average=0.02, dpi=60)
        ) as im:
            assert im.n_frames == 3 and im.info["loop"] == 0
            one = im.convert("RGB")
            im.seek(2)
            assert ImageChops.difference(one, im.convert("RGB")).getbbox()
    with Image.open(
        bp.erp.waveform_topomap({"A": ev, "B": ev}, gif=tmp_path / "c.gif", picks=["Cz", "Pz"], times=[0.1, 0.2])
    ) as im:
        assert im.n_frames == 2
    with pytest.raises(ValueError, match="Unknown electrodes"):
        bp.erp.waveform_topomap(ev, gif=tmp_path / "d.gif", picks=["Q9"])
    with pytest.raises(ValueError, match="inside the data"):
        bp.erp.waveform_topomap(ev, gif=tmp_path / "b.gif", times=[0.1, 2.0])


def test_house_topomap_is_banded_and_marks_significant_electrodes_with_solid_dots():
    import mne

    from brainplot._style import resolve_style

    info = mne.create_info(["Fz", "Cz", "Pz", "C3", "C4", "Oz", "F3", "F4"], 100.0, "eeg")
    info.set_montage("spherical_1020" if "spherical_1020" in mne.channels.get_builtin_montages() else "standard_1020")
    d = bp.topo.plot(np.linspace(-3, 3, 8), info=info, unit="uV", vlim=(-3, 3), mask=np.arange(8) < 3)
    try:
        im = d.ax.images[0]
        assert im.get_cmap().N == resolve_style("brain-paper").topo_steps and im.get_clim() == (-3, 3)
        dots = [ln for ln in d.ax.lines if ln.get_marker() == "o"]
        assert len(dots) == 1 and len(dots[0].get_xdata()) == 3 and dots[0].get_markerfacecolor() == "#1A1D22"
    finally:
        d.close()


def test_histogram_groups_share_their_bins():
    import pandas as pd

    df = pd.DataFrame(
        {"g": ["a"] * 200 + ["b"] * 20, "v": np.r_[np.random.default_rng(0).normal(0, 1, 200), np.linspace(5, 9, 20)]}
    )
    d = bp.stats.plot(df, value="v", group="g", kind="histogram")
    try:
        assert len({round(p.get_width(), 9) for p in d.ax.patches}) == 1
    finally:
        d.close()


def test_shared_topo_scale_covers_everything_unless_asked_not_to():
    import mne

    from brainplot._guides import shared_topo_scale

    info = mne.create_info(["Fz", "Cz", "Pz", "C3", "C4", "Oz", "F3", "F4"], 100.0, "eeg")
    info.set_montage("spherical_1020" if "spherical_1020" in mne.channels.get_builtin_montages() else "standard_1020")
    weak = [np.linspace(-1, 1, 8)] * 20
    maps = [*weak, np.r_[20.0, np.zeros(7)]]
    (lo, hi), cmap = shared_topo_scale(maps, info)
    assert lo == -hi and hi >= 20 and cmap.N == 256  # smooth house maps
    assert shared_topo_scale(maps, info, coverage=0.98)[0][1] < 20


def test_ribbon_labels_keep_white_only_on_sufficiently_dark_blocks():
    colors = ["#8da594", "#d08d8d", "#12a594", "#d08400", "#111111"]
    d = bp.microstate.ribbon(np.repeat(np.arange(len(colors)), 20), colors=colors)
    ax = d.fig.axes[0]
    assert [t.get_color() for t in ax.texts] == ["black", "black", "white", "white", "white"]
    assert [matplotlib.colors.to_hex(p.get_facecolor()) for p in ax.patches] == colors


@pytest.mark.parametrize("use_arimo", [False, True])
def test_topo_grid_scale_ticks_are_round_times(monkeypatch, use_arimo):
    if use_arimo:
        from brainplot._render import waveform

        waveform.house_families()  # register the bundled fallback font
        monkeypatch.setattr(waveform, "house_families", lambda: ("Arimo",))

    ch = ["Fz", "Cz", "Pz", "Oz"]
    info = mne.create_info(ch, 256.0, "eeg").set_montage("biosemi64")
    times = np.arange(-51, 205) / 256.0  # -199.2 to 796.9 ms
    d = bp.erp.waveform(
        np.random.default_rng(0).normal(size=(4, 256)), info=info, times=times, unit="uV", by="electrode"
    )
    ticks = [[t.get_text() for t in a.get_xticklabels()] for a in d.fig.axes]
    assert ["−200", "0", "800"] in ticks


def test_null_fits_a_narrow_panel_and_shares_name_their_states():
    from brainplot.mosaic import compose_mosaic, panel_spec

    draw = lambda ax: bp.stats.null(
        np.random.default_rng(0).exponential(100, 1000), observed=300.0, ax=ax, compose=True
    )
    d = compose_mosaic([["a", "b"]], {k: panel_spec(draw, (32, 30)) for k in "ab"})
    d.fig.canvas.draw()
    names = [ax.xaxis.label.get_window_extent() for ax in d.fig.axes]
    assert not names[0].overlaps(names[1])
    share = bp.microstate.share(np.random.default_rng(0).integers(0, 3, (10, 20)), times=np.linspace(0, 0.5, 20))
    assert len(share.ax.get_legend().get_texts()) == 3


def test_a_level_that_all_conditions_share_is_not_written():
    from brainplot._design import shown

    assert shown(["Metaphor/High SND", "Metaphor/Low SND"]) == ["High SND", "Low SND"]
    assert shown(["A/x", "A/y", "B/x", "B/y"]) == ["A, x", "A, y", "B, x", "B, y"]
    assert shown(["w/o cue", "w/o tone"]) == ["w/o cue", "w/o tone"]
    assert shown(["Metaphor/High SND"]) == ["Metaphor/High SND"]


def test_names_of_repeated_figures_look_like_panel_names():
    data = bp.datasets.n170_average()
    fig = bp.erp.butterfly_topomap({f"{k}/Upright": data[k] for k in ("Face", "Car")}).fig
    names = [t for ax in fig.axes for t in ax.texts if t.get_text() in ("Face", "Car")]
    assert [t.get_text() for t in names] == ["Face", "Car"]
    plots = [ax for ax in fig.axes if ax.get_ylabel() == "Amplitude (µV)"]
    for ax, t in zip(plots, names, strict=True):
        at = t.get_window_extent(fig.canvas.get_renderer()).x0
        assert t.get_weight() == "bold" and abs(at - ax.get_window_extent().x0) < 0.02 * fig.dpi
