"""The house rules every single figure shares: reference lines, where the key goes, one kind of colour bar."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

matplotlib.use("Agg")

import brainplot as bp
from brainplot._render._axes import _colorbar_ticks_and_labels
from brainplot._tokens import LAYOUT_TOKENS

T = np.linspace(-0.1, 0.5, 121)
RNG = np.random.default_rng(0)


def curves(offset):
    return {n: offset + 0.2 * RNG.standard_normal((12, T.size)) for n in ("A", "B")}


def test_gfp_starts_at_zero_and_difference_keeps_its_negative_side():
    assert bp.erp.gfp(curves(5.0), times=T).ax.get_ylim()[0] == 0
    assert bp.erp.difference(curves(0.0), times=T).ax.get_ylim()[0] < 0


def key_and_panel(d):
    d.fig.canvas.draw()
    return d.ax.get_legend().get_window_extent(), d.ax.get_window_extent()


def through(*corners):
    """Two curves that meet both edges in the middle and run through the named corners; the others stay free."""
    x = np.linspace(0, 1, T.size)
    side = {"left": x < 0.45, "right": x > 0.55, "middle": abs(x - 0.5) < 0.03}
    reach = lambda edge: sum(side[c.split()[1]] for c in (*corners, f"{edge} middle") if edge in c) * 1.0
    return {"Up": reach("upper"), "Down": -reach("lower")}


@pytest.mark.parametrize(
    "taken,free",
    [
        ((), "upper right"),
        (("upper right",), "upper left"),
        (("upper right", "upper left"), "lower right"),
        (("upper right", "upper left", "lower right"), "lower left"),
    ],
)
def test_key_of_one_panel_takes_the_first_free_corner(taken, free):
    d = bp.erp.waveform(through(*taken), times=T - T[0] + 0.01, unit="uV")
    key, panel = key_and_panel(d)
    assert ("upper" in free) == (key.y0 > (panel.y0 + panel.y1) / 2)
    assert ("right" in free) == (key.x0 > (panel.x0 + panel.x1) / 2)


def test_key_with_no_free_corner_makes_the_axis_taller():
    full = {"Up": np.ones(T.size), "Down": -np.ones(T.size)}
    d = bp.erp.waveform(full, times=T, unit="uV")
    plain = bp.erp.waveform(full, times=T, unit="uV", legend=False)
    key, panel = key_and_panel(d)
    assert panel.y0 < key.y0 < key.y1 < panel.y1 and d.ax.get_ylim()[1] > plain.ax.get_ylim()[1]
    assert key.y0 > d.ax.transData.transform((0, 1.0))[1]


def test_key_stays_above_when_the_axis_is_fixed_or_many_panels_share_a_figure():
    full = {"Up": np.ones(T.size), "Down": -np.ones(T.size)}
    key, panel = key_and_panel(bp.erp.waveform(full, times=T, unit="uV", ylim=(-1.05, 1.05)))
    assert key.y0 >= panel.y1
    key, panel = key_and_panel(bp.erp.waveform(full, times=T, unit="uV", legend="above"))
    assert key.y0 >= panel.y1
    fig, axes = plt.subplots(1, 2)
    bp.erp.waveform(full, times=T, unit="uV", ax=axes[0])
    fig.canvas.draw()
    assert axes[0].get_legend().get_window_extent().y0 >= axes[0].get_window_extent().y1


def test_event_line_is_dashed():
    lines = [ln for ln in bp.erp.difference(curves(0.0), times=T).ax.lines if list(ln.get_xdata()) == [0, 0]]
    assert [ln.get_linestyle() for ln in lines] == ["--"]


@pytest.mark.parametrize(("limit", "end"), [(2.5, 2.5), (3.5, 3.5), (8.0, 8.0), (2.8, 2.0), (3.27, 3.0)])
def test_readable_limits_are_their_own_end_ticks(limit, end):
    assert _colorbar_ticks_and_labels(-limit, limit)[0] == [-end, 0.0, end]


def test_colour_bars_share_one_width():
    data = RNG.standard_normal((6, 20))
    figs = [
        bp.tfr.tfr(data, times=T[:20], freqs=np.arange(4, 10)),
        bp.erp.erpimage(RNG.standard_normal((40, 20)), times=T[:20], unit="uV"),
    ]
    for d in figs:
        d.fig.canvas.draw()
        bar = next(a for a in d.fig.axes if a is not d.ax)
        width_mm = bar.get_window_extent().width / d.fig.dpi * 25.4
        assert width_mm == pytest.approx(LAYOUT_TOKENS.cbar_width_mm, abs=0.35)


def test_smoothing_does_not_repeat_the_first_trial():
    trials = np.zeros((200, 20))
    trials[0] = 100.0  # one bad trial at the edge
    shown = bp.erp.erpimage(trials, times=T[:20], unit="uV", sigma=10).ax.images[0].get_array()
    assert np.max(shown) < 10


def test_psd_bands_are_rules_above_the_curves_not_grey_blocks():
    f = np.arange(2, 40)
    ax = bp.tfr.psd(f, 40.0 - f, bands=True, db=False).ax
    assert not ax.patches
    names = [t for t in ax.texts if t.get_text()]
    ax.figure.canvas.draw()
    lowest = min(t.get_window_extent().y0 for t in names)
    assert ax.transData.transform((2, 38.0))[1] <= lowest


@pytest.mark.parametrize("kind", ["single", "times", "row"])
def test_topomap_bar_is_level_with_the_head_circle(kind):
    import mne

    from brainplot._guides import measure_head_outline_bbox_px
    from brainplot._render.topomap import plot_topomap_row

    names = ["Fz", "Cz", "Pz", "C3", "C4", "Oz", "F3", "F4"]
    info = mne.create_info(names, 100.0, "eeg")
    known = mne.channels.get_builtin_montages()
    info.set_montage("spherical_1020" if "spherical_1020" in known else "standard_1020")
    evoked = mne.EvokedArray(np.linspace(-2e-6, 2e-6, 8)[:, None] * np.ones(50), info, tmin=0)
    if kind == "single":
        fig = bp.topo.topomap(evoked.data[:, 0] * 1e6, info=info, unit="uV").fig
    elif kind == "times":
        fig = bp.topo.topomap(evoked, times=[0.1, 0.2, 0.3]).fig
    else:
        fig = plot_topomap_row(evoked, times=[0.1, 0.2, 0.3])
    fig.canvas.draw()
    axes = [a for ax in fig.axes for a in (ax, *ax.child_axes)]
    head = next(b for a in axes if (b := measure_head_outline_bbox_px(a, None)))
    bar = next(a for a in axes if getattr(a, "_colorbar", None)).get_window_extent()
    assert abs((bar.y0 + bar.y1) - (head[1] + head[3])) / 2 < 0.02 * (head[3] - head[1])


def test_waveform_parts_can_be_restyled():
    from matplotlib.colors import to_hex

    y = np.vstack([np.sin(T * 9), np.cos(T * 9)])
    kw = dict(times=T, unit="uV", labels=["A", "B"], windows=[(0.1, 0.2), (0.3, 0.4)])
    ax = bp.erp.waveform(
        y,
        band=np.full_like(y, 0.2),
        band_alpha=0.4,
        window_color=["#ff0000", "#0000ff"],
        window_alpha=0.3,
        legend=False,
        roi_label="Pz",
        name_loc="lower left",
        significance_mask=T > 0.3,
        significance_color="#00aa00",
        significance_width=4,
        significance_y=0.9,
        **kw,
    ).ax
    assert ax.get_legend() is None
    assert [c.get_alpha() for c in ax.collections] == [0.4, 0.4]
    assert [(to_hex(p.get_facecolor()), p.get_alpha()) for p in ax.patches] == [("#ff0000", 0.3), ("#0000ff", 0.3)]
    label = next(t for t in ax.texts if t.get_text() == "Pz")
    assert (label.get_position(), label.get_va()) == ((0.02, 0.04), "bottom")
    bar = next(ln for ln in ax.lines if getattr(ln, "_brainplot_sig_bar", False))
    assert (bar.get_color(), bar.get_linewidth(), bar.get_ydata()[0]) == ("#00aa00", 4, 0.9)
    for bad, says in (
        (dict(band_alpha=2), "band_alpha"),
        (dict(roi_label="Pz", name_loc="middle"), "name_loc"),
        (dict(window_color=["red"]), "window.*1 values for 2"),
    ):
        with pytest.raises(ValueError, match=says):
            bp.erp.waveform(y, **kw, **bad)


def people(n=20):
    import pandas as pd

    base = RNG.normal(500, 80, n)
    a = pd.DataFrame({"sub": range(n), "cond": "A", "rt": base})
    b = pd.DataFrame({"sub": range(n), "cond": "B", "rt": base + RNG.normal(30, 5, n)})
    return pd.concat([a, b.sample(frac=1, random_state=1)], ignore_index=True)  # B in another row order


def test_bar_shows_the_95_percent_interval_and_the_people():
    from scipy import stats

    df = people()
    ax = bp.behavior.bar(df, x="cond", y="rt").ax
    a = df.loc[df.cond == "A", "rt"]
    low, high = stats.t.interval(0.95, len(a) - 1, loc=a.mean(), scale=stats.sem(a))
    ends = [tuple(seg[:, 1]) for c in ax.collections if hasattr(c, "get_segments") for seg in c.get_segments()]
    assert any(np.allclose(e, (low, high)) for e in ends)
    assert sum(len(c.get_offsets()) for c in ax.collections if not hasattr(c, "get_segments")) == len(df)


def test_box_keeps_values_past_the_whiskers():
    ax = bp.behavior.box({"A": [*np.linspace(0, 1, 30), 9.0]}).ax
    assert 9.0 in ax.collections[0].get_offsets()[:, 1] and ax.get_ylim()[1] > 9
    ax = bp.behavior.box({"A": [*np.linspace(0, 1, 30), 9.0]}, show_points=False).ax
    assert any(9.0 in np.asarray(ln.get_ydata()) and ln.get_marker() == "o" for ln in ax.lines)


@pytest.mark.parametrize("ci", [True, False])
def test_paired_joins_each_person_to_themselves(ci):
    df = people()
    ax = bp.behavior.paired(df, x="cond", y="rt", ci=ci).ax
    joined = {tuple(np.round(ln.get_ydata(), 6)) for ln in ax.lines if len(ln.get_xdata()) == 2}
    wide = df.pivot(index="sub", columns="cond", values="rt")
    assert joined >= {tuple(np.round(r, 6)) for r in wide.to_numpy()}
    assert bool(ax.containers) is ci


def test_paired_statistics_match_people_not_rows():
    from scipy import stats

    df = people()
    wide = df.pivot(index="sub", columns="cond", values="rt")
    t = stats.ttest_rel(wide["A"], wide["B"]).statistic
    ax = bp.behavior.paired(df, x="cond", y="rt", annotate_stats=True).ax
    assert any(f"= {t:.2f},".replace("-", "−") in txt.get_text() for txt in ax.texts)


@pytest.mark.parametrize("polarity", ["positive_up", "negative_up"])
def test_no_curve_runs_through_the_name_of_its_window(polarity):
    sign = -1 if polarity == "negative_up" else 1
    waves = {"A": sign * np.exp(-(((T - 0.2) / 0.05) ** 2)), "B": np.zeros(T.size)}
    d = bp.erp.waveform(waves, times=T, unit="uV", windows=[(0.15, 0.25, "N170")], polarity=polarity)
    d.fig.canvas.draw()
    (name,), line = d.parts["window_name"], d.parts["line"][0]
    assert (
        not line.get_transform().transform_path(line.get_path()).intersects_bbox(name.get_window_extent(), filled=False)
    )


@pytest.mark.parametrize("kw", [{}, {"legend_ncol": 1}, {"legend_ncol": 2, "legend_size": 9.0}], ids=str)
def test_key_keeps_the_order_and_the_look_asked_for(kw):
    waves = {f"condition number {i}": np.full((3, T.size), float(i)) for i in range(1, 5)}
    key = bp.erp.gfp(waves, times=T, **kw).ax.get_legend()
    rows = np.array_split([t.get_text()[-1] for t in key.get_texts()], key._ncols)
    assert "".join(np.ravel(rows, order="F")) == "1234"
    assert key.get_texts()[0].get_size() == kw.get("legend_size", key.get_texts()[0].get_size())


@pytest.mark.parametrize("group,centred", [("Older", True), ("A very long name of one group", False)])
def test_electrode_names_stand_above_the_middle_and_clear_of_the_panel_name(group, centred):
    d = bp.erp.waveform(curves(0.0), times=T, unit="uV", roi_label="PO7, PO8, P7, P8", group_label=group, compose=True)
    d.fig.canvas.draw()
    name = next(t for t in d.ax.texts if t.get_text().startswith("PO7")).get_window_extent()
    title = next(t for t in d.ax.texts if t.get_text() == group).get_window_extent()
    panel = d.ax.get_window_extent()
    assert not name.overlaps(title) and name.y0 >= panel.y1
    assert (abs((name.x0 + name.x1 - panel.x0 - panel.x1) / 2) < 2) == centred
