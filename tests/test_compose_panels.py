"""Panels of a composed figure: plot functions as panels, maps on one scale, labels on the outer edge only."""

from functools import partial

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest

import brainplot as bp
from brainplot._compose import measure_head_outline_bbox_px
from brainplot.mosaic import compose_mosaic, panel_spec, shared_rounded_vlim, topo_maps_panel_spec

T = np.linspace(-0.1, 0.5, 61)
X = np.random.default_rng(0).normal(size=(12, T.size)).cumsum(1)
WAVE = partial(bp.stats.plot, {"a": X, "b": X + 1}, kind="timecourse", times=T)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def info():
    i = mne.create_info(mne.channels.make_standard_montage("colin27_1020").ch_names[:32], 250.0, "eeg")
    i.set_montage("colin27_1020")
    return i


@pytest.fixture(scope="module")
def maps():
    return list(np.random.default_rng(1).normal(size=(3, 32)))


def _slots(disp):
    return disp.fig._brainplot_compose_slots


def _bars(disp):
    return [ax for ax in disp.fig.axes if hasattr(ax, "_brainplot_cbar_quantity")]


def test_a_plot_function_with_its_data_is_a_panel(info):
    """partial(...) takes ax= and compose=True by itself; the legend then moves to its slot in the layout."""
    ev = mne.EvokedArray(np.random.default_rng(2).normal(size=(32, T.size)) * 1e-6, info, tmin=T[0])
    wave = partial(bp.erp.plot, {"A": ev, "B": ev}, picks=info.ch_names[:1])
    d = compose_mosaic([["w"], ["legend"]], {"w": panel_spec(wave, (60, 40))})
    assert len(d.fig.legends) == 1
    assert _slots(d)["w"][0].get_legend() is None


def test_a_function_of_one_axes_is_called_with_that_axes_only():
    seen = []
    compose_mosaic([["a"]], {"a": panel_spec(lambda ax: seen.append(ax), (40, 30))})
    assert seen and all(isinstance(ax, plt.Axes) for ax in seen)


def test_maps_share_one_scale_and_one_bar(info, maps):
    d = compose_mosaic([["m", "cbar"]], {"m": topo_maps_panel_spec(maps, info, labels=["x", "y", "z"])})
    want = shared_rounded_vlim(maps, info)
    assert [ax.images[0].get_clim() for ax in _slots(d)["m"]] == [want] * 3
    assert len(_bars(d)) == 1
    assert {"x", "y", "z"} <= {t.get_text() for ax in _slots(d)["m"] for t in ax.findobj(matplotlib.text.Text)}


def test_maps_in_volts_get_the_scale_of_the_drawn_microvolts(info, maps):
    clim = [
        _slots(compose_mosaic([["m"]], {"m": topo_maps_panel_spec(v, info, unit=u)}))["m"][0].images[0].get_clim()
        for v, u in ((maps, "µV"), ([m * 1e-6 for m in maps], "V"))
    ]
    assert clim[0] == pytest.approx(clim[1])


def test_maps_fill_rows_and_reject_missing_labels(info, maps):
    assert topo_maps_panel_spec(maps, info, nrow=2).meta["ncol"] == 2
    for wrong in (dict(maps=maps, labels=["x"]), dict(maps=maps, masks=[None]), dict(maps=[])):
        with pytest.raises(ValueError, match="one label and one mask"):
            topo_maps_panel_spec(info=info, **wrong)


def test_quantity_keeps_two_scales_of_one_unit_apart():
    tfr = partial(bp.tfr.plot, np.ones((5, 20)), times=T[:20], freqs=np.arange(4.0, 9), unit="dB")
    d = compose_mosaic(
        [["a", "cbar:dB"], ["b", "cbar:Δ dB"]],
        {
            "a": panel_spec(partial(tfr, vlim=(-3, 3)), (40, 30)),
            "b": panel_spec(partial(tfr, vlim=(-1, 1), quantity="Δ dB"), (40, 30)),
        },
    )
    assert {ax._brainplot_cbar_quantity: ax.get_ylim() for ax in _bars(d)} == {"dB": (-3, 3), "Δ dB": (-1, 1)}


@pytest.mark.parametrize(
    "axes, x, y", [("", "abcd", "abcd"), ("x", "cd", "abcd"), ("y", "abcd", "ac"), ("xy", "cd", "ac")]
)
def test_outer_labels_stay_on_the_lowest_and_leftmost_panels(axes, x, y):
    wave = partial(WAVE, ylabel="AUC", legend=False)
    d = compose_mosaic([["a", "b"], ["c", "d"]], {k: panel_spec(wave, (40, 25)) for k in "abcd"}, outer_labels=axes)
    d.fig.canvas.draw()
    ax = {k: v[0] for k, v in _slots(d).items()}
    ticks = lambda axis: any(t.label1.get_visible() and t.label1.get_text() for t in axis.get_major_ticks())
    assert "".join(k for k in "abcd" if ax[k].get_xlabel()) == x == "".join(k for k in "abcd" if ticks(ax[k].xaxis))
    assert "".join(k for k in "abcd" if ax[k].get_ylabel()) == y == "".join(k for k in "abcd" if ticks(ax[k].yaxis))


def test_outer_labels_ignore_scalp_maps(info, maps):
    """A map has no axis to read the values from, so the panel above it keeps its time axis."""
    d = compose_mosaic(
        [["w"], ["m"]],
        {"w": panel_spec(WAVE, (60, 30)), "m": topo_maps_panel_spec(maps, info)},
        outer_labels="xy",
    )
    assert _slots(d)["w"][0].get_xlabel()


def test_timecourse_legend_can_be_left_to_a_neighbour():
    assert WAVE().ax.get_legend() is not None
    assert WAVE(legend=False).ax.get_legend() is None


def test_panels_with_different_conditions_get_a_legend_each(info):
    ev = mne.EvokedArray(np.random.default_rng(2).normal(size=(32, T.size)) * 1e-6, info, tmin=T[0])
    wave = lambda *names: panel_spec(partial(bp.erp.plot, dict.fromkeys(names, ev), picks=info.ch_names[:1]), (50, 35))
    d = compose_mosaic([["a", "b"], ["legend:a", "legend:b"]], {"a": wave("Go", "Nogo"), "b": wave("Hit", "Miss")})
    d.fig.canvas.draw()
    left, right = sorted(d.fig.legends, key=lambda g: g.get_window_extent().x0)
    assert [[t.get_text() for t in g.get_texts()] for g in (left, right)] == [["Go", "Nogo"], ["Hit", "Miss"]]


@pytest.mark.parametrize("n_groups", [1, 2])
@pytest.mark.parametrize("n", range(1, 9))
def test_condition_maps_leave_no_empty_cell(n, n_groups, info):
    """Any number of condition maps fills its rows with equal heads on one scale; maps below share the plot's edges."""
    rng = np.random.default_rng(n)
    evs = lambda: {f"c{i}": mne.EvokedArray(rng.normal(size=(32, 150)) * 1e-6, info, tmin=-0.1) for i in range(n)}
    data = {f"g{g}": evs() for g in range(n_groups)} if n_groups > 1 else evs()
    d = bp.erp.waveform_topomap(data, picks=info["ch_names"][:1], window=(0.2, 0.4))
    d.fig.canvas.draw()
    slots, clims = _slots(d), set()
    key = slots["wf_0"][0].get_legend()  # a lone waveform holds its key, unless there are too many names for it
    assert key is None or n_groups == 1
    assert key is not None or n_groups == 2 or n > 6
    key = key or d.fig.legends[0]
    assert n % key._ncols == 0  # the key has no short row either
    looks = {(h.get_color(), h.get_linestyle()) for h in key.legend_handles}
    assert len(looks) == n  # no two conditions look the same
    for g in range(n_groups):
        maps, wave = slots[f"topo_{g}"], slots[f"wf_{g}"][0].get_position()
        boxes = [m.get_window_extent() for m in maps]
        rows = {}
        for b in boxes:
            rows.setdefault(round(b.y0), []).append(b.x0)
        assert len(boxes) == n and len({len(r) for r in rows.values()}) == 1
        assert np.ptp([b.width for b in boxes]) < 0.5
        gaps = np.diff(sorted(next(iter(rows.values()))))
        assert not len(gaps) or np.ptp(gaps) < 0.5
        clims |= {m.images[0].get_clim() for m in maps}
        below = maps[0].get_position().y1 < wave.y0
        assert below == (n not in (1, 2, 4))
        if below:
            heads = [measure_head_outline_bbox_px(m, d.fig.canvas.get_renderer()) for m in maps]
            edges = min(h[0] for h in heads), max(h[2] for h in heads)
            assert np.allclose(edges, np.array([wave.x0, wave.x1]) * d.fig.bbox.width, atol=0.02 * d.fig.dpi)
    assert len(clims) == 1
