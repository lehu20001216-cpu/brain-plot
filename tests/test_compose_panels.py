"""Panels of a composed figure: plot functions as panels, maps on one scale, labels on the outer edge only."""

from functools import partial

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest

import brainplot as bp
from brainplot._guides import measure_head_outline_bbox_px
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


@pytest.mark.slow
@pytest.mark.parametrize("n_groups", [1, 2])
@pytest.mark.parametrize("n", range(1, 9))
def test_condition_maps_leave_no_empty_cell(n, n_groups, info):
    """Any number of condition maps fills its rows with equal heads on one scale; maps below share the plot's edges."""
    rng = np.random.default_rng(n)
    evs = lambda: {f"c{i}": mne.EvokedArray(rng.normal(size=(32, 150)) * 1e-6, info, tmin=-0.1) for i in range(n)}
    data = {f"g{g}": evs() for g in range(n_groups)} if n_groups > 1 else evs()
    d = bp.erp.waveform_topomap(data, picks=info["ch_names"][:1], windows=(0.2, 0.4))
    d.fig.canvas.draw()
    slots, clims = _slots(d), set()
    key = slots["0.0"][0].get_legend()  # a lone waveform holds its key, several share one outside
    assert key is None or (n_groups == 1 and n > 1)  # these noisy curves leave some keys no free corner
    if n > 1:
        key = key or d.fig.legends[0]
        assert n % key._ncols == 0  # the key has no short row either
        looks = {(h.get_color(), h.get_linestyle()) for h in key.legend_handles}
        assert len(looks) == n  # no two conditions look the same
    for g in range(n_groups):
        waveform, topo = (f"{g}.0", f"{g}.1") if n <= 6 else (f"{2 * g}.0", f"{2 * g + 1}.0")
        maps, wave = slots[topo], slots[waveform][0].get_position()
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
        assert below == (n > 6)
        if below:
            heads = [measure_head_outline_bbox_px(m, d.fig.canvas.get_renderer()) for m in maps]
            edges = min(h[0] for h in heads), max(h[2] for h in heads)
            assert np.allclose(edges, np.array([wave.x0, wave.x1]) * d.fig.bbox.width, atol=0.02 * d.fig.dpi)
    assert len(clims) == 1


def test_a_named_figure_is_a_panel_like_its_plot_function():
    """``bp.decoding.decoding`` lists its arguments, so nothing but ``ax`` says that it can go into a panel."""
    specs = {
        "a": partial(bp.decoding.decoding, T, X.mean(0), chance=0.0),
        "b": partial(bp.erp.waveform, {"A": X[:1], "B": X[1:2]}, times=T, unit="uV"),
        "c": partial(bp.behavior.points, {"A": X[:, 0], "B": X[:, 1]}),
    }
    d = compose_mosaic([["a", "b", "c"]], {k: panel_spec(f, (40, 30)) for k, f in specs.items()})
    assert all(_slots(d)[k][0].lines for k in "ab")


@pytest.fixture(scope="module")
def two(info):
    x = np.random.default_rng(3).normal(size=(32, 176)).cumsum(1) * 1e-7
    return {n: mne.EvokedArray(k * x, info, tmin=-0.1, verbose="ERROR") for n, k in (("A", 1.0), ("B", 2.0))}


def _wave_and_maps(two, info, **maps):
    wave, topo = bp.erp.waveform.panel, bp.topo.topomap.panel
    names = info.ch_names
    return bp.compose(
        [wave(two, picks=names[0]), topo(two, windows=(0.1, 0.2), **maps)],
        [wave(two, picks=names[5]), topo(two, windows=(0.3, 0.4), **maps)],
    )


def test_compose_finds_what_the_panels_share(two, info):
    d = _wave_and_maps(two, info)
    s = _slots(d)
    assert len({ax.images[0].get_clim() for k in ("0.1", "1.1") for ax in s[k]}) == 1
    assert (
        len(_bars(d)) == 4 and len({round(b.get_position().height, 6) for b in _bars(d)}) == 1
    )  # one per row of heads
    assert s["0.0"][0].get_ylim() == s["1.0"][0].get_ylim()
    assert len(d.fig.legends) == 1 and s["0.0"][0].get_legend() is None
    assert [s[k][0].get_xlabel() for k in ("0.0", "1.0")] == ["", "Time (ms)"]
    assert d.qa()["fail_count"] == 0


def test_compose_lines_up_rows_letters_and_names(two, info):
    d = _wave_and_maps(two, info, difference=True)
    d.fig.canvas.draw()
    s, r = _slots(d), d.fig.canvas.get_renderer()
    assert np.ptp([s[k][0].get_position().x0 for k in ("0.0", "1.0")]) < 1e-9
    assert np.ptp([b.get_position().x1 for b in _bars(d)]) < 1e-9
    texts = [t for ax in d.fig.axes for t in ax.texts if hasattr(t, "_brainplot_letter")]
    at = {t.get_text(): t.get_window_extent(r).y0 for t in texts}
    assert abs(at["a"] - at["b"]) < 1 and abs(at["c"] - at["d"]) < 1
    names = [s[k][0].yaxis.label.get_window_extent(r).x0 for k in ("0.0", "1.0")]
    assert np.ptp(names) < 1


def test_compose_shades_only_the_windows_the_waveform_asks_for(two, info):
    wave, maps = (
        partial(bp.erp.waveform.panel, two, picks=info.ch_names[0]),
        bp.topo.topomap.panel(two, windows=(0.1, 0.2)),
    )
    beside, above, told = [wave(), maps], [wave()], [wave(mask_window=(0.1, 0.2)), maps]
    shaded = [len(_slots(bp.compose(*rows))["0.0"][0].patches) for rows in ([beside], [above, [maps]], [told])]
    assert shaded == [0, 0, 1]


def test_rows_end_at_one_edge_with_the_bars_outside(two, info):
    """A waveform above maps or an image is as wide as they are; the bar stands to the right of both."""
    three = {**two, "C": two["A"]}
    wave, maps = bp.erp.waveform.panel(two, picks=info.ch_names[0]), bp.topo.topomap.panel(three, windows=(0.1, 0.2))
    power = bp.tfr.tfr.panel(np.outer(np.ones(8), T), times=T, freqs=np.arange(4, 12), unit="dB")
    for below in (maps, power):
        d = bp.compose([wave], [below])
        d.fig.canvas.draw()
        s, r = _slots(d), d.fig.canvas.get_renderer()
        last = s["1.0"][-1]
        edge = measure_head_outline_bbox_px(last, r)[2] if below is maps else last.get_window_extent().x1
        assert abs(s["0.0"][0].get_window_extent().x1 - edge) < 0.02 * d.fig.dpi
        assert _bars(d)[0].get_window_extent().x0 > edge


def test_heads_are_as_large_above_or_below_a_waveform_as_beside_it(two, info):
    wave, maps = bp.erp.waveform.panel(two, picks=info.ch_names[0]), bp.topo.topomap.panel(two, windows=(0.1, 0.2))
    sizes = []
    for rows, k in (
        ([[wave, maps]], "0.1"),
        ([[maps, wave]], "0.0"),
        ([[wave], [maps]], "1.0"),
        ([[maps], [wave]], "0.0"),
    ):
        d = bp.compose(*rows)
        d.fig.canvas.draw()
        box = measure_head_outline_bbox_px(_slots(d)[k][0], d.fig.canvas.get_renderer())
        sizes.append((box[2] - box[0]) / d.fig.dpi)
    assert np.ptp(sizes) < 0.02


def test_names_of_a_row_stand_on_one_line(two, info):
    four = {f"{a}/{b}": e for a, b, e in zip("AABB", "XYXY", [*two.values()] * 2)}
    wave = bp.erp.waveform.panel(four, picks=info.ch_names[0], title="High")
    for row in (
        [wave, bp.topo.topomap.panel(four, windows=(0.1, 0.2))],
        [bp.topo.topomap.panel(four, windows=(0.1, 0.2)), wave],
    ):
        d = bp.compose(row)
        d.fig.canvas.draw()
        texts = [t for a in d.fig.axes for t in a.findobj(matplotlib.text.Text)]
        line = {
            t.get_text(): t.get_window_extent().y0 for t in texts if t.get_text() in ("a", "b", "High", "100–200 ms")
        }
        assert len(line) == 4
        assert np.ptp([line["High"], line["100–200 ms"]]) < 1 and np.ptp([line["a"], line["b"]]) < 1


def test_one_map_beside_a_waveform_fills_its_place(two, info):
    one = {"A": next(iter(two.values()))}
    d = bp.compose([bp.erp.waveform.panel(two, picks=info.ch_names[0]), bp.topo.topomap.panel(one, windows=(0.1, 0.2))])
    d.fig.canvas.draw()
    box = measure_head_outline_bbox_px(_slots(d)["0.1"][0], d.fig.canvas.get_renderer())
    assert (box[2] - box[0]) / d.fig.dpi * 25.4 > 20


def test_named_windows_stand_above_their_maps(two, info):
    maps = [[bp.topo.topomap.panel(two, windows=(a, a + 0.05, f"P{i}"))] for i, a in enumerate((0.1, 0.2, 0.3))]
    d = bp.compose([bp.erp.waveform.panel(two, picks=info.ch_names[0])], *maps)
    assert not _slots(d)["0.0"][0].patches
    assert "P1  200–250 ms" in {t.get_text() for a in d.fig.axes for t in a.findobj(matplotlib.text.Text)}


def test_compose_makes_heads_smaller_until_a_row_fits(two):
    maps = [bp.topo.topomap.panel(two, windows=(a, a + 0.05)) for a in (0.1, 0.2, 0.3)]
    d = bp.compose(maps)
    assert d.fig.get_figwidth() * 25.4 <= 180.01 and len(_bars(d)) == 1


def test_the_bars_of_images_stand_level_with_the_images():
    auc = 0.5 + 0.2 * np.eye(20)
    square = bp.decoding.generalization.panel(np.linspace(0, 0.5, 20), auc, mask=auc > 0.6, chance=0.5)
    power = bp.tfr.tfr.panel(np.outer(np.ones(8), T), times=T, freqs=np.arange(4, 12), unit="dB")
    d = bp.compose([power, square])
    d.fig.canvas.draw()
    middle = [np.mean(ax.get_position().intervaly) for ax in (*_slots(d)["0.0"], *_slots(d)["0.1"], *_bars(d))]
    assert len(middle) == 4 and np.ptp(middle) < 1e-3


def test_keys_of_different_conditions_go_into_their_panels_and_follow_the_settings(two, info):
    """Each key that one panel alone needs stands inside it, shaped by the same arguments as any other key."""
    wave = partial(bp.erp.waveform.panel, picks=info.ch_names[0])
    rows = [wave(two)], [wave({"C": two["A"], "D": two["B"]})]
    d = bp.compose(*rows)
    assert not d.fig.legends and all(s[0].get_legend() for s in _slots(d).values())
    with bp.theme(parts={"legend": {"size": 9.5}}):
        assert {t.get_size() for t in _slots(bp.compose(*rows))["0.0"][0].get_legend().get_texts()} == {9.5}


def test_maps_beside_a_lone_waveform_are_a_block_of_its_height(two, info):
    """The waveform keeps its shape, in a figure of one row and of several."""
    row = [bp.erp.waveform.panel(two, picks=info.ch_names[0]), bp.topo.topomap.panel(two, windows=(0.1, 0.2))]
    d = bp.compose(row)
    d.fig.canvas.draw()
    s, r = _slots(d), d.fig.canvas.get_renderer()
    wave, mm = s["0.0"][0].get_window_extent(), d.fig.dpi / 25.4
    heads = [measure_head_outline_bbox_px(m, r) for m in s["0.1"]]
    assert heads[0][1] > heads[1][3] and abs(heads[0][0] - heads[1][0]) < 1  # one above the other
    assert abs(heads[0][3] - heads[1][1] - wave.height) < 0.5 * mm and wave.width > 1.7 * wave.height
    bars = sorted((b.get_window_extent() for b in _bars(d)), key=lambda b: -b.y0)
    assert len(bars) == 2 and _bars(d)[0].get_ylim() == _bars(d)[1].get_ylim()  # a short one per row, on one scale
    for bar, head in zip(bars, heads):
        assert abs(bar.y0 + bar.y1 - head[1] - head[3]) < mm and bar.height < head[3] - head[1]
    maps = _slots(bp.compose(row, row))["0.1"]
    assert maps[0].get_position().y0 > maps[1].get_position().y1 - 0.02


def _sides_mm(d, k):
    """Left, lower, right and upper side of what panel ``k`` shows; of scalp maps the head circles count, not the noses."""
    d.fig.canvas.draw()
    r = d.fig.canvas.get_renderer()
    boxes = [measure_head_outline_bbox_px(ax, r) or ax.get_window_extent().extents for ax in _slots(d)[k]]
    x0, y0, x1, y1 = zip(*boxes)
    return np.array([min(x0), min(y0), max(x1), max(y1)]) * 25.4 / d.fig.dpi


@pytest.mark.parametrize("size", [None, (180, 100), (150, 130), "double"])
@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_panels_of_a_row_are_equally_high(two, info, n, size):
    """Maps beside a plot, whatever their number and whatever page is asked for."""
    names = dict(zip("ABCDEF"[:n], [*two.values()] * 3))
    wave, maps = bp.erp.waveform.panel(two, picks=info.ch_names[0]), bp.topo.topomap.panel(names, windows=(0.1, 0.2))
    d = bp.compose([wave, maps], [maps, wave], size_mm=size)
    for row in "01":
        (_, low, _, high), (_, low_2, _, high_2) = _sides_mm(d, f"{row}.0"), _sides_mm(d, f"{row}.1")
        assert abs(low - low_2) < 0.5 and abs(high - high_2) < 0.5
    assert d.qa()["fail_count"] == 0


@pytest.mark.parametrize("size", [None, (180, 120), (160, 150)])
@pytest.mark.parametrize("key_below", [True, False])
@pytest.mark.parametrize("n", [2, 3])
def test_a_table_of_maps_ends_with_the_text_below_the_plot_beside_it(two, info, n, key_below, size):
    """With the tick labels; in the row above a key of the whole figure with the name of the axis."""
    names = dict(zip("ABC"[:n], [*two.values()] * 2))
    shown = two if key_below else dict([*two.items()][:1])
    wave = bp.erp.waveform.panel(shown, picks=info.ch_names[0])
    maps = bp.topo.topomap.panel(names, windows=[(0.1, 0.2), (0.3, 0.4)])
    d = bp.compose([wave, maps], [wave, maps], size_mm=size)
    boxes = {k: _sides_mm(d, k) for k in ("0.0", "0.1", "1.0", "1.1")}
    r = d.fig.canvas.get_renderer()
    for row in "01":
        (ax,) = _slots(d)[f"{row}.0"]
        texts = [*ax.get_xticklabels(), *([ax.xaxis.label] if key_below and row == "1" else [])]
        text = min(t.get_window_extent(r).y0 for t in texts if t.get_text()) * 25.4 / d.fig.dpi
        assert abs(boxes[f"{row}.1"][1] - text) < 0.6
        assert abs(boxes[f"{row}.1"][3] - boxes[f"{row}.0"][3]) < 0.5
        heads = sorted((ax.bbox for ax in _slots(d)[f"{row}.1"]), key=lambda b: -b.y0)
        if size is None:  # rows of heads do not crowd each other
            # the axes reach past the head circles by the ears and the nose
            assert (heads[0].y0 - heads[-1].y1 - (n - 2) * heads[0].height) * 25.4 / d.fig.dpi > 2.5 * (n - 1)
    high = [boxes[k][3] - boxes[k][1] for k in ("0.0", "1.0")]
    assert abs(high[0] - high[1]) < 0.5
    assert boxes["0.0"][2] - boxes["0.0"][0] > 1.3 * max(high) or size  # a plot is wider than high
    assert d.qa()["fail_count"] == 0


def test_a_wide_block_of_maps_makes_the_figure_wider_so_that_columns_are_equal(two, info):
    six = dict(
        zip(
            ["Unfamiliar face, upright", "Familiar face, upright", "Scrambled face, upright", "D", "E", "F"],
            [*two.values()] * 3,
        )
    )
    wave, maps = bp.erp.waveform.panel(two, picks=info.ch_names[0]), bp.topo.topomap.panel(six, windows=(0.1, 0.2))
    d = bp.compose([wave, wave], [maps, wave])
    (left, _, right, _), (left_2, _, right_2, _) = _sides_mm(d, "0.1"), _sides_mm(d, "1.1")
    assert abs(left - left_2) < 0.5 and abs(right - right_2) < 0.5


def test_a_panel_of_several_windows_is_a_table(two, info):
    spans = [(0.1, 0.15, "N1"), (0.2, 0.25, "P2"), (0.3, 0.35)]
    d = bp.compose(
        [bp.erp.waveform.panel(two, picks=info.ch_names[0]), bp.topo.topomap.panel(two, windows=spans, difference=True)]
    )
    s = _slots(d)
    assert not s["0.0"][0].patches and len(s["0.1"]) == 9
    a, b, diff = (np.asarray(s["0.1"][i].images[0].get_array()) for i in (1, 4, 7))
    np.testing.assert_allclose(a - b, diff, atol=1e-6)
    names = [t.get_text() for m in s["0.1"] for t in m.texts if t.get_text()]
    assert {"N1\n100–150 ms", "P2\n200–250 ms", "300–350 ms", "A", "B", "A − B"} <= set(names)
    with pytest.raises(ValueError, match="one window"):
        bp.compose([bp.topo.topomap.panel(two, windows=spans, mask=[info.ch_names[0]])])


def test_microstate_templates_are_a_panel_and_the_key_of_the_states(two, info, tmp_path):
    ms, centers = bp.microstate, np.random.default_rng(3).normal(size=(4, 32))
    labels = np.repeat(["S1", "S2", "S3", "S4"], -(-two["A"].times.size // 4))[: two["A"].times.size]
    gfp = [ms.gfp.panel(ev, labels=labels, title=name) for name, ev in two.items()]
    d = bp.compose([ms.templates.panel(centers, info)], gfp)
    assert len(_slots(d)["0.0"]) == 4 and not d.fig.legends
    d.save(tmp_path / "a.png", dpi=80)
    with pytest.raises(ValueError, match="labels="):
        bp.compose([ms.templates.panel(centers, info, title="Maps")])
    ms.templates_gfp({"K-means": centers, "AAHC": centers}, two["A"], windows=(0.0, 0.4)).save(
        tmp_path / "b.png", dpi=80
    )


def test_microstate_conditions_are_named_and_as_wide_as_the_templates(two, info):
    centers = np.random.default_rng(3).normal(size=(4, 32))
    draw = partial(bp.microstate.templates_butterfly_ribbon, centers, windows=(0.0, 0.4))
    d = draw(two, blocks=("topo", "butterfly"))
    assert {"A", "B"} <= {t.get_text() for ax in d.fig.axes for t in ax.findobj(matplotlib.text.Text)}
    d = draw({"A": two["A"]})
    d.fig.canvas.draw()
    s = _slots(d)
    maps, plot = [ax.get_window_extent() for ax in s["topo"]], s["cell_0_0"][0].get_window_extent()
    assert abs(plot.x0 - maps[0].x0) < 0.02 * d.fig.dpi and abs(plot.x1 - maps[-1].x1) < 0.02 * d.fig.dpi


def _texts(axes):
    return [t.get_text() for ax in axes for t in ax.texts if t.get_text()]


def test_solutions_with_more_states_are_rows_and_keep_the_numbers_of_the_states(info, tmp_path):
    six = np.random.default_rng(3).normal(size=(6, 32))
    d = bp.microstate.templates({3: six[[3, 0, 2]], 5: six[[4, 1, 0, 3, 2]], 6: six}, info)
    s = _slots(d)
    assert _texts(s["0"]) == ["S1", "K = 3", "S2", "S3"]
    assert [t for t in _texts(s["1"]) if t[0] == "S"] == ["S1", "S2", "S3", "S4", "S5"]
    assert s["0"][0].get_position().x0 == pytest.approx(s["2"][0].get_position().x0)
    shown = {n: [m.get_array().data for m in (ax.images[0] for ax in s[n])] for n in ("0", "2")}
    for i in range(3):  # the same map has the same number in all rows
        np.testing.assert_allclose(shown["0"][i], shown["2"][i], atol=1e-6)
    d.save(tmp_path / "k.png", dpi=80)
    r = _texts(_slots(bp.microstate.templates({"K = 3": six[:3]}, info, reference=six, correlation=True))["0"])
    assert r.count("r = 1.00") == 3
    with pytest.raises(ValueError, match="labels has no effect"):
        bp.microstate.templates({3: six[:3]}, info, labels=["A", "B", "C"])


@pytest.mark.slow
def test_methods_and_trial_counts_are_compared_with_a_reference(two, tmp_path):
    ms, ref = bp.microstate, np.random.default_rng(3).normal(size=(4, 32))
    look = {"reference": ref, "windows": (0.0, 0.4)}
    sets = {f"M{i}": ref[np.roll(range(4), i)] for i in range(6)}
    d = ms.templates_gfp(sets, two["A"], **look)
    s = _slots(d)
    assert all([t for t in _texts(s[f"tpl_{i}"]) if t[0] == "S"] == ["S1", "S2", "S3", "S4"] for i in range(6))
    assert _texts(s["gfp_0"])[0].startswith("GEV ")
    assert s["tpl_0"][0].get_position().y0 == pytest.approx(s["tpl_2"][0].get_position().y0)  # two rows of three
    d.save(tmp_path / "a.png", dpi=80)
    d = ms.templates_butterfly_ribbon({"A": ref, "B": ref[::-1]}, two, **look)
    assert not any(t.startswith("r = ") for t in _texts(_slots(d)["tpl_1"]))
    shown = ms.templates_butterfly_ribbon({"A": ref, "B": ref[::-1]}, two, correlation=True, **look)
    assert _texts(_slots(shown)["tpl_1"]).count("r = 1.00") == 4
    with pytest.raises(ValueError, match="needs reference="):
        ms.templates_gfp(sets, two["A"], correlation=True)
    d.save(tmp_path / "b.png", dpi=80)
    d = ms.templates_butterfly_ribbon({"A": ref, "B": ref[::-1]}, two, layout="stacked", **look)
    s = _slots(d)
    maps, gfp, wave = (s[k][0].get_position() for k in ("tpl_0", "gfp_0", "wave_0"))
    assert maps.y0 > gfp.y1 and wave.x0 > gfp.x1 and wave.y1 == pytest.approx(maps.y1, abs=0.01)
    d.save(tmp_path / "c.png", dpi=80)
    with pytest.raises(ValueError, match="one set of templates per condition"):
        ms.templates_butterfly_ribbon({"A": ref}, two, **look)


@pytest.mark.slow
def test_tanova_stands_above_the_maps_of_its_windows(two, tmp_path):
    times = two["A"].times
    d = bp.microstate.tanova_gfp_topomap(
        {"A − B": np.abs(np.sin(times))}, two, windows=[(0.1, 0.15), (0.2, 0.3), (0.3, 0.4)], mask=times > 0.2
    )
    s = _slots(d)
    assert len(s["1.0"]) == len(s["1.1"]) == 3
    curve, face = s["0.0"][0].lines[0].get_color(), s["0.1"][0].lines[0].get_color()
    assert matplotlib.colors.to_hex(curve) != matplotlib.colors.to_hex(face)
    four = {**two, "C": two["A"], "D": two["B"]}
    more = bp.microstate.tanova_gfp_topomap(np.abs(np.sin(times)), four, windows=[(0.1, 0.15), (0.2, 0.3)])
    assert [len(_slots(more)[k]) for k in ("1.0", "2.0")] == [4, 4]
    head = s["1.0"][0].get_position().width * d.fig.get_size_inches()[0] * 25.4
    assert head < 22
    d.save(tmp_path / "t.png", dpi=80)


def test_compose_names_a_wrong_panel(two):
    with pytest.raises(TypeError, match="one list of panels per row"):
        bp.compose([bp.erp.waveform])


def test_the_maps_of_a_window_can_be_drawn_alone(two):
    d = bp.topo.topomap(two, windows=(0.1, 0.2), difference=True)
    a, b, diff = (np.asarray(ax.images[0].get_array()) for ax in _slots(d)["0.0"])
    assert np.nanmax(np.abs(a - b - diff)) < 1e-6
    with pytest.raises(ValueError, match="whole figure"):
        bp.topo.topomap(two, windows=(0.1, 0.2), ax=plt.figure().add_subplot())
