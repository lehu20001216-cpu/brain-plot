"""The house rules of layout hold for every figure whose parts can be styled, and the check itself finds faults."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest
from layout_rules import layout_faults
from test_parts import DRAW, NAMES, info
from test_parts_as_drawn import DRAW as AS_DRAWN

import brainplot as bp


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def evokeds(n, seed=0):
    rng = np.random.default_rng(seed)
    return {f"c{i}": mne.EvokedArray(rng.normal(size=(13, 100)) * 1e-6, info(), tmin=-0.1) for i in range(n)}


@pytest.mark.parametrize("name", [*DRAW, *AS_DRAWN])
def test_single_figures_are_tidy(name):
    faults = layout_faults({**AS_DRAWN, **DRAW}[name]().fig)
    if name == "topomap_erpimage_psd_variance":  # weights on the scalp and activity over time, both without a unit
        faults = [f for f in faults if f != "a.u.: colour bars show 2 ranges"]
    assert faults == []


@pytest.mark.slow
@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("n", range(1, 9))
def test_combined_figure_is_tidy(n, groups):
    data = {f"g{g}": evokeds(n, g) for g in range(groups)} if groups > 1 else evokeds(n)
    d = bp.erp.waveform_topomap(data, picks=NAMES[:3], window=(0.2, 0.4), component="N400")
    assert layout_faults(d.fig) == []


def test_table_of_maps_is_tidy():
    d = bp.topo.table(evokeds(3), components=[("N400", 0.3, 0.5), ("LPC", 0.6, 0.8)])
    assert layout_faults(d.fig) == []


def test_electrodes_stand_in_one_spot_whatever_the_data():
    spots = set()
    for n in (1, 5, 7):
        d = bp.erp.waveform_topomap(evokeds(n, n), picks=NAMES[:3], window=(0.2, 0.4))
        (text,) = [t for ax in d.fig.axes for t in ax.texts if t.get_text() == ", ".join(NAMES[:3])]
        spots.add(text.get_position())
    assert spots == {(0.5, 1.02)}


def _heads(fig, boxes):
    a = np.linspace(0, 2 * np.pi, 100)
    for box in boxes:
        ax = fig.add_axes(box)
        ax.plot(np.cos(a), np.sin(a), color="k")
        ax.set_aspect("equal")
        ax.axis("off")


@pytest.mark.parametrize(
    ("boxes", "says"),
    [
        ([(0.0, 0.5, 0.4, 0.4), (0.5, 0.5, 0.4, 0.4), (0.0, 0.0, 0.4, 0.4)], "rows of maps"),
        ([(0.0, 0.5, 0.4, 0.4), (0.1, 0.0, 0.4, 0.4)], "one column"),
        ([(0.0, 0.5, 0.4, 0.4), (0.5, 0.55, 0.3, 0.3)], "size"),
        ([(0.0, 0.6, 0.4, 0.4), (0.6, 0.0, 0.4, 0.4)], "corner is empty"),
    ],
)
def test_untidy_maps_are_found(boxes, says):
    fig = plt.figure(figsize=(3, 3))
    _heads(fig, boxes)
    assert any(says in fault for fault in layout_faults(fig))


def test_untidy_key_and_bars_are_found():
    fig, (ax, *bars) = plt.subplots(1, 3)
    ax.imshow(np.eye(3))
    for i, bar in enumerate(bars):
        bar._brainplot_cbar_quantity = "main"
        bar.set_ylim(0, i + 1)
    bars[0].set_position([0.5, 0.0, 0.02, 0.6])
    fig.legend(handles=[plt.Line2D([], [], label=c) for c in "abc"], ncol=2)
    faults = " ".join(layout_faults(fig))
    for says in ("3 entries in 2 columns", "differ in width", "off the middle", "2 ranges"):
        assert says in faults


@pytest.mark.slow
@pytest.mark.parametrize("n,windows", [(1, 3), (2, 2), (2, 4), (2, 5), (2, 6), (3, 3), (5, 2)])
def test_several_windows_make_a_table_of_maps(n, windows, tmp_path):
    """A column per window and a row per condition, all on one scale; neighbouring window names do not touch."""
    data = evokeds(n, 3)
    spans = [(0.1 * i, 0.1 * i + 0.04, f"P{i}00") for i in range(windows)]
    d = bp.erp.waveform_topomap(data, picks=NAMES[:3], windows=spans)
    assert layout_faults(d.fig) == []
    maps = [ax for ax in d.fig.axes if getattr(ax, "_brainplot_is_topomap", False)]
    assert len(maps) == n * windows
    assert len({m.images[0].get_clim() for m in maps}) == 1
    assert [m.texts[0].get_text().split("\n")[0] for m in maps[:windows]] == [s[2] for s in spans]
    one = bp.erp.waveform_topomap(data, picks=NAMES[:3], window=spans[1][:2])
    alone = [ax for ax in one.fig.axes if getattr(ax, "_brainplot_is_topomap", False)][-1]
    last_condition_second_window = maps[1 - windows]
    np.testing.assert_allclose(last_condition_second_window.images[0].get_array(), alone.images[0].get_array())
    d.save(tmp_path / "a.png", dpi=80)


def test_inset_maps_take_one_window_and_can_be_saved(tmp_path):
    windows = [(0.1, 0.2), (0.3, 0.4)]
    with pytest.raises(ValueError, match="one window"):
        bp.erp.waveform_topomap(evokeds(2), picks=NAMES[:1], windows=windows, map_placement="inset")
    d = bp.erp.waveform_topomap(evokeds(2), picks=NAMES[:1], windows=windows[:1], map_placement="inset")
    d.save(tmp_path / "a.png", dpi=80)


def test_names_of_close_windows_move_apart():
    from brainplot._house import names_apart

    at, half = names_apart([(0.08, 0.11, "P1"), (0.12, 0.16, "N170"), (0.5, 0.6, "P3"), (0.2, 0.3)], 7, 170, 0.7)
    assert at[1] - at[0] >= half[0] + half[1] - 1e-9 and at[0] < 0.095 and at[1] > 0.14
    assert at[2] == pytest.approx(0.55) and at[3] == pytest.approx(0.25)


def test_flat_colours_reach_every_map():
    values = np.random.default_rng(0).normal(size=13)

    def steps(d):
        return {im.get_cmap().N for ax in d.fig.axes for im in ax.images}

    assert steps(bp.topo.topomap(values, info=info(), unit="uV")) == {256}
    assert steps(bp.topo.topomap(values, info=info(), unit="uV", image_steps=10)) == {10}
    with bp.theme(parts={"image": {"steps": 8}}):
        assert steps(bp.topo.topomap(values, info=info(), unit="uV")) == {8}
        assert 8 in steps(bp.erp.butterfly_topomap(evokeds(1)["c0"]))
    with pytest.raises(ValueError, match="2 to 256"):
        bp.topo.topomap(values, info=info(), unit="uV", image_steps=1)


def test_microstate_default_text_and_height():
    ms = bp.datasets.n170_microstates()
    templates = ms["face"][4]
    evokeds = bp.datasets.n170_average()
    two = {"Face": evokeds["Face"], "Car": evokeds["Car"]}

    figures = [
        bp.microstate.templates_butterfly_ribbon(templates, two, windows=(0.0, 0.6)),
        bp.microstate.templates_gfp(
            {"From faces": templates, "From cars": ms["car"]}, evokeds["Face"], windows=(0.0, 0.6)
        ),
    ]
    for disp in figures:
        texts = [
            t.get_text().strip()
            for t in [*disp.fig.texts, *(txt for ax in disp.fig.axes for txt in ax.texts)]
            if t.get_visible() and t.get_text().strip()
        ]
        assert "GFP" not in texts
        assert not any("r =" in text for text in texts)
        assert disp.fig.get_size_inches()[1] * 25.4 <= 140.0


def test_multiwindow_erp_shared_scale_and_cbar_height():
    evokeds = bp.datasets.n170_average()
    d = bp.erp.waveform_topomap(evokeds, picks=["PO7", "PO8"], windows=[(0.08, 0.12), (0.11, 0.15)])
    maps = [ax for ax in d.fig.axes if getattr(ax, "_brainplot_is_topomap", False)]
    assert len(maps) == len(evokeds) * 2
    assert len({m.images[0].get_clim() for m in maps}) == 1

    cbars = [ax for ax in d.fig.axes if getattr(ax, "_brainplot_cbar_quantity", None)]
    assert len(cbars) == len(evokeds) and len({c.get_ylim() for c in cbars}) == 1  # one per row of maps
    for bar, m in zip(sorted(cbars, key=lambda c: -c.get_position().y0), maps[::2]):
        bar, m = bar.get_position(), m.get_position()
        assert m.y0 < bar.y0 < bar.y1 < m.y1
