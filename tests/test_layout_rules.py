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
    assert layout_faults({**AS_DRAWN, **DRAW}[name]().fig) == []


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


@pytest.mark.parametrize("n,windows", [(1, 3), (2, 2), (2, 4), (2, 5), (2, 6), (3, 3), (5, 2)])
def test_several_windows_fill_their_rows(n, windows, tmp_path):
    """Maps of one window stay together, all on one scale and in full rows; every window is named above its maps."""
    data = evokeds(n, 3)
    spans = [(0.1 * i, 0.1 * i + 0.04, f"P{i}00") for i in range(windows)]
    d = bp.erp.waveform_topomap(data, picks=NAMES[:3], windows=spans)
    assert layout_faults(d.fig) == []
    maps = [ax for ax in d.fig.axes if getattr(ax, "_brainplot_is_topomap", False)]
    assert len(maps) == n * windows
    assert len({m.images[0].get_clim() for m in maps}) == 1
    slots = [v for v in d.fig._brainplot_compose_slots.values() if getattr(v[0], "_brainplot_is_topomap", False)]
    assert [len(v) for v in slots] == [n] * windows
    titles = {t.get_text() for ax in d.fig.axes for t in ax.findobj(matplotlib.text.Text)}
    assert {f"{name}  {1000 * lo:g}–{1000 * hi:g} ms" for lo, hi, name in spans} <= titles
    one = bp.erp.waveform_topomap(data, picks=NAMES[:3], window=spans[1][:2])
    alone = [ax for ax in one.fig.axes if getattr(ax, "_brainplot_is_topomap", False)][-1]
    last_condition_second_window = slots[1][-1]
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
