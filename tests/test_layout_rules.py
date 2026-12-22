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
    assert spots == {(1.0, 1.02)}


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
