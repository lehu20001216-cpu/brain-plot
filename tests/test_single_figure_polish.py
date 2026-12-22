"""The house rules every single figure shares: reference lines, keys above the plot, one kind of colour bar."""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import brainplot as bp
from brainplot._render._axes import _colorbar_ticks_and_labels, colorbar_extend
from brainplot._tokens import LAYOUT_TOKENS

T = np.linspace(-0.1, 0.5, 121)
RNG = np.random.default_rng(0)


def curves(offset):
    return {n: offset + 0.2 * RNG.standard_normal((12, T.size)) for n in ("A", "B")}


def test_gfp_starts_at_zero_and_difference_keeps_its_negative_side():
    assert bp.erp.gfp(curves(5.0), times=T).ax.get_ylim()[0] == 0
    assert bp.erp.difference(curves(0.0), times=T).ax.get_ylim()[0] < 0


@pytest.mark.parametrize(
    "draw",
    [
        lambda: bp.erp.difference(curves(0.0), times=T),
        lambda: bp.tfr.psd(np.arange(2, 40), np.ones((3, 38)) + np.arange(3)[:, None], labels=["A", "B", "C"]),
    ],
    ids=["difference", "psd"],
)
def test_key_sits_above_the_plot(draw):
    d = draw()
    d.fig.canvas.draw()
    assert d.ax.get_legend().get_window_extent().y0 >= d.ax.get_window_extent().y1


def test_event_line_is_dashed():
    lines = [ln for ln in bp.erp.difference(curves(0.0), times=T).ax.lines if list(ln.get_xdata()) == [0, 0]]
    assert [ln.get_linestyle() for ln in lines] == ["--"]


@pytest.mark.parametrize(("limit", "end"), [(2.5, 2.5), (3.5, 3.5), (8.0, 8.0), (2.8, 2.0), (3.27, 3.0)])
def test_readable_limits_are_their_own_end_ticks(limit, end):
    assert _colorbar_ticks_and_labels(-limit, limit)[0] == [-end, 0.0, end]


def test_bar_ends_in_points_only_when_values_go_beyond():
    im = bp.tfr.tfr(4 * np.ones((5, 20)), times=T[:20], freqs=np.arange(4, 9), vlim=(-2, 2)).ax.collections[0]
    assert colorbar_extend([im], (-2, 2)) == "both"
    assert colorbar_extend([im], (0, 2)) == "max"
    assert colorbar_extend([im], (-5, 5)) == "neither"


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
