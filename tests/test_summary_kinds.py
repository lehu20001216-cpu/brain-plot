"""Core single panels for groups: state raster/share, K curves, effect heatmaps, scatter with fit band."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import brainplot as bp

T = np.linspace(0, 0.9, 10)
LABELS = np.array([["A"] * 5 + ["B"] * 5, ["B"] * 10, ["A"] * 10, ["A"] * 5 + ["B"] * 5])


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_raster_blocks_rows_by_group_without_losing_subjects():
    ax = bp.microstate.plot(LABELS, kind="ribbon", by="subject", times=T, groups=["g1", "g2", "g1", "g2"]).ax
    drawn = np.asarray(ax.images[0].get_array())
    assert drawn.tolist() == (LABELS[[0, 2, 1, 3]] == "B").astype(int).tolist()
    assert [t.get_text() for t in ax.get_yticklabels()] == ["g1\nn = 2", "g2\nn = 2"]


def test_raster_rejects_state_missing_from_order():
    with pytest.raises(ValueError, match="missing from state_order"):
        bp.microstate.plot(LABELS, kind="ribbon", by="subject", times=T, state_order=["A"])


def test_share_is_percent_of_subjects_and_sums_to_100():
    ax = bp.microstate.plot(LABELS, kind="share", times=T).ax
    tops = [c.get_paths()[0].vertices[:, 1].max() for c in ax.collections]
    assert tops == pytest.approx([75.0, 100.0])


def test_curve_draws_mean_over_repeats_and_marks_choice():
    v = np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
    ax = bp.stats.plot({"r": v}, kind="sweep", x=[2, 3, 4], band="sd", mark=3).ax
    assert ax.lines[0].get_ydata().tolist() == [2.0, 3.0, 4.0]
    assert (ax.lines[1].get_xdata()[0], ax.lines[1].get_ydata()[0]) == (3, 3.0)


def test_heatmap_frames_only_significant_cells_and_centres_signed_colours():
    ax = bp.stats.plot(np.array([[0.5, -0.1], [0.2, 0.0]]), kind="heatmap", sig_mask=[[True, False], [False, False]]).ax
    assert ax.images[0].get_clim() == (-0.5, 0.5)
    assert len(ax.patches) == 1
    assert [t.get_text() for t in ax.texts] == ["0.50", "−0.10", "0.20", "0.00"]


def test_scatter_hue_keeps_every_point_and_draws_one_fit():
    df = pd.DataFrame({"x": range(6), "y": [0, 1.2, 1.9, 3.1, 4.2, 4.8], "g": list("aabbab")})
    ax = bp.stats.plot(df, x="x", y="y", hue="g", kind="scatter").ax
    pts = [c for c in ax.collections if c.get_label() in ("a", "b")]
    assert sum(len(c.get_offsets()) for c in pts) == 6
    assert len(ax.lines) == 1
