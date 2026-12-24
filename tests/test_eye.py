"""Eye-movement figures: what is drawn is what the table says."""

import numpy as np
import pandas as pd
import pytest

import brainplot as bp

SCREEN = (800, 600)
FIX = pd.DataFrame({"x": [100, 400, 700], "y": [100, 300, 500], "duration": [200, 400, 800]})


def test_scanpath_keeps_order_place_and_duration():
    ax = bp.eye.scanpath(FIX, screen=SCREEN).ax
    dots = ax.collections[0]
    assert np.allclose(dots.get_offsets(), FIX[["x", "y"]])
    sizes = dots.get_sizes()
    assert np.allclose(sizes / sizes[0], [1, 2, 4])  # area, not diameter
    assert [t.get_text() for t in ax.texts] == ["1", "2", "3"]
    assert ax.get_xlim() == (0, 800) and ax.get_ylim() == (600, 0)  # y runs downwards on a screen


def test_columns_of_an_eyelink_report_are_found():
    names = {"x": "CURRENT_FIX_X", "y": "CURRENT_FIX_Y", "duration": "CURRENT_FIX_DURATION"}
    dots = bp.eye.scanpath(FIX.rename(columns=names), screen=SCREEN).ax.collections[0]
    assert np.allclose(dots.get_offsets(), FIX[["x", "y"]])
    with pytest.raises(ValueError, match="duration= one of"):
        bp.eye.scanpath(FIX.drop(columns="duration"), screen=SCREEN)


def test_fixation_map_holds_seconds_at_the_right_place():
    (image,) = bp.eye.fixations(FIX, screen=SCREEN, sigma=10).ax.images
    values = image.get_array()
    row, col = np.unravel_index(values.argmax(), values.shape)
    assert values.max() == pytest.approx(0.8, rel=0.01)
    assert (col * 800 / 480, row * 800 / 480) == pytest.approx((700, 500), abs=2)


def test_main_sequence_recovers_the_exponent_despite_blinks():
    amp = np.geomspace(0.5, 20, 60)
    vel = 100 * amp**0.6
    vel[::10] = 1000
    ax = bp.eye.saccades({"amplitude": amp, "velocity": vel}).ax
    assert ax._brainplot_stats[""]["exponent"] == pytest.approx(0.6, abs=0.03)


def test_looks_must_be_proportions_and_blinks_leave_gaps():
    t = np.linspace(0, 1, 20)
    with pytest.raises(ValueError, match="between 0 and 1"):
        bp.eye.looks({"Target": np.full((4, 20), 40.0)}, times=t)
    xy = np.ones((2, 20))
    xy[:, 5:8] = np.nan
    line = bp.eye.position(xy, times=t).ax.lines[0]
    assert np.isnan(line.get_ydata()[5:8]).all()


def test_dwell_and_regions_draw_like_their_behaviour_figures():
    df = pd.DataFrame(
        [(s, a, c, 500 + s) for s in range(6) for a in ("Text", "Picture") for c in "AB"],
        columns=["sub", "area", "cond", "ms"],
    )
    for draw in (bp.eye.dwell, bp.eye.regions):
        d = draw(df, x="area", y="ms", hue="cond", estimate_color=["red", "blue"])
        assert [t.get_text() for t in d.ax.get_xticklabels()] == ["Text", "Picture"]


def test_numbers_of_close_fixations_move_apart():
    events = pd.DataFrame({"x": [400, 405, 398, 100], "y": [300, 303, 296, 100], "duration": [200] * 4})
    d = bp.eye.scanpath(events, screen=(800, 600))
    d.fig.canvas.draw()
    boxes = [t.get_window_extent() for t in d.ax.texts if t.get_text() in "1234"]
    assert len(boxes) == 4
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1 :])


def test_a_scanpath_per_condition_keeps_the_top_of_the_screen_on_top():
    fix = pd.DataFrame({"x": [100, 700, 400], "y": [50, 90, 550], "duration": [200, 250, 300]})
    both = pd.concat([fix.assign(cond=c) for c in "AB"], ignore_index=True)
    d = bp.eye.scanpath(both, screen=(800, 600), split="cond")
    assert [ax.get_ylim() for ax in d.fig.axes] == [(600, 0)] * 2
