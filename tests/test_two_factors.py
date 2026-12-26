"""ERP figures of a 2 x 2 design (ERP CORE N170: object by image) as a reader sees them."""

import pytest

import brainplot as bp


@pytest.fixture(scope="module")
def crossed():
    e = bp.datasets.n170_average()
    return {
        "Face/Intact": e["Face"],
        "Car/Intact": e["Car"],
        "Face/Scrambled": e["Scrambled face"],
        "Car/Scrambled": e["Scrambled car"],
    }


def _letters(d):
    return [t.get_text() for ax in d.fig.axes for t in ax.texts if hasattr(t, "_brainplot_letter")]


def _texts(d):
    return [t.get_text() for ax in d.fig.axes for t in ax.texts]


def test_the_time_axis_names_both_ends_of_an_epoch_that_stops_a_sample_short(crossed):
    d = bp.erp.waveform(crossed, picks="PO8")  # -199.2 to 796.9 ms at 256 Hz
    assert [t.get_text() for t in d.ax.get_xticklabels()] == ["−200", "0", "200", "400", "600", "800"]
    cut = bp.erp.waveform(crossed, picks="PO8", xlim=(-0.1, 0.55))
    assert cut.ax.get_xlim() == pytest.approx((-0.1, 0.55))


def test_all_maps_have_one_letter_and_the_rows_are_named_below(crossed):
    d = bp.erp.waveform_topomap(crossed, picks="PO8", windows=[(0.08, 0.11), (0.11, 0.15), (0.2, 0.28)])
    assert _letters(d) == ["a", "b"]
    assert _texts(d).count("Intact") == _texts(d).count("Scrambled") == 3
    assert d.fig.get_size_inches()[0] * 25.4 < 145


def test_split_chooses_the_panels_also_with_maps_inside(crossed, tmp_path, recwarn):
    d = bp.erp.waveform_topomap(crossed, picks="PO8", windows=(0.11, 0.15), split=1, map_placement="inset")
    d.save(tmp_path / "inset.png")
    assert {"Intact", "Scrambled"} <= {t.strip() for t in _texts(d)}
    frames = [ax for ax in d.fig.axes if ax.child_axes]
    heads = [ax.get_window_extent() for ax in d.fig.axes if getattr(ax, "_brainplot_topo_inset", False)]
    assert len(frames) == 2 and len(heads) == 4
    for frame in frames:  # every pair of maps has its own bar, level with it
        (bar,) = (a.get_window_extent() for a in frame.child_axes)
        assert max(abs(bar.y0 - heads[0].y0), abs(bar.y1 - heads[0].y1)) < d.fig.dpi / 25.4  # 1 mm
    assert not [w for w in recwarn if issubclass(w.category, FutureWarning)]


def test_bars_that_cross_zero_have_one_horizontal_line():
    d = bp.behavior.bar({"A": [-1.0, 2.0, 3.0], "B": [2.0, 3.0, 4.0]})
    assert not d.ax.spines["bottom"].get_visible()
    assert bp.behavior.bar({"A": [1.0, 2.0], "B": [2.0, 3.0]}).ax.spines["bottom"].get_visible()


def test_the_time_axis_of_an_image_names_both_ends_too():
    import numpy as np

    times = np.arange(-51, 205) / 256  # -199.2 to 796.9 ms
    d = bp.stats.raster(np.zeros((3, times.size)) + times, times=times, ch_names=["Fz", "Cz", "Pz"])
    square = bp.decoding.generalization(times, np.full((times.size, times.size), 0.6))
    assert [t.get_text() for t in square.ax.get_yticklabels()] == [t.get_text() for t in square.ax.get_xticklabels()]
    assert [t.get_text() for t in d.ax.get_xticklabels()] == ["−200", "0", "200", "400", "600", "800"]
