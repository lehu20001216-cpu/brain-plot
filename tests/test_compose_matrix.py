"""Every single figure in ``bp.compose``: alone, beside another one, and under pressure.

Each case ends in a figure that passes the checks of ``save``, or in an error that says what to change. All pairs take half
an hour: ``python tests/test_compose_matrix.py``.
"""

import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest
import test_parts_as_drawn as single

import brainplot as bp
from brainplot._compose import LegendGuide

T = single.T
PEAK = np.exp(-(((T - 0.15) / 0.05) ** 2))


class _Panels:
    """``bp`` whose figures are not drawn but handed to ``bp.compose``."""

    def __getattr__(self, domain):
        class Domain:
            def __getattr__(self, name):
                return getattr(getattr(bp, domain), name).panel

        return Domain()


def evoked(scale=1.0):
    pattern = np.linspace(-1, 2, 13)[:, None]
    return mne.EvokedArray(scale * 3e-6 * pattern * PEAK, single.info(), tmin=T[0], verbose="error")


def two():
    return {"Face": evoked(), "Car": evoked(0.7)}


def wave(data=None, **options):
    return bp.erp.waveform.panel(data or two(), picks=["O1", "O2"], **options)


def topo(data=None, window=(0.1, 0.2), **options):
    return bp.topo.topomap.panel(data or two(), window=window, **options)


PANELS = {
    **{name: draw for name, draw in single.DRAW.items() if name not in single.COMBINED},
    "waveform": wave,
    "topomap": topo,
}


@pytest.fixture(autouse=True)
def panels(monkeypatch):
    monkeypatch.setattr(single, "bp", _Panels())
    yield
    plt.close("all")


def saved(display, path):
    display.save(path / "figure.png", dpi=100)
    return display


@pytest.mark.parametrize("name", PANELS)
def test_a_figure_alone_and_among_others_can_be_saved(name, tmp_path):
    saved(bp.compose([PANELS[name]()]), tmp_path)
    saved(bp.compose([PANELS[name](), wave()], [topo()]), tmp_path)


@pytest.mark.parametrize("name", [n for n in bp._namespace.FIGURES["erp"] if "_" in n])
def test_a_combined_figure_is_no_panel(name):
    with pytest.raises(TypeError, match="give bp.compose its single figures"):
        getattr(bp.erp, name).panel(two())


CASES = {
    "one condition": lambda: [[wave({"Face": evoked()}), topo({"Face": evoked()})]],
    "eight conditions": lambda: [[wave(many := {f"C{i}": evoked(1 + i / 9) for i in range(8)})], [topo(many)]],
    "long names": lambda: [
        [wave(d := {"Upright faces seen for the first time": evoked(), "Cars repeated after a delay": evoked(0.7)})],
        [topo(d)],
    ],
    "nothing but zeros": lambda: [[wave(flat := {"Face": evoked(0.0), "Car": evoked(0.0)}), topo(flat)]],
    "one sample": lambda: [[topo(window=(0.1, 0.101))]],
    "four in a row": lambda: [[wave() for _ in range(3)]],
    "one column": lambda: [[wave()], [topo()]],
}


@pytest.mark.parametrize("name", CASES)
def test_extreme_figures_can_be_saved(name, tmp_path):
    saved(bp.compose(*CASES[name](), max_width_mm=88 if name == "one column" else 180), tmp_path)


def test_too_many_panels_in_a_row_say_what_to_do():
    with pytest.raises(ValueError, match="more rows"):
        bp.compose([wave() for _ in range(7)])


def test_values_of_another_size_keep_their_own_scale(tmp_path):
    big = {"Face": evoked(1e4), "Car": evoked(7e3)}
    with pytest.warns(UserWarning, match="do not share a scale"):
        d = saved(bp.compose([wave(), wave(big)], [topo(), topo(big)]), tmp_path)
    slots = d.fig._brainplot_compose_slots
    assert slots["0.1"][0].get_ylim()[1] > 100 * slots["0.0"][0].get_ylim()[1]
    assert len([ax for ax in d.fig.axes if hasattr(ax, "_brainplot_cbar_quantity")]) == 2


def test_rows_end_at_the_same_edges_whatever_they_hold(tmp_path):
    square = PANELS["generalization"]
    d = saved(bp.compose([wave(), wave()], [square(), PANELS["confusion"]()], [square()]), tmp_path)
    d.fig.canvas.draw()
    box = {k: axes[0].get_position() for k, axes in d.fig._brainplot_compose_slots.items()}
    assert box["1.0"].x0 == pytest.approx(box["0.0"].x0, abs=0.01)
    assert box["1.1"].x1 > 0.8  # its bar follows
    assert 0.35 < (box["2.0"].x0 + box["2.0"].x1) / 2 < 0.65


def test_windows_go_on_in_the_next_row(tmp_path):
    windows = [(k / 25, k / 25 + 0.03) for k in range(12)]
    d = saved(bp.compose([wave()], [topo(window=windows)]), tmp_path)
    assert [len(axes) for axes in d.fig._brainplot_compose_slots.values()] == [1, 12, 12]
    assert sum(getattr(t, "_brainplot_letter", False) for ax in d.fig.axes for t in ax.texts) == 2


def test_a_long_title_is_wrapped_clear_of_the_electrode_name(tmp_path):
    d = saved(bp.compose([wave(title="Early posterior negativity over occipito-temporal sites"), wave()]), tmp_path)
    ax = d.fig._brainplot_compose_slots["0.0"][0]
    title = next(t for t in ax.texts if "Early" in t.get_text())
    sites = next(t for t in ax.texts if t.get_text() == "O1, O2")
    assert "\n" in title.get_text()
    assert not title.get_window_extent().overlaps(sites.get_window_extent())


def test_a_figure_higher_than_a_page_says_where_to_split():
    with pytest.warns(UserWarning, match=r"a page holds 240.*rows 1 to 4"):
        bp.compose(*[[wave(), wave()] for _ in range(6)])


def test_figures_of_different_kinds_share_one_key(tmp_path):
    d = saved(bp.compose([PANELS["ecdf"](), PANELS["histogram"]()], [PANELS["looks"](), PANELS["pupil"]()]), tmp_path)
    keys = [ax.get_legend() for ax in d.fig.axes if ax.get_legend()] + d.fig.legends
    assert [t.get_text() for t in keys[0].get_texts()] == ["A", "B"] and len(keys) == 1
    assert all(isinstance(g, LegendGuide) for g in d.fig._brainplot_compose_guides["legends"])


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    single.bp = _Panels()
    for a, b in itertools.combinations(PANELS, 2):
        for rows in ([[a, b]], [[a], [b]]):
            try:
                saved(bp.compose(*[[PANELS[n]() for n in row] for row in rows]), Path(tempfile.gettempdir()))
            except Exception as exc:
                print(rows, type(exc).__name__, str(exc)[:300], flush=True)
            plt.close("all")
