"""``inset=`` of a waveform panel: scalp maps inside the frame, clear of the curves."""

import warnings

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import pytest

import brainplot as bp

INFO = mne.create_info(["Fz", "Cz", "Pz", "Oz", "C3", "C4", "P3", "P4", "F3", "F4"], 250.0, "eeg")
INFO.set_montage("easycap-M1")
T = np.arange(-0.1, 0.6, 1 / 250)
wave = bp.erp.waveform.panel


@pytest.fixture(autouse=True)
def close():
    yield
    plt.close("all")


def evokeds(names, sign=1.0):
    shape = np.exp(-(((T - 0.35) / 0.08) ** 2)) * 8e-6 * sign
    data = {n: np.linspace(0.2, 1, 10)[:, None] * shape * (1 + 0.4 * i) for i, n in enumerate(names)}
    return {n: mne.EvokedArray(v, INFO.copy(), tmin=T[0], verbose="ERROR") for n, v in data.items()}


def clear(ax):
    """No curve point lies under a head."""
    ax.figure.canvas.draw()
    curves = [ax.transData.transform(np.column_stack(q.get_data())) for q in ax.lines if len(q.get_xdata()) > 10]
    return not any(a.get_window_extent().contains(*p) for a in ax.child_axes for c in curves for p in c)


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("window, heads", [((0.3, 0.4), 2), ([(0.1, 0.2), (0.3, 0.4)], 4)])
def test_heads_stand_clear_of_the_curves(sign, window, heads, tmp_path):
    d = bp.compose([wave(evokeds("AB", sign), picks="Pz", inset=window)])
    ax = d.fig.axes[0]
    assert sum(len(a.images) > 0 and a.images[0].get_clim()[1] > 0 and bool(a.lines) for a in ax.child_axes) == heads
    assert clear(ax)
    spans = [t for t in ax.texts if t.get_text().endswith(" ms")]
    assert spans == sorted(spans, key=lambda t: (t.get_position()[0], -t.get_position()[1]))  # in the order of time
    drawn = np.ptp([v for q in ax.lines if len(q.get_xdata()) > 10 for v in q.get_ydata()])
    assert drawn > 0.65 * np.ptp(ax.get_ylim())  # the curves lead; the heads take what is left
    d.save(tmp_path / "a.png", dpi=80)


def heads(fig):
    return [a for ax in fig.axes for a in ax.child_axes if a.images and a.lines]


def bars(fig):
    return [a for ax in fig.axes for a in ax.child_axes if not a.lines]


@pytest.mark.parametrize("second, scales", [((0.25, 0.35), 1), ((0.1, 0.2), 2)])  # the later one is far weaker
def test_heads_share_one_scale_unless_values_are_far_apart(second, scales):
    panels = [wave(evokeds("AB"), picks="Pz", inset=(0.3, 0.4)), wave(evokeds("CD"), picks="Cz", inset=second)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = bp.compose(panels).fig
    assert len({a.images[0].get_clim() for a in heads(fig)}) == scales
    assert [len([a for a in ax.child_axes if a in bars(fig)]) for ax in fig.axes if ax.child_axes] == [1, 1]


def test_waveforms_of_the_same_conditions_keep_one_axis():
    fig = bp.compose([wave(evokeds("AB", s), picks="Pz", inset=(0.3, 0.4)) for s in (1.0, 0.5)]).fig
    frames = [ax for ax in fig.axes if ax.child_axes]
    assert len(frames) == 2 and frames[0].get_ylim() == frames[1].get_ylim()


def test_a_table_of_people_gives_maps_of_all_channels():
    rows = [(f"s{i}", c, ev) for i in range(3) for c, ev in evokeds("AB").items()]
    table = pd.DataFrame(rows, columns=["subject", "condition", "evoked"])
    ours = bp.compose([wave(table, picks="Pz", hue="condition", inset=(0.3, 0.4))])
    plain = bp.compose([wave(evokeds("AB"), picks="Pz", inset=(0.3, 0.4))])
    for a, b in zip(heads(ours.fig), heads(plain.fig), strict=True):
        np.testing.assert_allclose(
            np.ma.filled(a.images[0].get_array(), 0), np.ma.filled(b.images[0].get_array(), 0), atol=1e-9
        )
    assert "n = 3." in ours.caption()


@pytest.mark.parametrize("n, rows", [(1, 1), (2, 1), (3, 3), (4, 2)])
def test_frames_stay_wide(n, rows):
    d = bp.compose([wave(evokeds([f"{i}a", f"{i}b"]), picks="Pz", inset=(0.3, 0.4)) for i in range(n)])
    boxes = [ax.get_window_extent() for ax in d.fig.axes if ax.child_axes]
    assert len(boxes) == n and len({round(b.y0) for b in boxes}) == rows
    assert all(b.width > 1.45 * b.height for b in boxes)
    heads = [a.get_window_extent().width for ax in d.fig.axes for a in ax.child_axes if a.images and a.lines]
    assert np.ptp(heads) < 1


def test_one_evoked_per_subject_gives_the_same_maps():
    one = evokeds("AB")
    many = {n: [v, v] for n, v in one.items()}
    a, b = (
        bp.compose([wave(q, picks="Pz", inset=(0.3, 0.4))]).fig.axes[0].child_axes[0].images[0] for q in (one, many)
    )
    np.testing.assert_allclose(np.ma.filled(a.get_array(), 0), np.ma.filled(b.get_array(), 0), atol=1e-9)


def test_time_limits_bring_their_own_ticks():
    d = bp.compose([wave(evokeds("AB"), picks="Pz", xlim=(-0.2, 0.8))])  # recorded from -100 to 596 ms
    assert [q.get_text() for q in d.fig.axes[0].get_xticklabels()] == ["−200", "0", "200", "400", "600", "800"]


def test_what_does_not_fit_is_refused():
    with pytest.raises(ValueError, match="no room"):
        bp.compose([wave(evokeds("ABCDEF"), picks="Pz", inset=(0.3, 0.4), size=(40, 30))])
    with pytest.raises(ValueError, match="Evoked"):
        bp.compose([wave({"A": np.zeros(len(T))}, times=T, inset=(0.3, 0.4))])
