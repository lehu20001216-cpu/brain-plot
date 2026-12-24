"""Waveforms at their place on the head: the grid of electrodes, the room each row gets, and what stays free."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import mne
import numpy as np
import pytest

import brainplot as bp
from brainplot._render._scalp import _electrode_grid, _project_scalp_positions

CAP_28 = ("Fp1 Fp2 F7 F3 Fz F4 F8 FC3 FCz FC4 C5 C3 Cz C4 C6 CPz P7 P3 Pz P4 P8 PO7 PO3 PO4 PO8 O1 Oz O2").split()


def _info(montage="biosemi64", names=None):
    cap = mne.channels.make_standard_montage(montage)
    return mne.create_info(list(names or cap.ch_names), 250.0, "eeg").set_montage(cap)


def _grid(info):
    return _electrode_grid(info["ch_names"], _project_scalp_positions(info)[0])


def _draw(info, scale=None, n=2, **kwargs):
    times = np.linspace(-0.2, 0.8, 101)
    size = np.ones(len(info["ch_names"])) if scale is None else np.asarray(scale, dtype=float)
    wave = np.exp(-((times - 0.3) ** 2) / 0.01)
    data = {f"C{k}": mne.EvokedArray(1e-6 * (k + 1) * np.outer(size, wave), info, tmin=-0.2) for k in range(n)}
    return bp.erp.waveform(data, by="electrode", **kwargs)


def _panels(d):
    size = np.tile(d.fig.get_size_inches() * 25.4, 2)
    return np.array([a.get_position().bounds * size for a in d.fig.axes if getattr(a, "_brainplot_topo_inset", False)])


def _overlaps(boxes):
    low, high = boxes[:, None, :2], boxes[:, None, :2] + boxes[:, None, 2:]
    room = np.minimum(high, high.swapaxes(0, 1)) - np.maximum(low, low.swapaxes(0, 1))
    return np.triu((room > 1e-6).all(-1), 1).sum()


def test_28_electrodes_stand_in_level_symmetric_rows_of_at_most_five():
    info = _info(names=CAP_28)
    at = dict(zip(CAP_28, _grid(info).tolist()))
    assert max(c for c, _ in at.values()) == 2
    assert at["P7"][1] == at["Pz"][1] == at["P8"][1]
    for left, right in (("F7", "F8"), ("C3", "C4"), ("PO7", "PO8"), ("O1", "O2")):
        assert at[left] == [-at[right][0], at[right][1]]
    assert at["F7"][0] < at["F3"][0] < at["Fz"][0] == 0


def test_64_electrodes_leave_no_gap_inside_a_row():
    info = _info()
    grid = _grid(info)
    for row in np.unique(grid[:, 1]):
        columns = np.sort(grid[grid[:, 1] == row, 0])
        assert (np.diff(columns) == 1).all() and columns.sum() == 0


@pytest.mark.parametrize("montage", ["biosemi128", "GSN-HydroCel-128"])
def test_caps_without_1020_names_get_a_place_each_near_where_they_sit(montage):
    info = _info(montage)
    grid, xy = _grid(info), _project_scalp_positions(info)[0]
    assert len(np.unique(grid, axis=0)) == len(grid)
    assert np.corrcoef(grid[:, 0], xy[:, 0])[0, 1] > 0.95
    assert np.corrcoef(grid[:, 1], xy[:, 1])[0, 1] > 0.95


@pytest.mark.parametrize("info", [_info(names=CAP_28), _info(), _info("biosemi128"), _info(names=["Cz"])])
def test_panels_never_overlap_and_stay_inside_the_head(info):
    d = _draw(info)
    boxes = _panels(d)
    assert len(boxes) == len(info["ch_names"]) and _overlaps(boxes) == 0
    head = next(a for a in d.fig.axes if getattr(a, "_brainplot_is_background", False))
    centre = head.transData.transform((0, 0)) / d.fig.dpi * 25.4
    radius = head.transData.transform((1, 0))[0] / d.fig.dpi * 25.4 - centre[0]
    assert (np.hypot(*(boxes[:, :2] + boxes[:, 2:] / 2 - centre).T) < radius).all()
    d.close()


def test_rows_share_one_scale_and_quiet_rows_take_less_room():
    info = _info(names=CAP_28)
    d = _draw(info, scale=[9 if n[0] in "PO" else 2 for n in CAP_28])
    axes = {n: a for n, a in zip(CAP_28, (a for a in d.fig.axes if getattr(a, "_brainplot_topo_inset", False)))}
    per_mm = {n: np.ptp(a.get_ylim()) / a.get_position().height for n, a in axes.items()}
    assert np.allclose(list(per_mm.values()), per_mm["Oz"])
    assert axes["Fz"].get_position().height < 0.75 * axes["Oz"].get_position().height
    scale = next(a for a in d.fig.axes if getattr(a, "_brainplot_topo_scale", False))
    assert np.ptp(scale.get_ylim()) / scale.get_position().height == pytest.approx(per_mm["Oz"])
    d.close()


def test_title_and_limits_reach_the_panels(tmp_path):
    d = _draw(_info(names=CAP_28), title="N170", ylim=(-4, 6), xlim=(-0.1, 0.6))
    panels = [a for a in d.fig.axes if getattr(a, "_brainplot_topo_inset", False)]
    assert {a.get_ylim() for a in panels} == {(-4.0, 6.0)} and {a.get_xlim() for a in panels} == {(-0.1, 0.6)}
    assert "N170" in [t.get_text() for t in d.fig.texts]
    d.save(tmp_path / "grid.png")


def test_a_flat_electrode_does_not_stop_saving(tmp_path):
    _draw(_info(names=CAP_28), scale=[n != "Cz" for n in CAP_28]).save(tmp_path / "flat.png")


def test_one_condition_has_no_key():
    d = _draw(_info(names=CAP_28), n=1)
    assert not d.fig.legends
    d.close()
