"""Regression and performance tests for 2D topographic inset box layout and ERP topo-grid."""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest

from brainplot._render._scalp import _compute_topo_inset_boxes, _project_scalp_positions
from brainplot._render.waveform import (
    _compute_topo_inset_boxes as _waveform_compute_topo_inset_boxes,
    render_erp_topo_grid,
)

AVAIL_MM = (8.0, 12.0, 164.0, 108.0)
FIG_W_MM = 180.0
FIG_H_MM = 130.0


def _make_montage_info(montage_name: str) -> mne.Info:
    montage = mne.channels.make_standard_montage(montage_name)
    info = mne.create_info(list(montage.ch_names), sfreq=250.0, ch_types="eeg")
    info.set_montage(montage)
    return info


def _assert_zero_pairwise_overlap(boxes_mm: list[tuple[float, float, float, float]], tol: float = 1e-9) -> None:
    arr = np.asarray(boxes_mm, dtype=float)
    assert arr.ndim == 2 and arr.shape[1] == 4
    assert np.all(arr[:, 2] > 0.0) and np.all(arr[:, 3] > 0.0)
    n = len(arr)
    for i in range(n):
        x0_i, y0_i, w_i, h_i = arr[i]
        x1_i = x0_i + w_i
        y1_i = y0_i + h_i
        for j in range(i + 1, n):
            x0_j, y0_j, w_j, h_j = arr[j]
            x1_j = x0_j + w_j
            y1_j = y0_j + h_j
            separated = x1_i <= x0_j + tol or x1_j <= x0_i + tol or y1_i <= y0_j + tol or y1_j <= y0_i + tol
            assert separated, f"Inset boxes {i} and {j} overlap: {arr[i]} vs {arr[j]}"


def _assert_valid_canvas_bounds(
    boxes_fig: list[list[float]],
    boxes_mm: list[tuple[float, float, float, float]],
    avail_mm: tuple[float, float, float, float],
    tol: float = 1e-6,
) -> None:
    ax0, ay0, aw, ah = avail_mm
    ax1 = ax0 + aw
    ay1 = ay0 + ah
    for idx, (x0, y0, w, h) in enumerate(boxes_mm):
        assert w > 0.0 and h > 0.0, f"Box {idx} has non-positive size: {(w, h)}"
        assert x0 >= ax0 - tol and x0 + w <= ax1 + tol, f"Box {idx} x-range [{x0}, {x0 + w}] outside [{ax0}, {ax1}]"
        assert y0 >= ay0 - tol and y0 + h <= ay1 + tol, f"Box {idx} y-range [{y0}, {y0 + h}] outside [{ay0}, {ay1}]"
    for idx, (fx0, fy0, fw, fh) in enumerate(boxes_fig):
        assert fw > 0.0 and fh > 0.0, f"Figure box {idx} has non-positive size: {(fw, fh)}"
        assert fx0 >= -tol and fx0 + fw <= 1.0 + tol, f"Figure box {idx} x-range outside [0, 1]"
        assert fy0 >= -tol and fy0 + fh <= 1.0 + tol, f"Figure box {idx} y-range outside [0, 1]"


def test_waveform_reexports_scalp_compute_topo_inset_boxes() -> None:
    assert _waveform_compute_topo_inset_boxes is _compute_topo_inset_boxes


@pytest.mark.parametrize("montage_name,expected_n", [("biosemi128", 128), ("biosemi256", 256)])
def test_high_density_topo_inset_boxes_deterministic_non_overlapping_and_fast(
    montage_name: str, expected_n: int
) -> None:
    info = _make_montage_info(montage_name)
    xy_norm, _ = _project_scalp_positions(info)
    assert len(xy_norm) == expected_n

    t0 = time.perf_counter()
    res1 = _compute_topo_inset_boxes(xy_norm, AVAIL_MM, FIG_W_MM, FIG_H_MM)
    elapsed_s = time.perf_counter() - t0
    res2 = _compute_topo_inset_boxes(xy_norm, AVAIL_MM, FIG_W_MM, FIG_H_MM)

    boxes_fig_1, boxes_mm_1, head_1, size_1 = res1
    boxes_fig_2, boxes_mm_2, head_2, size_2 = res2

    assert len(boxes_fig_1) == expected_n
    assert len(boxes_mm_1) == expected_n
    assert boxes_fig_1 == boxes_fig_2
    assert boxes_mm_1 == boxes_mm_2
    assert head_1 == head_2
    assert size_1 == size_2

    _assert_zero_pairwise_overlap(boxes_mm_1)
    _assert_valid_canvas_bounds(boxes_fig_1, boxes_mm_1, AVAIL_MM)
    assert elapsed_s < 1.0, f"_compute_topo_inset_boxes({montage_name}) took {elapsed_s:.3f}s (expected < 1.0s)"


def test_coincident_and_near_duplicate_sensor_coordinates_separate_deterministically() -> None:
    xy_norm = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [1e-12, 0.0],
            [0.0, 1e-12],
            [0.4, 0.2],
            [0.4, 0.2],
            [-0.4, -0.2],
        ],
        dtype=float,
    )
    res1 = _compute_topo_inset_boxes(xy_norm, AVAIL_MM, FIG_W_MM, FIG_H_MM)
    res2 = _compute_topo_inset_boxes(xy_norm, AVAIL_MM, FIG_W_MM, FIG_H_MM)

    boxes_fig_1, boxes_mm_1, head_1, size_1 = res1
    assert res1 == res2
    assert len(boxes_mm_1) == len(xy_norm)
    assert np.all(np.isfinite(boxes_mm_1))
    assert np.all(np.isfinite(boxes_fig_1))
    assert np.all(np.isfinite(head_1))
    assert size_1[0] > 0.0 and size_1[1] > 0.0

    # Coincident pair (0, 1) must separate deterministically along x with index 0 left of index 1
    assert boxes_mm_1[0][0] < boxes_mm_1[1][0]
    _assert_zero_pairwise_overlap(boxes_mm_1)
    _assert_valid_canvas_bounds(boxes_fig_1, boxes_mm_1, AVAIL_MM)


def test_single_channel_topo_inset_box_unchanged() -> None:
    xy_norm = np.array([[0.0, 0.0]], dtype=float)
    boxes_fig, boxes_mm, head, (bw, bh) = _compute_topo_inset_boxes(xy_norm, AVAIL_MM, FIG_W_MM, FIG_H_MM)
    assert len(boxes_fig) == 1
    assert len(boxes_mm) == 1
    assert np.isclose(bh, min(0.24 * AVAIL_MM[3], 24.0))
    assert np.isclose(bw, bh * 1.35)
    assert head[2] > 0.0
    _assert_valid_canvas_bounds(boxes_fig, boxes_mm, AVAIL_MM)


def test_render_erp_topo_grid_biosemi128_non_overlapping() -> None:
    info = _make_montage_info("biosemi128")
    times = np.linspace(-0.1, 0.5, 61)
    rng = np.random.default_rng(7)
    n_ch = len(info["ch_names"])
    means = rng.normal(0.0, 1.5, size=(2, n_ch, times.size))

    fig, meta = render_erp_topo_grid(
        info,
        times,
        means,
        labels=["Standard", "Target"],
        title="Biosemi-128 ERP Topo Grid",
    )
    try:
        insets = [a for a in fig.axes if getattr(a, "_brainplot_topo_inset", False)]
        assert len(insets) == 128
        boxes_fig = [list(a.get_position().bounds) for a in insets]
        _assert_zero_pairwise_overlap(
            [(b[0] * FIG_W_MM, b[1] * FIG_H_MM, b[2] * FIG_W_MM, b[3] * FIG_H_MM) for b in boxes_fig],
            tol=1e-4,
        )
        assert len(meta["channel_axes"]) == 128
        assert meta["box_size_mm"][0] > 0.0 and meta["box_size_mm"][1] > 0.0
    finally:
        plt.close(fig)
