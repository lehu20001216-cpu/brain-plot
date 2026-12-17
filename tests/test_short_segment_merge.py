"""Differential parity, edge-case, and O(N log N) scaling tests for short-segment merging."""

from __future__ import annotations

import time

import numpy as np
import pytest

from brainplot._slide_helpers import _merge_legacy, merge_short, runs
from brainplot.compute import _eliminate_short_segments, backfit_microstates


def _ref_eliminate_short_segments(
    labels: np.ndarray,
    sim: np.ndarray,
    min_samples: int,
) -> tuple[np.ndarray, int]:
    """Previous reference shortest-first implementation for differential parity testing."""
    lab = np.asarray(labels, dtype=int).copy()
    if min_samples <= 1 or lab.size <= 1:
        return lab, 0

    n_merged = 0
    while True:
        rs = runs(lab)
        if len(rs) <= 1:
            break
        short = [(b - a, i, a, b) for i, (a, b, _) in enumerate(rs) if (b - a) < min_samples]
        if not short:
            break
        short.sort(key=lambda item: (item[0], item[2]))
        _, i, a, b = short[0]
        neighbors = [rs[j][2] for j in (i - 1, i + 1) if 0 <= j < len(rs)]
        if not neighbors:
            break
        best_nb = max(neighbors, key=lambda t: float(sim[a:b, t].mean()))
        lab[a:b] = best_nb
        n_merged += 1
    return lab, n_merged


def _ref_merge_legacy(lab: np.ndarray, sim: np.ndarray, min_samples: int) -> np.ndarray:
    """Previous reference chronological implementation for differential parity testing."""
    lab = np.asarray(lab, dtype=int).copy()
    if min_samples <= 1 or lab.size <= 1:
        return lab
    for _ in range(max(10, len(lab))):
        short = [r for r in runs(lab) if r[1] - r[0] < min_samples]
        if not short:
            break
        changed = False
        for a, _, s in short:
            rs = runs(lab)
            i = next((i for i, r in enumerate(rs) if r[0] == a and r[2] == s), None)
            if i is None or rs[i][1] - rs[i][0] >= min_samples:
                continue
            nb = [rs[j][2] for j in (i - 1, i + 1) if 0 <= j < len(rs)]
            if nb:
                a, b = rs[i][:2]
                lab[a:b] = max(nb, key=lambda t: sim[a:b, t].mean())
                changed = True
        if not changed:
            break
    return lab


@pytest.mark.parametrize("seed", [0, 1, 2, 7, 19, 42, 99, 123])
@pytest.mark.parametrize("k", [2, 3, 4, 6])
@pytest.mark.parametrize("min_samples", [2, 3, 5, 10, 25])
def test_randomized_bit_for_bit_parity_all_merge_modes(seed: int, k: int, min_samples: int) -> None:
    rng = np.random.default_rng(seed * 1000 + k * 100 + min_samples)
    n = int(rng.integers(12, 180))
    sim = rng.random((n, k))
    labels = sim.argmax(axis=1).astype(int)
    orig = labels.copy()

    got_elim, got_n = _eliminate_short_segments(labels, sim, min_samples)
    ref_elim, ref_n = _ref_eliminate_short_segments(labels, sim, min_samples)
    np.testing.assert_array_equal(got_elim, ref_elim)
    assert got_n == ref_n

    got_short = merge_short(labels, sim, min_samples)
    np.testing.assert_array_equal(got_short, ref_elim)

    got_legacy = _merge_legacy(labels, sim, min_samples)
    ref_legacy = _ref_merge_legacy(labels, sim, min_samples)
    np.testing.assert_array_equal(got_legacy, ref_legacy)

    # Input array must never be mutated in place
    np.testing.assert_array_equal(labels, orig)


@pytest.mark.parametrize("seed", [3, 11, 29, 77])
def test_tied_similarity_and_three_way_coalescing_parity(seed: int) -> None:
    """Quantized similarities force frequent exact ties (left neighbor must win) and 3-way merges."""
    rng = np.random.default_rng(seed)
    n = 120
    k = 4
    # Discrete similarity values {0.0, 0.25, 0.5, 0.75, 1.0} produce frequent exact ties
    sim = rng.integers(0, 5, size=(n, k)).astype(float) / 4.0
    # Construct alternating patterns to stress 3-way coalescing (A-B-A) and equal-length ties
    labels = rng.integers(0, k, size=n, dtype=int)
    labels[10:20] = [0, 1, 0, 2, 0, 1, 0, 1, 0, 0]

    for min_samples in (2, 4, 8, 15):
        got_elim, got_n = _eliminate_short_segments(labels, sim, min_samples)
        ref_elim, ref_n = _ref_eliminate_short_segments(labels, sim, min_samples)
        np.testing.assert_array_equal(got_elim, ref_elim)
        assert got_n == ref_n

        np.testing.assert_array_equal(merge_short(labels, sim, min_samples), ref_elim)
        np.testing.assert_array_equal(
            _merge_legacy(labels, sim, min_samples), _ref_merge_legacy(labels, sim, min_samples)
        )


def test_edge_cases_and_immutability() -> None:
    # Empty array
    empty_lab = np.array([], dtype=int)
    empty_sim = np.empty((0, 3), dtype=float)
    out, n_merged = _eliminate_short_segments(empty_lab, empty_sim, 5)
    assert out.shape == (0,) and n_merged == 0 and out is not empty_lab
    assert merge_short(empty_lab, empty_sim, 5).shape == (0,)
    assert _merge_legacy(empty_lab, empty_sim, 5).shape == (0,)
    assert runs(empty_lab) == []

    # Single sample
    one_lab = np.array([2], dtype=int)
    one_sim = np.array([[0.1, 0.2, 0.9]])
    out, n_merged = _eliminate_short_segments(one_lab, one_sim, 5)
    np.testing.assert_array_equal(out, [2])
    assert n_merged == 0 and out is not one_lab
    np.testing.assert_array_equal(merge_short(one_lab, one_sim, 5), [2])
    np.testing.assert_array_equal(_merge_legacy(one_lab, one_sim, 5), [2])

    # Single run shorter than min_samples
    single_run = np.array([1, 1, 1], dtype=int)
    sim3 = np.ones((3, 3), dtype=float)
    out, n_merged = _eliminate_short_segments(single_run, sim3, 10)
    np.testing.assert_array_equal(out, [1, 1, 1])
    assert n_merged == 0 and out is not single_run
    np.testing.assert_array_equal(merge_short(single_run, sim3, 10), [1, 1, 1])
    np.testing.assert_array_equal(_merge_legacy(single_run, sim3, 10), [1, 1, 1])

    # min_samples <= 1
    lab = np.array([0, 1, 0, 2, 1], dtype=int)
    sim5 = np.ones((5, 3), dtype=float)
    for ms in (-2, 0, 1):
        out, n_merged = _eliminate_short_segments(lab, sim5, ms)
        np.testing.assert_array_equal(out, lab)
        assert n_merged == 0 and out is not lab
        out_m = merge_short(lab, sim5, ms)
        np.testing.assert_array_equal(out_m, lab)
        assert out_m is not lab
        out_l = _merge_legacy(lab, sim5, ms)
        np.testing.assert_array_equal(out_l, lab)
        assert out_l is not lab

    # min_samples larger than entire array collapses to 1 run
    lab_all = np.array([0, 1, 2, 0, 1], dtype=int)
    sim_all = np.array(
        [
            [0.9, 0.2, 0.1],
            [0.3, 0.8, 0.7],
            [0.1, 0.4, 0.9],
            [0.8, 0.5, 0.2],
            [0.2, 0.9, 0.1],
        ]
    )
    got, n_m = _eliminate_short_segments(lab_all, sim_all, 100)
    ref, ref_m = _ref_eliminate_short_segments(lab_all, sim_all, 100)
    np.testing.assert_array_equal(got, ref)
    assert n_m == ref_m and len(runs(got)) == 1


def test_scaling_and_bounded_runtime_regression() -> None:
    """Guard against regressions back to O(N^2) full-array rescanning."""
    rng = np.random.default_rng(2026)
    n = 8000
    k = 4
    sim = rng.random((n, k))
    labels = sim.argmax(axis=1).astype(int)
    min_samples = 10  # 20 ms at 500 Hz

    t0 = time.perf_counter()
    out_elim, n_merged = _eliminate_short_segments(labels, sim, min_samples)
    dt_elim = time.perf_counter() - t0

    t0 = time.perf_counter()
    out_short = merge_short(labels, sim, min_samples)
    dt_short = time.perf_counter() - t0

    t0 = time.perf_counter()
    out_legacy = _merge_legacy(labels, sim, min_samples)
    dt_legacy = time.perf_counter() - t0

    np.testing.assert_array_equal(out_elim, out_short)
    assert n_merged > 0
    assert all((b - a) >= min_samples for a, b, _ in runs(out_elim))
    assert all((b - a) >= min_samples for a, b, _ in runs(out_legacy))

    # Previous quadratic implementation took >20 s at N=8000; O(N log N) runs in <0.1 s.
    # Use a generous 1.0 s CI ceiling to avoid flakiness while decisively catching O(N^2).
    assert dt_elim < 1.0, f"_eliminate_short_segments took {dt_elim:.3f}s at N={n}"
    assert dt_short < 1.0, f"merge_short took {dt_short:.3f}s at N={n}"
    assert dt_legacy < 1.0, f"_merge_legacy took {dt_legacy:.3f}s at N={n}"

    # Verify backfit_microstates also completes quickly on a 16,000-sample 500 Hz recording
    n_ch = 16
    eeg = rng.normal(size=(n_ch, 16000))
    templates = rng.normal(size=(k, n_ch))
    t0 = time.perf_counter()
    res = backfit_microstates(eeg, templates, sfreq=500.0, min_ms=20.0, smooth_window=3)
    dt_backfit = time.perf_counter() - t0
    assert dt_backfit < 2.0, f"backfit_microstates took {dt_backfit:.3f}s at N=16000"
    assert res["labels"].shape == (16000,)
    assert all((b - a) >= 10 for a, b, _ in runs(res["labels"]))
