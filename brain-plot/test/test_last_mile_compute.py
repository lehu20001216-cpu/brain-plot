"""Unit tests for last-mile ERP compute helpers in ``brainplot.compute``."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import mne
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brainplot import compute


def _make_evoked(
    data: np.ndarray,
    *,
    ch_names: list[str] | None = None,
    sfreq: float = 100.0,
    tmin: float = -0.2,
    comment: str = "cond",
    nave: int = 1,
) -> mne.EvokedArray:
    n_ch = data.shape[0]
    names = ch_names if ch_names is not None else [f"Ch{i}" for i in range(n_ch)]
    info = mne.create_info(names, sfreq=sfreq, ch_types="eeg")
    return mne.EvokedArray(data.copy(), info, tmin=tmin, comment=comment, nave=nave, verbose=False)


# ---------------------------------------------------------------------------
# 1. apply_erp_baseline
# ---------------------------------------------------------------------------


def test_apply_erp_baseline_exact_math_modes_and_axes():
    times = np.linspace(-0.2, 0.5, 71)  # 10 ms step; [-0.2, 0.0] has 21 samples
    bl_mask = (times >= -0.2 - 1e-12) & (times <= 0.0 + 1e-12)

    # 1-D synthetic wave: constant baseline + post-stimulus Gaussian peak
    signal_1d = 4.0 + 6.0 * np.exp(-0.5 * ((times - 0.3) / 0.05) ** 2)
    # Add zero-mean oscillation inside baseline so std > 0 while mean is exactly 4.0
    osc = np.zeros_like(times)
    osc[bl_mask] = np.linspace(-1.0, 1.0, int(np.sum(bl_mask)))
    wave = signal_1d + osc
    orig = wave.copy()

    expected_mean = float(np.mean(wave[bl_mask]))
    expected_std = float(np.std(wave[bl_mask]))

    # mode='mean'
    out_mean = compute.apply_erp_baseline(wave, times, baseline=(-0.2, 0.0), mode="mean")
    assert np.array_equal(wave, orig)  # no mutation
    assert np.allclose(out_mean, wave - expected_mean, atol=1e-12)
    assert np.mean(out_mean[bl_mask]) == pytest.approx(0.0, abs=1e-12)

    # mode='zscore'
    out_z = compute.apply_erp_baseline(wave, times, baseline=(-0.2, 0.0), mode="zscore")
    assert np.allclose(out_z, (wave - expected_mean) / expected_std, atol=1e-12)
    assert np.mean(out_z[bl_mask]) == pytest.approx(0.0, abs=1e-12)
    assert np.std(out_z[bl_mask]) == pytest.approx(1.0, abs=1e-12)

    # mode='percent': (x - mean) / mean * 100
    out_pct = compute.apply_erp_baseline(wave, times, baseline=(-0.2, 0.0), mode="percent")
    assert np.allclose(out_pct, (wave - expected_mean) / expected_mean * 100.0, atol=1e-12)
    assert np.mean(out_pct[bl_mask]) == pytest.approx(0.0, abs=1e-12)

    # Open bounds (None, 0.0) and (0.0, None)
    out_open_start = compute.apply_erp_baseline(wave, times, baseline=(None, 0.0), mode="mean")
    assert np.allclose(out_open_start, out_mean, atol=1e-12)

    post_mask = times >= 0.0 - 1e-12
    out_open_end = compute.apply_erp_baseline(wave, times, baseline=(0.0, None), mode="mean")
    assert np.allclose(out_open_end, wave - np.mean(wave[post_mask]), atol=1e-12)

    # 3-D array with non-last time axis (axis=1)
    arr_3d = np.stack([wave + 1.0, wave + 5.0], axis=0)[:, :, None] * np.array([1.0, 2.0, 3.0])[None, None, :]
    # shape (2, 71, 3), time along axis=1
    arr_3d_copy = arr_3d.copy()
    out_3d = compute.apply_erp_baseline(arr_3d, times, baseline=(-0.2, 0.0), mode="mean", axis=1)
    assert np.array_equal(arr_3d, arr_3d_copy)
    assert out_3d.shape == arr_3d.shape
    assert np.allclose(out_3d[:, bl_mask, :].mean(axis=1), 0.0, atol=1e-12)


def test_apply_erp_baseline_mne_evoked_and_epochs_non_mutation_and_units():
    sfreq = 100.0
    times = np.arange(-20, 51) / sfreq  # [-0.2, 0.5]
    # Data in Volts (~1e-6 V) with DC offset 3e-6 V in channel 0 and -2e-6 V in channel 1
    ev_data = np.vstack(
        [
            3e-6 + 5e-6 * (times > 0.2),
            -2e-6 + 4e-6 * (times > 0.2),
        ]
    )
    ev = _make_evoked(ev_data, ch_names=["Fz", "Pz"], sfreq=sfreq, tmin=-0.2)
    ev_orig = ev.data.copy()

    # Default times=None uses ev.times; preserves Volt scale and updates .baseline metadata
    ev_bl = compute.apply_erp_baseline(ev, baseline=(-0.2, 0.0), mode="mean")
    assert isinstance(ev_bl, mne.Evoked)
    assert np.array_equal(ev.data, ev_orig)  # caller Evoked untouched
    assert ev.baseline is None
    assert ev_bl.baseline == pytest.approx((-0.2, 0.0))
    assert ev_bl.ch_names == ["Fz", "Pz"]
    assert np.allclose(ev_bl.data[:, times <= 0.0 + 1e-12], 0.0, atol=1e-18)
    assert np.allclose(ev_bl.data[0, times > 0.2], 5e-6, atol=1e-18)
    assert np.allclose(ev_bl.data[1, times > 0.2], 4e-6, atol=1e-18)

    # Open baseline bound resolves to (tmin, tmax) on .baseline metadata
    ev_bl_open = compute.apply_erp_baseline(ev, baseline=(None, 0.0), mode="mean")
    assert ev_bl_open.baseline == pytest.approx((-0.2, 0.0))

    # Epochs support + non-mutation + .baseline metadata
    ep_data = np.stack([ev_data, ev_data * 2.0, ev_data * 3.0], axis=0)  # (3, 2, 71)
    info = mne.create_info(["Fz", "Pz"], sfreq=sfreq, ch_types="eeg")
    ep = mne.EpochsArray(ep_data.copy(), info, tmin=-0.2, verbose=False)
    ep_orig = ep.get_data().copy()

    ep_bl = compute.apply_erp_baseline(ep, ep.times, baseline=(-0.2, 0.0), mode="mean")
    assert isinstance(ep_bl, mne.BaseEpochs)
    assert np.array_equal(ep.get_data(), ep_orig)  # caller Epochs untouched
    assert ep.baseline is None
    assert ep_bl.baseline == pytest.approx((-0.2, 0.0))
    assert np.allclose(ep_bl.get_data()[:, :, times <= 0.0 + 1e-12], 0.0, atol=1e-18)
    assert np.allclose(ep_bl.get_data()[2, 0, times > 0.2], 15e-6, atol=1e-18)


def test_apply_erp_baseline_nan_handling_and_errors():
    times = np.linspace(-0.2, 0.4, 61)
    wave = np.full_like(times, 10.0)
    wave[times > 0.1] = 15.0
    wave[2] = np.nan  # isolated NaN inside baseline
    wave[-1] = np.nan  # isolated NaN outside baseline

    out = compute.apply_erp_baseline(wave, times, baseline=(-0.2, 0.0), mode="mean")
    assert np.isnan(out[2]) and np.isnan(out[-1])
    finite_post = (times > 0.1) & np.isfinite(wave)
    assert np.allclose(out[finite_post], 5.0, atol=1e-12)

    # All-NaN baseline window must raise ValueError
    bad_nan = wave.copy()
    bad_nan[times <= 0.0 + 1e-12] = np.nan
    with pytest.raises(ValueError, match="only NaN"):
        compute.apply_erp_baseline(bad_nan, times, baseline=(-0.2, 0.0))

    # Inf in baseline window must raise ValueError
    bad_inf = np.ones_like(times)
    bad_inf[0] = np.inf
    with pytest.raises(ValueError, match="Inf"):
        compute.apply_erp_baseline(bad_inf, times, baseline=(-0.2, 0.0))

    # Zero baseline std for zscore must raise ValueError
    flat = np.full_like(times, 3.0)
    with pytest.raises(ValueError, match="standard deviation is zero"):
        compute.apply_erp_baseline(flat, times, baseline=(-0.2, 0.0), mode="zscore")

    # Zero baseline mean for percent must raise ValueError
    zero_bl = np.zeros_like(times)
    zero_bl[times > 0.1] = 2.0
    with pytest.raises(ValueError, match="mean is zero"):
        compute.apply_erp_baseline(zero_bl, times, baseline=(-0.2, 0.0), mode="percent")

    # Empty baseline window, inverted bounds, non-finite times, length mismatch, invalid mode/axis
    with pytest.raises(ValueError, match="no samples"):
        compute.apply_erp_baseline(flat, times, baseline=(-0.5, -0.3))
    with pytest.raises(ValueError, match="tmin <= tmax"):
        compute.apply_erp_baseline(flat, times, baseline=(0.1, -0.1))
    with pytest.raises(ValueError, match="finite"):
        bad_t = times.copy()
        bad_t[5] = np.nan
        compute.apply_erp_baseline(flat, bad_t, baseline=(-0.2, 0.0))
    with pytest.raises(ValueError, match="length"):
        compute.apply_erp_baseline(flat, times[:-1], baseline=(-0.2, 0.0))
    with pytest.raises(ValueError, match="Unsupported baseline mode"):
        compute.apply_erp_baseline(flat, times, baseline=(-0.2, 0.0), mode="logratio")
    with pytest.raises(ValueError, match="out of bounds"):
        compute.apply_erp_baseline(flat, times, baseline=(-0.2, 0.0), axis=2)

    # MNE Evoked with misaligned times or non-last axis
    ev = _make_evoked(np.ones((2, times.size)), sfreq=100.0, tmin=-0.2)
    with pytest.raises(ValueError, match="time grid"):
        compute.apply_erp_baseline(ev, times + 0.05, baseline=(-0.2, 0.0))
    with pytest.raises(ValueError, match="time axis"):
        compute.apply_erp_baseline(ev, ev.times, baseline=(-0.2, 0.0), axis=0)


# ---------------------------------------------------------------------------
# 2. compute_difference_wave
# ---------------------------------------------------------------------------


def test_compute_difference_wave_arrays_and_mne_evoked():
    times = np.linspace(-0.2, 0.6, 81)

    # 2-D paired subject-level arrays (n_subjects, n_times)
    rng = np.random.default_rng(42)
    cond_a = rng.normal(2.0, 0.5, size=(12, times.size))
    cond_b = rng.normal(0.5, 0.5, size=(12, times.size))
    a_copy, b_copy = cond_a.copy(), cond_b.copy()

    diff = compute.compute_difference_wave(cond_a, cond_b, times=times, times_b=times + 1e-10)
    assert np.array_equal(cond_a, a_copy)
    assert np.array_equal(cond_b, b_copy)
    assert diff.shape == cond_a.shape
    assert np.allclose(diff, cond_a - cond_b, atol=1e-15)

    # MNE Evoked difference wave (including combined nave and operand-swap symmetry)
    ev_a = _make_evoked(
        np.array([[1e-6, 4e-6, 2e-6], [3e-6, 1e-6, -1e-6]]),
        ch_names=["Fz", "Pz"],
        comment="target",
        nave=20,
    )
    ev_b = _make_evoked(
        np.array([[0.5e-6, 1e-6, 2e-6], [1e-6, 2e-6, -2e-6]]),
        ch_names=["Fz", "Pz"],
        comment="std",
        nave=30,
    )
    a_data_orig, b_data_orig = ev_a.data.copy(), ev_b.data.copy()

    diff_ev = compute.compute_difference_wave(ev_a, ev_b)
    diff_ev_swapped = compute.compute_difference_wave(ev_b, ev_a)
    expected_nave = 1.0 / (1.0 / 20.0 + 1.0 / 30.0)
    assert isinstance(diff_ev, mne.Evoked)
    assert np.array_equal(ev_a.data, a_data_orig)
    assert np.array_equal(ev_b.data, b_data_orig)
    assert ev_a.nave == 20
    assert ev_b.nave == 30
    assert diff_ev.ch_names == ["Fz", "Pz"]
    assert np.allclose(diff_ev.data, a_data_orig - b_data_orig, atol=1e-18)
    assert diff_ev.comment == "target - std"
    assert diff_ev.nave == pytest.approx(expected_nave, rel=1e-12)
    assert diff_ev_swapped.nave == pytest.approx(diff_ev.nave, rel=1e-12)


def test_compute_difference_wave_error_paths():
    times = np.linspace(-0.2, 0.6, 81)
    a = np.ones((4, times.size))
    b_broadcastable = np.ones((1, times.size))
    b_1d = np.ones((times.size,))

    # Must NEVER silently broadcast incompatible shapes
    with pytest.raises(ValueError, match="match exactly"):
        compute.compute_difference_wave(a, b_broadcastable)
    with pytest.raises(ValueError, match="match exactly"):
        compute.compute_difference_wave(a, b_1d)

    # Misaligned time grids on arrays
    with pytest.raises(ValueError, match="do not match"):
        compute.compute_difference_wave(a, a, times=times, times_b=times + 0.01)

    # times_b without times
    with pytest.raises(ValueError, match="times must be provided"):
        compute.compute_difference_wave(a, a, times_b=times)

    # MNE Evoked channel name/order mismatch
    ev_a = _make_evoked(np.ones((2, 10)), ch_names=["Fz", "Pz"], tmin=-0.1)
    ev_reordered = _make_evoked(np.ones((2, 10)), ch_names=["Pz", "Fz"], tmin=-0.1)
    ev_diff_ch = _make_evoked(np.ones((2, 10)), ch_names=["Fz", "Cz"], tmin=-0.1)
    with pytest.raises(ValueError, match="Channel names/order mismatch"):
        compute.compute_difference_wave(ev_a, ev_reordered)
    with pytest.raises(ValueError, match="Channel names/order mismatch"):
        compute.compute_difference_wave(ev_a, ev_diff_ch)

    # MNE Evoked misaligned time grids
    ev_shifted = _make_evoked(np.ones((2, 10)), ch_names=["Fz", "Pz"], tmin=0.0)
    with pytest.raises(ValueError, match="Time grids"):
        compute.compute_difference_wave(ev_a, ev_shifted)

    # Mixing MNE Evoked and ndarray
    with pytest.raises(ValueError, match="both be MNE Evoked"):
        compute.compute_difference_wave(ev_a, np.ones((2, 10)))


# ---------------------------------------------------------------------------
# 3. extract_window_amplitude
# ---------------------------------------------------------------------------


def test_extract_window_amplitude_exact_methods():
    times = np.linspace(0.0, 0.5, 51)  # 10 ms step

    # Linear ramp f(t) = 2 + 10*t -> on [0.1, 0.3], mean = 4.0, integral = 4.0 * 0.2 = 0.8
    ramp = 2.0 + 10.0 * times
    assert compute.extract_window_amplitude(ramp, times, (0.1, 0.3), method="mean") == pytest.approx(4.0, abs=1e-12)
    assert compute.extract_window_amplitude(ramp, times, (0.1, 0.3), method="auc") == pytest.approx(0.8, abs=1e-12)
    assert compute.extract_window_amplitude(ramp, times, (0.1, 0.3), method="peak_pos") == pytest.approx(5.0, abs=1e-12)
    assert compute.extract_window_amplitude(ramp, times, (0.1, 0.3), method="peak_neg") == pytest.approx(3.0, abs=1e-12)

    # peak_abs returns SIGNED value at argmax(|x|)
    biphasic_neg = np.zeros_like(times)
    biphasic_neg[15] = 4.0  # t = 0.15
    biphasic_neg[22] = -8.5  # t = 0.22 (dominant negative peak)
    assert compute.extract_window_amplitude(biphasic_neg, times, (0.1, 0.3), method="peak_pos") == pytest.approx(4.0)
    assert compute.extract_window_amplitude(biphasic_neg, times, (0.1, 0.3), method="peak_neg") == pytest.approx(-8.5)
    assert compute.extract_window_amplitude(biphasic_neg, times, (0.1, 0.3), method="peak_abs") == pytest.approx(-8.5)

    biphasic_pos = np.zeros_like(times)
    biphasic_pos[15] = -3.0
    biphasic_pos[22] = 9.25
    assert compute.extract_window_amplitude(biphasic_pos, times, (0.1, 0.3), method="peak_abs") == pytest.approx(9.25)

    # 2-D array with non-last axis=0 and labels/ch_names
    mat = np.stack([ramp, biphasic_neg], axis=1)  # (51, 2), time on axis=0
    res_axis0 = compute.extract_window_amplitude(mat, times, (0.1, 0.3), method="peak_abs", axis=0)
    assert np.allclose(res_axis0, [5.0, -8.5], atol=1e-12)

    labeled = compute.extract_window_amplitude(
        np.vstack([ramp, biphasic_neg]),
        times,
        (0.1, 0.3),
        method="peak_abs",
        labels=["ramp", "neg_peak"],
    )
    assert labeled == {"ramp": pytest.approx(5.0), "neg_peak": pytest.approx(-8.5)}


def test_extract_window_amplitude_evoked_and_dict_inputs():
    sfreq = 100.0
    times = np.arange(0, 51) / sfreq
    data_a = np.vstack([np.full_like(times, 2e-6), np.full_like(times, 6e-6), np.full_like(times, -4e-6)])
    data_b = np.vstack([np.full_like(times, 1e-6), np.full_like(times, 3e-6), np.full_like(times, -1e-6)])
    ev_a = _make_evoked(data_a, ch_names=["Fz", "Cz", "Pz"], sfreq=sfreq, tmin=0.0)
    ev_b = _make_evoked(data_b, ch_names=["Fz", "Cz", "Pz"], sfreq=sfreq, tmin=0.0)
    orig_a = ev_a.data.copy()

    # Evoked with channel selection & reordering (times=None uses ev.times)
    picked = compute.extract_window_amplitude(ev_a, None, (0.1, 0.3), method="mean", ch_names=["Pz", "Fz"])
    assert np.array_equal(ev_a.data, orig_a)  # no mutation
    assert np.allclose(picked, [-4e-6, 2e-6], atol=1e-18)

    # Dict of {condition: Evoked}
    cond_dict = compute.extract_window_amplitude(
        {"cond_a": ev_a, "cond_b": ev_b},
        None,
        (0.1, 0.3),
        method="mean",
        ch_names=["Cz"],
        labels=["Cz"],
    )
    assert cond_dict["cond_a"]["Cz"] == pytest.approx(6e-6, abs=1e-18)
    assert cond_dict["cond_b"]["Cz"] == pytest.approx(3e-6, abs=1e-18)

    # Dict of {condition: 2-D array} (e.g. subjects x times)
    arr_dict = compute.extract_window_amplitude(
        {"hit": np.ones((5, times.size)) * 3.0, "miss": np.ones((5, times.size)) * 1.5},
        times,
        (0.1, 0.3),
        method="mean",
    )
    assert set(arr_dict.keys()) == {"hit", "miss"}
    assert np.allclose(arr_dict["hit"], 3.0)
    assert np.allclose(arr_dict["miss"], 1.5)


def test_extract_window_amplitude_nan_and_error_paths():
    times = np.linspace(0.0, 0.5, 51)
    wave = np.full_like(times, 4.0)
    wave[20] = np.nan  # t = 0.2 inside [0.1, 0.3]

    # Isolated NaN handled cleanly across all 5 methods
    assert compute.extract_window_amplitude(wave, times, (0.1, 0.3), method="mean") == pytest.approx(4.0)
    assert compute.extract_window_amplitude(wave, times, (0.1, 0.3), method="peak_pos") == pytest.approx(4.0)
    assert compute.extract_window_amplitude(wave, times, (0.1, 0.3), method="peak_neg") == pytest.approx(4.0)
    assert compute.extract_window_amplitude(wave, times, (0.1, 0.3), method="peak_abs") == pytest.approx(4.0)
    assert compute.extract_window_amplitude(wave, times, (0.1, 0.3), method="auc") == pytest.approx(0.8)

    # All-NaN window raises ValueError
    all_nan = wave.copy()
    all_nan[(times >= 0.1) & (times <= 0.3)] = np.nan
    with pytest.raises(ValueError, match="only NaN"):
        compute.extract_window_amplitude(all_nan, times, (0.1, 0.3), method="mean")

    # Invalid window & method errors
    with pytest.raises(ValueError, match="tmin <= tmax"):
        compute.extract_window_amplitude(wave, times, (0.3, 0.1))
    with pytest.raises(ValueError, match="no samples"):
        compute.extract_window_amplitude(wave, times, (0.6, 0.8))
    with pytest.raises(ValueError, match="finite numbers"):
        compute.extract_window_amplitude(wave, times, (None, 0.3))
    with pytest.raises(ValueError, match="Unsupported extraction method"):
        compute.extract_window_amplitude(wave, times, (0.1, 0.3), method="median")

    # Missing ch_names on Evoked, string labels/ch_names, empty dict
    ev = _make_evoked(np.ones((2, times.size)), ch_names=["Fz", "Pz"], tmin=0.0)
    with pytest.raises(ValueError, match="not found in Evoked"):
        compute.extract_window_amplitude(ev, None, (0.1, 0.3), ch_names=["Oz"])
    with pytest.raises(ValueError, match="sequence of strings"):
        compute.extract_window_amplitude(ev, None, (0.1, 0.3), ch_names="Fz")
    with pytest.raises(ValueError, match="must not be empty"):
        compute.extract_window_amplitude({}, times, (0.1, 0.3))


def test_round1_review_edge_cases():
    times = np.linspace(-0.2, 0.5, 71)

    # 1. Unsorted and descending times rejected upfront by all three helpers
    desc_times = times[::-1].copy()
    unsorted_times = times.copy()
    unsorted_times[10], unsorted_times[11] = unsorted_times[11], unsorted_times[10]
    wave = np.ones_like(times)

    for bad_t in (desc_times, unsorted_times):
        with pytest.raises(ValueError, match="monotonically non-decreasing"):
            compute.apply_erp_baseline(wave, bad_t, baseline=(-0.2, 0.0))
        with pytest.raises(ValueError, match="monotonically non-decreasing"):
            compute.compute_difference_wave(wave, wave, times=bad_t)
        with pytest.raises(ValueError, match="monotonically non-decreasing"):
            compute.extract_window_amplitude(wave, bad_t, (0.1, 0.3), method="auc")

    # 2. Inf and mixed Inf+NaN raise ValueError in extract_window_amplitude (including auc)
    inf_wave = np.full_like(times, 2.0)
    inf_wave[35] = np.inf  # t = 0.15 inside [0.1, 0.3]
    for method in ("mean", "peak_pos", "peak_neg", "peak_abs", "auc"):
        with pytest.raises(ValueError, match="Inf"):
            compute.extract_window_amplitude(inf_wave, times, (0.1, 0.3), method=method)

    # Mixed Inf in row 0 + NaN in row 1 must raise ValueError rather than silently dropping Inf
    mixed_2d = np.full((2, times.size), 2.0)
    mixed_2d[0, 35] = -np.inf
    mixed_2d[1, 36] = np.nan
    for method in ("mean", "peak_pos", "peak_neg", "peak_abs", "auc"):
        with pytest.raises(ValueError, match="Inf"):
            compute.extract_window_amplitude(mixed_2d, times, (0.1, 0.3), method=method)

    # 3. 1-sample window in extract_window_amplitude(..., method='auc') returns 0.0
    ramp = 2.0 + 10.0 * times
    auc_single = compute.extract_window_amplitude(ramp, times, (0.2, 0.2), method="auc")
    assert auc_single == pytest.approx(0.0, abs=1e-15)
    assert isinstance(auc_single, np.float64)

    # 4. Integer (int32/int64) array inputs promoted cleanly to float without truncation or mutation
    for dtype in (np.int32, np.int64):
        int_wave = np.zeros(times.size, dtype=dtype)
        int_wave[times <= 0.0 + 1e-12] = np.arange(int(np.sum(times <= 0.0 + 1e-12)), dtype=dtype)
        int_wave[times > 0.0 + 1e-12] = 5
        int_orig = int_wave.copy()

        bl_out = compute.apply_erp_baseline(int_wave, times, baseline=(-0.2, 0.0), mode="mean")
        assert np.array_equal(int_wave, int_orig)
        assert int_wave.dtype == dtype
        assert np.issubdtype(bl_out.dtype, np.floating)
        expected_bl_mean = float(np.mean(int_orig[times <= 0.0 + 1e-12]))
        assert np.allclose(bl_out, int_orig.astype(float) - expected_bl_mean, atol=1e-12)

        int_b = np.full(times.size, 2, dtype=dtype)
        int_b_orig = int_b.copy()
        diff_out = compute.compute_difference_wave(int_wave, int_b, times=times)
        assert np.array_equal(int_wave, int_orig)
        assert np.array_equal(int_b, int_b_orig)
        assert np.issubdtype(diff_out.dtype, np.floating)
        assert np.allclose(diff_out, int_orig.astype(float) - 2.0, atol=1e-12)

        # Non-integer mean from integer samples must not truncate
        int_win = np.array([1, 2, 1, 2], dtype=dtype)
        t_small = np.array([0.0, 0.1, 0.2, 0.3])
        int_win_orig = int_win.copy()
        win_mean = compute.extract_window_amplitude(int_win, t_small, (0.0, 0.3), method="mean")
        assert np.array_equal(int_win, int_win_orig)
        assert win_mean == pytest.approx(1.5, abs=1e-12)

    # 5. 2-element 1-D np.ndarray intervals accepted in _resolve_time_mask; non-1D/wrong-size rejected
    out_np_bl = compute.apply_erp_baseline(ramp, times, baseline=np.array([-0.2, 0.0]), mode="mean")
    out_tup_bl = compute.apply_erp_baseline(ramp, times, baseline=(-0.2, 0.0), mode="mean")
    assert np.allclose(out_np_bl, out_tup_bl, atol=1e-12)

    out_np_win = compute.extract_window_amplitude(ramp, times, np.array([0.1, 0.3]), method="mean")
    out_tup_win = compute.extract_window_amplitude(ramp, times, (0.1, 0.3), method="mean")
    assert out_np_win == pytest.approx(out_tup_win, abs=1e-12)

    with pytest.raises(ValueError, match="2-tuple"):
        compute.extract_window_amplitude(ramp, times, np.array([[0.1, 0.3]]), method="mean")
    with pytest.raises(ValueError, match="2-tuple"):
        compute.extract_window_amplitude(ramp, times, np.array([0.1, 0.2, 0.3]), method="mean")

    # 6. Duplicate strings in labels or ch_names raise ValueError
    mat_2ch = np.vstack([ramp, ramp * 2.0])
    with pytest.raises(ValueError, match="duplicate"):
        compute.extract_window_amplitude(mat_2ch, times, (0.1, 0.3), labels=["Fz", "Fz"])
    with pytest.raises(ValueError, match="duplicate"):
        compute.extract_window_amplitude(mat_2ch, times, (0.1, 0.3), ch_names=["Pz", "Pz"])

    ev = _make_evoked(mat_2ch, ch_names=["Fz", "Pz"], sfreq=100.0, tmin=-0.2)
    with pytest.raises(ValueError, match="duplicate"):
        compute.extract_window_amplitude(ev, None, (0.1, 0.3), ch_names=["Fz", "Fz"])
    with pytest.raises(ValueError, match="duplicate"):
        compute.extract_window_amplitude(ev, None, (0.1, 0.3), labels=["A", "A"])


# ---------------------------------------------------------------------------
# 4. Pure Headless Check (no matplotlib / pyplot imported)
# ---------------------------------------------------------------------------


def test_last_mile_compute_helpers_do_not_import_matplotlib():
    script = (
        "import sys\n"
        "import numpy as np\n"
        "from brainplot.compute import (\n"
        "    apply_erp_baseline,\n"
        "    compute_difference_wave,\n"
        "    extract_window_amplitude,\n"
        ")\n"
        "t = np.linspace(-0.2, 0.5, 71)\n"
        "a = 2.0 + np.sin(2.0 * np.pi * 5.0 * t)\n"
        "b = 1.0 + 0.5 * np.sin(2.0 * np.pi * 5.0 * t)\n"
        "a_bl = apply_erp_baseline(a, t, (-0.2, 0.0), mode='mean')\n"
        "b_bl = apply_erp_baseline(b, t, (-0.2, 0.0), mode='mean')\n"
        "diff = compute_difference_wave(a_bl, b_bl, times=t, times_b=t)\n"
        "val = extract_window_amplitude(diff, t, (0.1, 0.3), method='auc')\n"
        "assert np.isfinite(val)\n"
        "assert 'matplotlib' not in sys.modules, 'matplotlib must not be imported'\n"
        "assert 'matplotlib.pyplot' not in sys.modules, 'matplotlib.pyplot must not be imported'\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Headless check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
