"""Comprehensive tests for brainplot.compute and end-to-end compute-to-plot pipelines."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import brain_qa
import brainplot as bp
from brainplot import compute, plugins
from brainplot._render.microstate_comparison import (
    _compute_gev,
    build_demo_approach_data_from_eegbci,
)


def _load_eegbci():
    fixture = REPO_ROOT / "examples" / "data" / "eegbci_real_fixture.npz"
    assert fixture.is_file()
    with np.load(fixture, allow_pickle=False) as z:
        ch_names = [str(c) for c in z["ch_names"]]
        sfreq = float(z["sfreq"])
        ev_left = np.asarray(z["ev_left"], dtype=float)
        ev_right = np.asarray(z["ev_right"], dtype=float)
        erp_times = np.asarray(z["erp_times"], dtype=float)
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types="eeg")
    montage = mne.channels.make_standard_montage("colin27_1005")
    info.set_montage(montage, match_case=False, on_missing="ignore")
    return info, sfreq, erp_times, ev_left, ev_right


# ---------------------------------------------------------------------------
# 1. brainplot.compute unit tests
# ---------------------------------------------------------------------------


def test_preprocess_eeg_invariants_array_and_mne():
    rng = np.random.default_rng(7)
    sfreq = 100.0
    times = np.linspace(-0.2, 0.6, 81)
    raw_arr = rng.normal(loc=5.0, scale=2.0, size=(8, times.size))
    raw_copy = raw_arr.copy()

    proc = compute.preprocess_eeg(raw_arr, sfreq=sfreq, average_ref=True, baseline=(-0.2, 0.0), times=times)
    # Input not mutated
    assert np.array_equal(raw_arr, raw_copy)
    # Average ref zero-mean across channels at every time point
    assert np.allclose(proc.mean(axis=0), 0.0, atol=1e-12)
    # Baseline window zero-mean per channel
    bmask = (times >= -0.2) & (times <= 0.0)
    assert np.allclose(proc[:, bmask].mean(axis=1), 0.0, atol=1e-12)

    # MNE Evoked without mutating original
    info = mne.create_info([f"E{i}" for i in range(8)], sfreq=sfreq, ch_types="eeg")
    ev = mne.EvokedArray(raw_arr * 1e-6, info, tmin=float(times[0]))
    ev_orig = ev.data.copy()
    ev_proc = compute.preprocess_eeg(ev, average_ref=True, baseline=(-0.2, 0.0))
    assert np.array_equal(ev.data, ev_orig)
    assert np.allclose(ev_proc.data.mean(axis=0), 0.0, atol=1e-16)
    assert np.allclose(ev_proc.data[:, bmask].mean(axis=1), 0.0, atol=1e-16)


def test_microstate_gfp_peaks_clustering_alignment_and_backfitting():
    info, sfreq, erp_times, ev_left, ev_right = _load_eegbci()
    del info
    post = erp_times >= -1e-9
    subjects = np.concatenate([ev_left[:, :, post], ev_right[:, :, post]], axis=0) * 1e6  # (8, 64, n_t)
    ga = subjects.mean(axis=0)

    gfp = compute.compute_gfp(ga)
    assert gfp.shape == (ga.shape[1],)
    assert np.all(gfp >= 0.0)

    peaks = compute.extract_gfp_peaks(ga, sfreq, min_peak_distance_ms=10.0)
    assert peaks.ndim == 1
    assert peaks.size >= 4

    # Test all clustering variants
    t_km_peaks = compute.fit_microstate_templates(
        ga, 4, method="modified_kmeans", use_gfp_peaks=True, sfreq=sfreq, gfp_weighted=False, seed=0
    )
    t_km_gfp2 = compute.fit_microstate_templates(
        ga, 4, method="modified_kmeans", use_gfp_peaks=True, sfreq=sfreq, gfp_weighted=True, seed=0
    )
    t_km_all = compute.fit_microstate_templates(
        ga, 4, method="modified_kmeans", use_gfp_peaks=False, sfreq=sfreq, seed=0
    )
    t_km_pol = compute.fit_microstate_templates(
        ga, 4, method="modified_kmeans", use_gfp_peaks=True, sfreq=sfreq, polarity_sensitive=True, seed=0
    )
    t_aahc = compute.fit_microstate_templates(ga, 4, method="aahc", use_gfp_peaks=True, sfreq=sfreq)
    t_pca = compute.fit_microstate_templates(ga, 4, method="pca", use_gfp_peaks=False, sfreq=sfreq)
    t_2lvl = compute.fit_microstate_templates_2level(
        subjects, 4, subject_equal_weight=True, sfreq=sfreq, n_init=4, seed=1
    )

    for tpl in (t_km_peaks, t_km_gfp2, t_km_all, t_km_pol, t_aahc, t_pca, t_2lvl):
        assert tpl.shape == (4, 64)
        assert np.allclose(tpl.mean(axis=1), 0.0, atol=1e-10)
        assert np.allclose(np.linalg.norm(tpl, axis=1), 1.0, atol=1e-10)

    # Alignment: polarity-insensitive flips sign so all r >= 0; polarity-sensitive keeps signed r
    flipped = -t_km_peaks[::-1]
    aligned_inv, corrs_inv, perm_inv = compute.align_templates(flipped, t_km_peaks, polarity_sensitive=False)
    assert np.allclose(corrs_inv, 1.0, atol=1e-6)
    assert np.array_equal(perm_inv, np.array([3, 2, 1, 0]))
    assert np.allclose(aligned_inv, t_km_peaks, atol=1e-6)

    _, corrs_sens, _ = compute.align_templates(flipped, t_km_peaks, polarity_sensitive=True)
    # Without polarity flipping, negated templates cannot achieve r == 1.0
    assert np.all(corrs_sens < 0.99)
    # With a single negated template, polarity-sensitive alignment must yield r == -1.0
    _, corrs_single, _ = compute.align_templates(-t_km_peaks[:1], t_km_peaks[:1], polarity_sensitive=True)
    assert corrs_single[0] == pytest.approx(-1.0, abs=1e-6)

    # Backfitting without threshold
    bf = compute.backfit_microstates(ga, t_km_peaks, sfreq=sfreq, min_ms=20.0)
    assert bf["labels"].shape == (ga.shape[1],)
    assert np.all(bf["labels"] >= 0)
    assert 0.0 <= bf["gev"] <= 1.0
    assert bf["unassigned_fraction"] == 0.0
    assert bf["coverage"].sum() == pytest.approx(1.0, abs=1e-6)

    # Backfitting WITH threshold -> produces -1 unassigned segments, no crash, valid bounds
    bf_thr = compute.backfit_microstates(ga, t_km_peaks, sfreq=sfreq, min_ms=20.0, corr_threshold=0.75)
    assert np.any(bf_thr["labels"] == -1)
    assert 0.0 <= bf_thr["gev"] <= 1.0
    assert bf_thr["unassigned_fraction"] > 0.0
    assert bf_thr["coverage"].sum() + bf_thr["unassigned_fraction"] == pytest.approx(1.0, abs=1e-6)
    # _compute_gev must not crash or index templates[-1] when labels contain -1
    gev_safe = _compute_gev(ga, t_km_peaks, bf_thr["labels"])
    assert 0.0 <= gev_safe <= 1.0


# ---------------------------------------------------------------------------
# 2. Slides 14 & 15: real 0-800 ms axis, identical GFP, raw input, & thresholded -1
# ---------------------------------------------------------------------------


def _assert_all_topomaps_circular(fig, expected_min_count: int) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    topo_axes = [ax for ax in fig.axes if getattr(ax, "_brainplot_is_topomap", False)]
    assert len(topo_axes) >= expected_min_count
    for ax in topo_axes:
        bb = ax.get_window_extent(renderer=renderer)
        ratio = float(bb.width / bb.height)
        assert 0.99 <= ratio <= 1.01, f"Non-circular topomap: {ratio:.4f}"


def test_slides_14_and_15_real_times_same_gfp_and_thresholded_unassigned():
    # Slide 14 standard
    data14 = build_demo_approach_data_from_eegbci(kind="gfp", n_approaches=8)
    times_ms = np.asarray(data14["times_ms"], dtype=float)
    assert times_ms[0] == pytest.approx(0.0, abs=1e-6)
    # Must match REAL EEGBCI post-stimulus window (~800 ms), NOT fabricated 1000 ms!
    assert 750.0 <= times_ms[-1] <= 820.0, f"Expected real ~800 ms window, got {times_ms[-1]}"

    # All 8 approaches must be evaluated on the EXACT SAME grand-average GFP curve!
    ref_gfp = data14["approaches"][0]["gfp"]
    for idx, app in enumerate(data14["approaches"][1:], start=1):
        assert np.allclose(app["gfp"], ref_gfp), f"Approach {idx} used a different GFP signal!"

    # Slide 14 with corr_threshold=0.55 -> unassigned -1 segments + clean QA
    data14_thr = build_demo_approach_data_from_eegbci(kind="gfp", n_approaches=8, corr_threshold=0.55)
    assert any(np.any(np.asarray(a["segmentation"]) < 0) for a in data14_thr["approaches"])
    fig14 = plugins.render_plugin("microstate_approach_gfp", data14_thr, ppt={"size": "16:9", "transparent": True})
    try:
        _assert_all_topomaps_circular(fig14, expected_min_count=32)
        qa14 = brain_qa.evaluate_figure(fig14)
        by_id14 = {c["check_id"]: c for c in qa14["checks"]}
        assert by_id14["text_overlap"]["severity"] == "PASS", by_id14["text_overlap"]
        assert by_id14["canvas_clip"]["severity"] == "PASS", by_id14["canvas_clip"]
        assert by_id14["plugin_topomap_circularity"]["severity"] == "PASS"
        assert by_id14["plugin_gfp_bounds"]["severity"] == "PASS"
        assert qa14["fail_count"] == 0, qa14
        assert qa14["warn_count"] == 0, qa14
    finally:
        plt.close(fig14)

    # Slide 15 with corr_threshold=0.55 -> unassigned gray band + clean QA
    data15_thr = build_demo_approach_data_from_eegbci(kind="share", n_approaches=8, corr_threshold=0.55)
    assert any(np.any(np.asarray(a["subject_sequences"]) < 0) for a in data15_thr["approaches"])
    fig15 = plugins.render_plugin("microstate_approach_share", data15_thr, ppt={"size": "16:9", "transparent": True})
    try:
        _assert_all_topomaps_circular(fig15, expected_min_count=40)
        qa15 = brain_qa.evaluate_figure(fig15)
        by_id15 = {c["check_id"]: c for c in qa15["checks"]}
        assert by_id15["text_overlap"]["severity"] == "PASS", by_id15["text_overlap"]
        assert by_id15["canvas_clip"]["severity"] == "PASS", by_id15["canvas_clip"]
        assert by_id15["plugin_topomap_circularity"]["severity"] == "PASS"
        assert by_id15["plugin_share_bounds"]["severity"] == "PASS"
        assert qa15["fail_count"] == 0, qa15
        assert qa15["warn_count"] == 0, qa15
    finally:
        plt.close(fig15)


def test_slides_14_and_15_raw_subjects_data_auto_compute():
    info, sfreq, erp_times, ev_left, ev_right = _load_eegbci()
    post = erp_times >= -1e-9
    subjects = np.concatenate([ev_left[:, :, post], ev_right[:, :, post]], axis=0) * 1e6
    times_ms = erp_times[post] * 1000.0

    raw_payload = {
        "subjects_data": subjects,
        "times_ms": times_ms,
        "info": info,
        "sfreq": sfreq,
        "k_states": 4,
        "title": "Raw Subject-Level Auto-Computed Approaches",
    }
    matched = [p.name for p in plugins.match_plugins(raw_payload)]
    assert "microstate_approach_gfp" in matched
    assert "microstate_approach_share" in matched

    fig_gfp = plugins.render_plugin("microstate_approach_gfp", raw_payload, ppt={"size": "16:9"})
    try:
        _assert_all_topomaps_circular(fig_gfp, expected_min_count=32)
        qa = brain_qa.evaluate_figure(fig_gfp)
        assert qa["fail_count"] == 0, qa
    finally:
        plt.close(fig_gfp)

    fig_share = plugins.render_plugin("microstate_approach_share", raw_payload, ppt={"size": "16:9"})
    try:
        _assert_all_topomaps_circular(fig_share, expected_min_count=32)
        qa = brain_qa.evaluate_figure(fig_share)
        assert qa["fail_count"] == 0, qa
    finally:
        plt.close(fig_share)


# ---------------------------------------------------------------------------
# 3. Cross-module compute-to-plot integration tests
# ---------------------------------------------------------------------------


def test_cross_module_microstate_erp_tfr_topo_decoding_stats():
    info, sfreq, erp_times, ev_left, ev_right = _load_eegbci()
    ev_list_a = [mne.EvokedArray(ev_left[i], info, tmin=float(erp_times[0])) for i in range(ev_left.shape[0])]
    ev_list_b = [mne.EvokedArray(ev_right[i], info, tmin=float(erp_times[0])) for i in range(ev_right.shape[0])]

    # 1. bp.microstate.plot(evoked, kind="gfp", n_states=4, corr_threshold=0.4)
    disp_ms = bp.microstate.plot(ev_list_a[0], kind="gfp", n_states=4, corr_threshold=0.4, average_ref=True)
    assert hasattr(disp_ms.ax, "_brainplot_backfit")
    assert 0.0 <= disp_ms.ax._brainplot_backfit["gev"] <= 1.0
    disp_ms.close()

    # 2. bp.erp.plot({"A": ev_list_a, "B": ev_list_b}, baseline=(-0.2, 0.0), average_ref=True, stat_test="fdr")
    disp_erp = bp.erp.plot(
        {"Left": ev_list_a, "Right": ev_list_b},
        picks=["Cz", "Pz"],
        band="se",
        baseline=(-0.2, 0.0),
        average_ref=True,
        stat_test="fdr",
    )
    assert hasattr(disp_erp.ax, "_brainplot_stats")
    assert disp_erp.ax._brainplot_stats["sig_mask"].shape == erp_times.shape
    disp_erp.close()

    # 3. bp.tfr.plot(epochs, kind="power", freqs=..., baseline=(-0.2, 0.0)) and kind="psd" from array
    rng = np.random.default_rng(12)
    ep_data = np.concatenate([ev_left[:, :4, :], ev_right[:, :4, :]], axis=0) + rng.normal(
        0, 1e-6, (8, 4, erp_times.size)
    )
    small_info = mne.create_info(info.ch_names[:4], sfreq=sfreq, ch_types="eeg")
    small_info.set_montage(mne.channels.make_standard_montage("colin27_1005"), match_case=False, on_missing="ignore")
    epochs = mne.EpochsArray(ep_data, small_info, tmin=float(erp_times[0]), verbose=False)
    disp_tfr = bp.tfr.plot(epochs, kind="power", freqs=np.arange(6.0, 26.0, 4.0), baseline=(-0.2, 0.0))
    disp_tfr.close()

    ts_2d = rng.normal(0.0, 1.0, size=(4, 512))
    disp_psd = bp.tfr.plot(ts_2d, kind="psd", sfreq=sfreq, fmin=2.0, fmax=35.0)
    disp_psd.close()

    # 4. bp.topo.plot(ev_list, kind="uncertainty", time=0.25) and bp.topo.plot(spectrum, kind="psd", fmin=8, fmax=12)
    disp_unc = bp.topo.plot(ev_list_a, kind="uncertainty", time=0.25, error="se")
    assert len(disp_unc.axes) == 2
    disp_unc.close()

    raw_syn = mne.io.RawArray(rng.normal(0, 1e-5, size=(len(info.ch_names), 640)), info, verbose=False)
    spectrum = raw_syn.compute_psd(method="welch", fmin=1.0, fmax=30.0, n_fft=160, verbose=False)
    disp_psd_topo = bp.topo.plot(spectrum, kind="psd", fmin=8.0, fmax=12.0)
    disp_psd_topo.close()

    # 5. bp.decoding.plot 2-D timecourse & 3-D generalization with stat_test="fdr"
    dec_times = np.linspace(-0.1, 0.5, 25)
    subj_scores_2d = 0.5 + rng.normal(0.0, 0.03, size=(12, dec_times.size))
    subj_scores_2d[:, 10:18] += 0.18
    disp_dec_tc = bp.decoding.plot(subj_scores_2d, times=dec_times, kind="timecourse", stat_test="fdr", chance=0.5)
    assert hasattr(disp_dec_tc.ax, "_brainplot_stats")
    assert np.any(disp_dec_tc.ax._brainplot_stats["sig_mask"][10:18])
    disp_dec_tc.close()

    subj_gen_3d = 0.5 + rng.normal(0.0, 0.03, size=(10, dec_times.size, dec_times.size))
    subj_gen_3d[:, 8:15, 8:15] += 0.16
    disp_dec_gen = bp.decoding.plot(subj_gen_3d, times=dec_times, kind="generalization", stat_test="fdr", chance=0.5)
    assert hasattr(disp_dec_gen.ax, "_brainplot_stats")
    assert np.any(disp_dec_gen.ax._brainplot_stats["sig_mask"])
    disp_dec_gen.close()

    # 6. bp.stats.plot cluster (3D tuple), scatter (annotate_stats=True), conn (compute="corr")
    cl_times = np.linspace(-0.1, 0.4, 21)
    ch_names = ["Fz", "Cz", "Pz", "Oz"]
    cond_a_3d = rng.normal(0.0, 0.5, size=(12, len(ch_names), cl_times.size))
    cond_b_3d = rng.normal(0.0, 0.5, size=(12, len(ch_names), cl_times.size))
    cond_a_3d[:, 1:3, 8:14] += 2.5
    disp_cl = bp.stats.plot((cond_a_3d, cond_b_3d), times=cl_times, ch_names=ch_names, kind="cluster")
    assert hasattr(disp_cl.ax, "_brainplot_stats")
    assert np.any(disp_cl.ax._brainplot_stats["sig_mask"])
    disp_cl.close()

    df = pd.DataFrame({"x": np.arange(15, dtype=float), "y": np.arange(15, dtype=float) * 1.5 + rng.normal(0, 0.5, 15)})
    disp_sc = bp.stats.plot(df, kind="scatter", x="x", y="y", annotate_stats=True)
    assert hasattr(disp_sc.ax, "_brainplot_stats")
    assert disp_sc.ax._brainplot_stats["r"] > 0.9
    disp_sc.close()

    disp_conn = bp.stats.plot(ts_2d, kind="conn", compute="corr", labels=ch_names)
    disp_conn.close()
