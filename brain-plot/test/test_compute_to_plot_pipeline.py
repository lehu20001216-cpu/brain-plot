"""Comprehensive tests for brainplot.compute, Cartool backfitting, provenance guards, and compute-to-plot pipelines."""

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
from scipy import stats as sp_stats

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import brain_qa
import brainplot as bp
from brainplot import compute, plugins
from brainplot._render.microstate_comparison import build_demo_approach_data_from_eegbci
from brainplot._slide_helpers import runs as label_runs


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
# 1. Anti-double-preprocessing guards & provenance tracking
# ---------------------------------------------------------------------------


def test_preprocess_eeg_anti_double_processing_and_provenance():
    rng = np.random.default_rng(7)
    sfreq = 100.0
    times = np.linspace(-0.2, 0.6, 81)
    raw_arr = rng.normal(loc=5.0, scale=2.0, size=(8, times.size))
    raw_copy = raw_arr.copy()

    # Pass 1 on array: both average_ref and baseline applied
    proc1, prov1 = compute.preprocess_eeg(
        raw_arr,
        sfreq=sfreq,
        average_ref=True,
        baseline=(-0.2, 0.0),
        times=times,
        return_provenance=True,
    )
    assert np.array_equal(raw_arr, raw_copy)  # input not mutated
    assert np.allclose(proc1.mean(axis=0), 0.0, atol=1e-12)
    bmask = (times >= -0.2) & (times <= 0.0)
    assert np.allclose(proc1[:, bmask].mean(axis=1), 0.0, atol=1e-12)
    by_step1 = {s["step"]: s["status"] for s in prov1["steps"]}
    assert by_step1 == {"average_ref": "applied", "baseline": "applied"}

    # Pass 2 on already-processed array: BOTH skipped with exact numerical identity
    proc2, prov2 = compute.preprocess_eeg(
        proc1,
        sfreq=sfreq,
        average_ref=True,
        baseline=(-0.2, 0.0),
        times=times,
        return_provenance=True,
    )
    assert np.array_equal(proc2, proc1)
    by_step2 = {s["step"]: s["status"] for s in prov2["steps"]}
    assert by_step2 == {"average_ref": "skipped_already_applied", "baseline": "skipped_already_applied"}

    # Pass 3 with force=True: re-applied explicitly
    _, prov_force = compute.preprocess_eeg(
        proc1,
        sfreq=sfreq,
        average_ref=True,
        baseline=(-0.2, 0.0),
        times=times,
        force=True,
        return_provenance=True,
    )
    assert {s["step"]: s["status"] for s in prov_force["steps"]} == {
        "average_ref": "applied",
        "baseline": "applied",
    }

    # MNE Evoked double-processing guard
    info = mne.create_info([f"E{i}" for i in range(8)], sfreq=sfreq, ch_types="eeg")
    ev = mne.EvokedArray(raw_arr * 1e-6, info, tmin=float(times[0]))
    ev_orig = ev.data.copy()
    ev1, ev_prov1 = compute.preprocess_eeg(ev, average_ref=True, baseline=(-0.2, 0.0), return_provenance=True)
    assert np.array_equal(ev.data, ev_orig)
    assert np.allclose(ev1.data.mean(axis=0), 0.0, atol=1e-16)
    assert np.allclose(ev1.data[:, bmask].mean(axis=1), 0.0, atol=1e-16)
    assert {s["step"]: s["status"] for s in ev_prov1["steps"]} == {
        "average_ref": "applied",
        "baseline": "applied",
    }

    ev2, ev_prov2 = compute.preprocess_eeg(ev1, average_ref=True, baseline=(-0.2, 0.0), return_provenance=True)
    assert np.array_equal(ev2.data, ev1.data)
    assert {s["step"]: s["status"] for s in ev_prov2["steps"]} == {
        "average_ref": "skipped_already_applied",
        "baseline": "skipped_already_applied",
    }

    # MNE Epochs double-processing guard
    ep = mne.EpochsArray(
        rng.normal(loc=4.0, scale=1.5, size=(5, 8, times.size)) * 1e-6,
        info,
        tmin=float(times[0]),
        verbose=False,
    )
    ep1, ep_prov1 = compute.preprocess_eeg(ep, average_ref=True, baseline=(-0.2, 0.0), return_provenance=True)
    assert {s["step"]: s["status"] for s in ep_prov1["steps"]} == {
        "average_ref": "applied",
        "baseline": "applied",
    }
    ep2, ep_prov2 = compute.preprocess_eeg(ep1, average_ref=True, baseline=(-0.2, 0.0), return_provenance=True)
    assert np.array_equal(ep2.get_data(), ep1.get_data())
    assert {s["step"]: s["status"] for s in ep_prov2["steps"]} == {
        "average_ref": "skipped_already_applied",
        "baseline": "skipped_already_applied",
    }


def test_apply_tfr_baseline_double_processing_guard_and_provenance():
    rng = np.random.default_rng(19)
    sfreq = 160.0
    times = np.linspace(-0.2, 0.6, 129)
    info = mne.create_info(["Fz", "Cz", "Pz", "Oz"], sfreq=sfreq, ch_types="eeg")
    ep_data = rng.normal(0.0, 1e-5, size=(6, 4, times.size))
    epochs = mne.EpochsArray(ep_data, info, tmin=float(times[0]), verbose=False)
    power = compute.compute_tfr_from_epochs(epochs, freqs=np.arange(6.0, 22.0, 4.0), baseline=None)
    assert getattr(power, "baseline", None) is None

    # Pass 1: applied
    p1, prov1 = compute.apply_tfr_baseline(power, baseline=(-0.2, 0.0), mode="logratio", return_provenance=True)
    assert p1.baseline is not None
    assert prov1["steps"][0]["status"] == "applied"

    # Pass 2: skipped_already_applied + exact numerical identity
    p2, prov2 = compute.apply_tfr_baseline(p1, baseline=(-0.2, 0.0), mode="logratio", return_provenance=True)
    assert np.array_equal(p2.data, p1.data)
    assert prov2["steps"][0]["status"] == "skipped_already_applied"

    # Pass 3 with force=True: applied
    _, prov_force = compute.apply_tfr_baseline(
        p1, baseline=(-0.2, 0.0), mode="mean", force=True, return_provenance=True
    )
    assert prov_force["steps"][0]["status"] == "applied"

    # Array double-baseline guard (mean mode)
    arr_pow = np.abs(rng.normal(2.0, 0.3, size=(5, times.size))) + 1.0
    a1, aprov1 = compute.apply_tfr_baseline(
        arr_pow, times=times, baseline=(-0.2, 0.0), mode="mean", return_provenance=True
    )
    assert aprov1["steps"][0]["status"] == "applied"
    a2, aprov2 = compute.apply_tfr_baseline(a1, times=times, baseline=(-0.2, 0.0), mode="mean", return_provenance=True)
    assert np.array_equal(a2, a1)
    assert aprov2["steps"][0]["status"] == "skipped_already_applied"


# ---------------------------------------------------------------------------
# 2. Independent Numerical Reconciliation & Cartool Backfitting Tests
# ---------------------------------------------------------------------------


def test_independent_numerical_reconciliation_gfp_corr_gev_and_cartool_smoothing():
    rng = np.random.default_rng(123)
    n_ch = 16
    sfreq = 200.0  # 5 ms per sample -> min_ms=20.0 => 4 samples

    # Build 3 orthogonal average-referenced unit templates
    raw_t = rng.normal(size=(3, n_ch))
    raw_t -= raw_t.mean(axis=1, keepdims=True)
    q, _ = np.linalg.qr(raw_t.T)
    templates = q[:, :3].T
    templates -= templates.mean(axis=1, keepdims=True)
    templates /= np.linalg.norm(templates, axis=1, keepdims=True)

    # Construct synthetic signal: 3 long blocks (20 samples each) + 1-sample spike + 2-sample short run
    n_t = 60
    true_states = np.array([0] * 20 + [1] * 20 + [2] * 20, dtype=int)
    noisy_states = true_states.copy()
    noisy_states[10] = 2  # isolated 1-sample spike inside state 0 block
    noisy_states[30:32] = 0  # 2-sample (10 ms < 20 ms) short segment inside state 1 block

    amps = np.linspace(1.5, 3.0, n_t)
    eeg = np.vstack([templates[s] * amps[t] for t, s in enumerate(noisy_states)]).T
    eeg += rng.normal(0.0, 0.05, size=eeg.shape)  # tiny sensor noise

    # 1. Independent GFP reconciliation
    gfp_fn = compute.compute_gfp(eeg)
    gfp_direct = np.sqrt(np.mean((eeg - eeg.mean(axis=0, keepdims=True)) ** 2, axis=0))
    assert np.allclose(gfp_fn, gfp_direct, atol=1e-12, rtol=1e-12)

    # 2. Cartool backfitting: NO -1 unassigned gaps, removes 1-sample spike & <min_ms short run
    bf = compute.backfit_microstates(
        eeg,
        templates,
        sfreq=sfreq,
        min_ms=20.0,
        smooth_window=3,
        smooth_lambda=5.0,
        polarity_sensitive=False,
    )
    labels = bf["labels"]
    assert labels.shape == (n_t,)
    assert np.all((labels >= 0) & (labels < 3)), "Cartool backfitting must assign every frame to 0..K-1 (no -1 gaps)"
    # Spike at t=10 and 2-sample short segment at t=30..31 must be smoothed away
    assert labels[10] == 0
    assert np.all(labels[30:32] == 1)
    # Every remaining segment must meet min_samples=4
    for a, b, _ in label_runs(labels):
        assert (b - a) >= 4

    # 3. Independent spatial correlation & GEV reconciliation (< 1e-10)
    eeg_ref = eeg - eeg.mean(axis=0, keepdims=True)
    r_independent = np.array(
        [abs(sp_stats.pearsonr(eeg_ref[:, t], templates[labels[t]]).statistic) for t in range(n_t)]
    )
    assert np.allclose(bf["correlations"], r_independent, atol=1e-10)

    gfp_ref = np.std(eeg_ref, axis=0)
    gev_independent = float(np.sum((gfp_ref * r_independent) ** 2) / np.sum(gfp_ref**2))
    assert bf["gev"] == pytest.approx(gev_independent, abs=1e-10)
    assert float(np.sum(bf["gev_per_state"])) == pytest.approx(bf["gev"], abs=1e-10)
    assert float(np.sum(bf["coverage"])) == pytest.approx(1.0, abs=1e-10)
    assert "provenance" in bf
    step_names = [s["step"] for s in bf["provenance"]["steps"]]
    assert {"average_ref", "cartool_window_smoothing", "short_segment_elimination"}.issubset(step_names)


def test_microstate_clustering_variants_and_alignment():
    _, sfreq, erp_times, ev_left, ev_right = _load_eegbci()
    post = erp_times >= -1e-9
    subjects = np.concatenate([ev_left[:, :, post], ev_right[:, :, post]], axis=0) * 1e6
    ga = subjects.mean(axis=0)

    peaks = compute.extract_gfp_peaks(ga, sfreq, min_peak_distance_ms=10.0)
    assert peaks.ndim == 1 and peaks.size >= 4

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

    # Hungarian alignment: polarity-insensitive vs polarity-sensitive
    flipped = -t_km_peaks[::-1]
    aligned_inv, corrs_inv, perm_inv = compute.align_templates(flipped, t_km_peaks, polarity_sensitive=False)
    assert np.allclose(corrs_inv, 1.0, atol=1e-10)
    assert np.array_equal(perm_inv, np.array([3, 2, 1, 0]))
    assert np.allclose(aligned_inv, t_km_peaks, atol=1e-10)

    _, corrs_single, _ = compute.align_templates(-t_km_peaks[:1], t_km_peaks[:1], polarity_sensitive=True)
    assert corrs_single[0] == pytest.approx(-1.0, abs=1e-10)


# ---------------------------------------------------------------------------
# 3. Slides 14 & 15: real [0, 800 ms], identical GFP, Cartool backfit, subject_order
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


def test_slides_14_and_15_cartool_backfit_real_times_and_subject_order_modes():
    # Slide 14: real [0, 800 ms] axis, identical target GFP, zero -1 gaps, clean QA
    data14 = build_demo_approach_data_from_eegbci(kind="gfp", n_approaches=8)
    times_ms = np.asarray(data14["times_ms"], dtype=float)
    assert times_ms[0] == pytest.approx(0.0, abs=1e-6)
    assert 750.0 <= times_ms[-1] <= 820.0, f"Expected real ~800 ms window, got {times_ms[-1]}"

    ref_gfp = data14["approaches"][0]["gfp"]
    for idx, app in enumerate(data14["approaches"]):
        assert np.allclose(app["gfp"], ref_gfp), f"Approach {idx} used a different GFP signal!"
        seg = np.asarray(app["segmentation"], dtype=int)
        assert np.all((seg >= 0) & (seg < 4)), f"Approach {idx} has invalid/unassigned labels!"
        assert 0.0 <= float(app["gev"]) <= 1.0

    fig14 = plugins.render_plugin("microstate_approach_gfp", data14, ppt={"size": "16:9", "transparent": True})
    try:
        assert hasattr(fig14, "_brainplot_provenance")
        assert len(fig14._brainplot_provenance["steps"]) >= 2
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

    # Slide 15: verify all 3 subject_order modes ("original", "dominant_state", "cluster")
    base_share_data = build_demo_approach_data_from_eegbci(kind="share", n_approaches=8, subject_order="original")
    base_share0 = base_share_data["approaches"][0]["share"]
    assert np.allclose(base_share0.sum(axis=0), 1.0, atol=1e-10)

    for order_mode in ("original", "dominant_state", "cluster"):
        data15 = build_demo_approach_data_from_eegbci(kind="share", n_approaches=8, subject_order=order_mode)
        assert data15["subject_order"] == order_mode
        for app in data15["approaches"]:
            seq = np.asarray(app["subject_sequences"], dtype=int)
            assert np.all((seq >= 0) & (seq < 5))
            share = np.asarray(app["share"], dtype=float)
            assert share.shape[0] == 5
            assert np.allclose(share.sum(axis=0), 1.0, atol=1e-10)
        # Reordering subject rows must NOT alter the aggregated share matrix
        assert np.allclose(data15["approaches"][0]["share"], base_share0, atol=1e-12)

        fig15 = plugins.render_plugin(
            "microstate_approach_share",
            data15,
            ppt={"size": "16:9", "transparent": True},
            subject_order=order_mode,
        )
        try:
            assert fig15._brainplot_plugin_meta["subject_order"] == order_mode
            assert hasattr(fig15, "_brainplot_provenance")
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
        assert hasattr(fig_gfp, "_brainplot_provenance")
        _assert_all_topomaps_circular(fig_gfp, expected_min_count=32)
        qa = brain_qa.evaluate_figure(fig_gfp)
        assert qa["fail_count"] == 0, qa
    finally:
        plt.close(fig_gfp)

    fig_share = plugins.render_plugin(
        "microstate_approach_share",
        raw_payload,
        ppt={"size": "16:9"},
        subject_order="cluster",
    )
    try:
        assert fig_share._brainplot_plugin_meta["subject_order"] == "cluster"
        assert hasattr(fig_share, "_brainplot_provenance")
        _assert_all_topomaps_circular(fig_share, expected_min_count=32)
        qa = brain_qa.evaluate_figure(fig_share)
        assert qa["fail_count"] == 0, qa
    finally:
        plt.close(fig_share)


# ---------------------------------------------------------------------------
# 4. Cross-module compute-to-plot integration tests & provenance stamping
# ---------------------------------------------------------------------------


def test_cross_module_microstate_erp_tfr_topo_decoding_stats():
    info, sfreq, erp_times, ev_left, ev_right = _load_eegbci()
    ev_list_a = [mne.EvokedArray(ev_left[i], info, tmin=float(erp_times[0])) for i in range(ev_left.shape[0])]
    ev_list_b = [mne.EvokedArray(ev_right[i], info, tmin=float(erp_times[0])) for i in range(ev_right.shape[0])]

    # 1. bp.microstate.plot(evoked, kind="gfp", n_states=4, smooth_window=3, smooth_lambda=5.0)
    disp_ms = bp.microstate.plot(
        ev_list_a[0],
        kind="gfp",
        n_states=4,
        smooth_window=3,
        smooth_lambda=5.0,
        average_ref=True,
    )
    assert hasattr(disp_ms.ax, "_brainplot_backfit")
    assert np.all(disp_ms.ax._brainplot_backfit["labels"] >= 0)
    assert 0.0 <= disp_ms.ax._brainplot_backfit["gev"] <= 1.0
    assert hasattr(disp_ms.fig, "_brainplot_provenance")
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
    assert hasattr(disp_erp.fig, "_brainplot_provenance")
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
    assert hasattr(disp_tfr.fig, "_brainplot_provenance")
    disp_tfr.close()

    ts_2d = rng.normal(0.0, 1.0, size=(4, 512))
    disp_psd = bp.tfr.plot(ts_2d, kind="psd", sfreq=sfreq, fmin=2.0, fmax=35.0)
    assert hasattr(disp_psd.fig, "_brainplot_provenance")
    disp_psd.close()

    # 4. bp.topo.plot(ev_list, kind="uncertainty", time=0.25) and bp.topo.plot(spectrum, kind="psd", fmin=8, fmax=12)
    disp_unc = bp.topo.plot(ev_list_a, kind="uncertainty", time=0.25, error="se")
    assert len(disp_unc.axes) == 2
    assert hasattr(disp_unc.fig, "_brainplot_provenance")
    disp_unc.close()

    raw_syn = mne.io.RawArray(rng.normal(0, 1e-5, size=(len(info.ch_names), 640)), info, verbose=False)
    spectrum = raw_syn.compute_psd(method="welch", fmin=1.0, fmax=30.0, n_fft=160, verbose=False)
    disp_psd_topo = bp.topo.plot(spectrum, kind="psd", fmin=8.0, fmax=12.0)
    assert hasattr(disp_psd_topo.fig, "_brainplot_provenance")
    disp_psd_topo.close()

    # 5. bp.decoding.plot 2-D timecourse & 3-D generalization with stat_test="fdr"
    dec_times = np.linspace(-0.1, 0.5, 25)
    subj_scores_2d = 0.5 + rng.normal(0.0, 0.03, size=(12, dec_times.size))
    subj_scores_2d[:, 10:18] += 0.18
    disp_dec_tc = bp.decoding.plot(subj_scores_2d, times=dec_times, kind="timecourse", stat_test="fdr", chance=0.5)
    assert hasattr(disp_dec_tc.ax, "_brainplot_stats")
    assert np.any(disp_dec_tc.ax._brainplot_stats["sig_mask"][10:18])
    assert hasattr(disp_dec_tc.fig, "_brainplot_provenance")
    disp_dec_tc.close()

    subj_gen_3d = 0.5 + rng.normal(0.0, 0.03, size=(10, dec_times.size, dec_times.size))
    subj_gen_3d[:, 8:15, 8:15] += 0.16
    disp_dec_gen = bp.decoding.plot(subj_gen_3d, times=dec_times, kind="generalization", stat_test="fdr", chance=0.5)
    assert hasattr(disp_dec_gen.ax, "_brainplot_stats")
    assert np.any(disp_dec_gen.ax._brainplot_stats["sig_mask"])
    assert hasattr(disp_dec_gen.fig, "_brainplot_provenance")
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
    assert hasattr(disp_cl.fig, "_brainplot_provenance")
    disp_cl.close()

    df = pd.DataFrame({"x": np.arange(15, dtype=float), "y": np.arange(15, dtype=float) * 1.5 + rng.normal(0, 0.5, 15)})
    disp_sc = bp.stats.plot(df, kind="scatter", x="x", y="y", annotate_stats=True)
    assert hasattr(disp_sc.ax, "_brainplot_stats")
    assert disp_sc.ax._brainplot_stats["r"] > 0.9
    assert hasattr(disp_sc.fig, "_brainplot_provenance")
    disp_sc.close()

    disp_conn = bp.stats.plot(ts_2d, kind="conn", compute="corr", labels=ch_names)
    assert hasattr(disp_conn.fig, "_brainplot_provenance")
    disp_conn.close()
