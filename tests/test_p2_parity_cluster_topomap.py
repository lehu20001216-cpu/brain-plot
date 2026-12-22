"""Proof tests for Insight c4cba166-1ed6-4ac9-94fa-01c0b36fa049:
Cluster scalp topomap renderer, dimensionless t/F scaling, Evoked info preservation, and plot_loaded forwarding.
"""

from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import pytest

import brainplot as bp
from brainplot._readers.schema import AnalysisBundle, ElectrodeMontage, PhysicalUnits, Provenance


def _make_eeg_info() -> mne.Info:
    ch_names = ["Fp1", "Fp2", "F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "O2"]
    info = mne.create_info(ch_names=ch_names, sfreq=100.0, ch_types="eeg")
    info.set_montage("colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020")
    return info


def test_cluster_topomap_t_and_f_dimensionless_scaling(tmp_path: Path):
    info = _make_eeg_info()
    times = np.linspace(-0.1, 0.5, 61)
    rng = np.random.default_rng(11)

    t_vals = rng.normal(0.0, 0.8, size=(len(info["ch_names"]), times.size))
    sig_mask = np.zeros_like(t_vals, dtype=bool)
    # Strong parietal cluster around 250-400 ms
    sig_mask[8:11, 35:50] = True
    t_vals[8:11, 35:50] += 3.8

    disp_t = bp.stats.plot(
        t_vals,
        kind="cluster_topomap",
        times=times,
        info=info,
        sig_mask=sig_mask,
        statistic="t",
        title="Cluster t-map",
    )
    try:
        assert isinstance(disp_t, bp.Display)
        assert disp_t.kind == "cluster_topomap"
        # Verify dimensionless scaling (no 1e6 voltage scaling!)
        clim = disp_t.fig.axes[0].images[0].get_clim()
        assert abs(clim[1]) < 20.0
        out_t = tmp_path / "cluster_topo_t.png"
        disp_t.save(out_t, dpi=150, validate_qa=True)
        assert out_t.is_file()
    finally:
        disp_t.close()

    f_vals = np.abs(t_vals) ** 2
    disp_f = bp.stats.cluster_topomap(
        f_vals,
        times=times,
        info=info,
        sig_mask=sig_mask,
        statistic="F",
        title="Cluster F-map",
    )
    try:
        assert isinstance(disp_f, bp.Display)
        assert disp_f.kind == "cluster_topomap"
        clim_f = disp_f.fig.axes[0].images[0].get_clim()
        assert clim_f[0] == pytest.approx(0.0)
        assert clim_f[1] > 0.0 and clim_f[1] < 100.0
        out_f = tmp_path / "cluster_topo_f.png"
        disp_f.save(out_f, dpi=150, validate_qa=True)
        assert out_f.is_file()
    finally:
        disp_f.close()


def test_cluster_topomap_evoked_lists_preserve_info_and_waveform(tmp_path: Path):
    info = _make_eeg_info()
    times = np.linspace(-0.1, 0.5, 61)
    rng = np.random.default_rng(99)
    n_subj = 10

    cond_a: list[mne.Evoked] = []
    cond_b: list[mne.Evoked] = []
    for _ in range(n_subj):
        base = rng.normal(0.0, 2e-6, size=(len(info["ch_names"]), times.size))
        eff = np.zeros_like(base)
        eff[8:11, 35:48] = 6e-6  # strong P3 difference
        cond_a.append(mne.EvokedArray(base + eff, info.copy(), tmin=-0.1, verbose="error"))
        cond_b.append(mne.EvokedArray(base, info.copy(), tmin=-0.1, verbose="error"))

    disp = bp.stats.plot((cond_a, cond_b), kind="cluster_topomap", show_waveform=True, title="Paired Cluster ERP")
    try:
        assert isinstance(disp, bp.Display)
        assert disp.kind == "cluster_topomap"
        assert len(disp.fig.subfigs) == 2
        out_png = tmp_path / "cluster_topo_waveform.png"
        disp.save(out_png, dpi=150, validate_qa=True)
        assert out_png.is_file()
    finally:
        disp.close()


def test_cluster_topomap_no_significant_cells_graceful(tmp_path: Path):
    info = _make_eeg_info()
    times = np.linspace(0.0, 0.4, 41)
    vals = np.zeros((len(info["ch_names"]), times.size))
    vals[6, :] = 0.5
    empty_mask = np.zeros_like(vals, dtype=bool)

    disp = bp.stats.cluster_topomap(vals, times=times, info=info, sig_mask=empty_mask, statistic="t")
    try:
        assert isinstance(disp, bp.Display)
        fig_texts = [t.get_text() for t in disp.fig.texts]
        assert any("No significant clusters" in txt for txt in fig_texts)
        out_png = tmp_path / "cluster_topo_nosig.png"
        disp.save(out_png, dpi=150, validate_qa=True)
        assert out_png.is_file()
    finally:
        disp.close()


def test_cluster_topomap_requires_info():
    times = np.linspace(0.0, 0.4, 21)
    vals = np.zeros((5, 21))
    with pytest.raises(ValueError, match="info="):
        bp.stats.cluster_topomap(vals, times=times)


def test_plot_loaded_forwards_info_and_cluster_pvalues(tmp_path: Path):
    info = _make_eeg_info()
    ch_names = list(info["ch_names"])
    times_ms = np.linspace(-100.0, 500.0, 61)
    vals = np.zeros((len(ch_names), times_ms.size), dtype=float)
    vals[8:11, 35:50] = 4.2
    sig_mask = np.zeros_like(vals, dtype=bool)
    sig_mask[8:11, 35:50] = True
    cluster_ids = np.zeros_like(vals, dtype=int)
    cluster_ids[8:11, 35:50] = 1

    montage_pos = np.array([ch["loc"][:3] for ch in info["chs"]], dtype=float)
    bundle = AnalysisBundle(
        data=vals,
        ch_names=ch_names,
        times_ms=times_ms,
        sfreq=100.0,
        units=PhysicalUnits(voltage_unit="t", time_unit="ms"),
        montage=ElectrodeMontage(ch_names=ch_names, positions=montage_pos, coord_frame="head"),
        provenance=Provenance(source_software="fieldtrip", artifact_type="stats", source_files=["stat.mat"]),
        aux={
            "sig_mask": sig_mask,
            "cluster_ids": cluster_ids,
            "posclusters": [{"prob": 0.012, "clusterstat": 48.0}],
            "negclusters": [],
            "statistic": "t",
        },
    )

    disp = bp.plot(bundle, kind="cluster_topomap")
    try:
        assert isinstance(disp, bp.Display)
        assert disp.kind == "cluster_topomap"
        shown = [t.get_text() for ax in disp.fig.axes for t in (ax.xaxis.label, *ax.texts)]
        assert any("p = 0.012" in lbl for lbl in shown)
        out_png = tmp_path / "cluster_topo_bundle.png"
        disp.save(out_png, dpi=150, validate_qa=True)
        assert out_png.is_file()
    finally:
        disp.close()


def test_cluster_topomap_waveform_condition_validation_and_consistent_scaling():
    info = _make_eeg_info()
    times = np.linspace(-0.1, 0.4, 51)
    n_ch = len(info["ch_names"])
    t_vals = np.zeros((n_ch, times.size), dtype=float)
    sig_mask = np.zeros_like(t_vals, dtype=bool)
    sig_mask[8:11, 25:40] = True
    t_vals[8:11, 25:40] = 3.5

    # Mismatched condition array shape must raise ValueError (never UnboundLocalError)
    with pytest.raises(ValueError, match="expected"):
        bp.stats.cluster_topomap(
            t_vals,
            times=times,
            info=info,
            sig_mask=sig_mask,
            show_waveform=True,
            conditions={"BadShape": np.zeros((n_ch + 2, times.size))},
        )

    # Mixed magnitudes straddling 1e-2 must share a single consistent scale factor
    cond_small = np.full((n_ch, times.size), 0.005, dtype=float)
    cond_large = np.full((n_ch, times.size), 0.05, dtype=float)
    disp = bp.stats.cluster_topomap(
        t_vals,
        times=times,
        info=info,
        sig_mask=sig_mask,
        show_waveform=True,
        conditions={"Small": cond_small, "Large": cond_large},
    )
    try:
        wf_ax = disp.ax
        lines = {
            line.get_label(): line.get_ydata() for line in wf_ax.get_lines() if not line.get_label().startswith("_")
        }
        assert "Small" in lines and "Large" in lines
        assert np.max(np.abs(lines["Small"])) == pytest.approx(0.005)
        assert np.max(np.abs(lines["Large"])) == pytest.approx(0.05)
        assert wf_ax.get_ylabel() == "Amplitude"
    finally:
        disp.close()
