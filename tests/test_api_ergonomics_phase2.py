"""Tests for Phase 2 API ergonomics: cross-domain routing, bp.plot() dispatch, and centralized eeg_io."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import mne
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import brainplot as bp

REPO_ROOT = Path(__file__).resolve().parents[1]
MONTAGE_NAME = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"


def _make_info(n_ch: int = 8) -> mne.Info:
    montage = mne.channels.make_standard_montage(MONTAGE_NAME)
    info = mne.create_info(ch_names=montage.ch_names[:n_ch], sfreq=200.0, ch_types="eeg")
    info.set_montage(montage)
    return info


def _make_evoked(info: mne.Info) -> mne.EvokedArray:
    times = np.linspace(-0.2, 0.6, 161)
    data = np.sin(2 * np.pi * 4.0 * times)[None, :] * np.linspace(1e-6, 4e-6, len(info.ch_names))[:, None]
    return mne.EvokedArray(data, info, tmin=-0.2, nave=25, verbose=False)


def test_cross_domain_routing_shortcuts():
    info = _make_info(8)
    times = np.linspace(-0.2, 0.6, 31)
    rng = np.random.default_rng(55)
    df = pd.DataFrame({"x": np.arange(10, dtype=float), "y": rng.normal(0, 1, 10)})

    # 1. band power of an array -> topo
    d_psd_topo = bp.topo.topomap(rng.uniform(0.5, 2.0, 8), info=info, band_label="Alpha")
    try:
        assert isinstance(d_psd_topo, bp.Display) and d_psd_topo.kind == "psd_topomap"
    finally:
        d_psd_topo.close()

    # 2. old bp.tfr.plot(..., kind="cluster") -> stats
    with pytest.warns(FutureWarning, match="bp.stats.raster"):
        d_tfr_cl = bp.tfr.plot(
            rng.normal(0, 2, (4, 31)), kind="cluster", times=times, channels=["Fz", "Cz", "Pz", "Oz"]
        )
    try:
        assert isinstance(d_tfr_cl, bp.Display) and d_tfr_cl.kind == "cluster"
    finally:
        d_tfr_cl.close()

    # 3. old bp.decoding.plot(..., kind="conn") -> stats
    mat = np.eye(4) * 0.5 + 0.2
    with pytest.warns(FutureWarning, match="bp.stats.connectivity"):
        d_dec_conn = bp.decoding.plot(mat, kind="conn", labels=["A", "B", "C", "D"])
    try:
        assert isinstance(d_dec_conn, bp.Display) and d_dec_conn.kind == "conn"
    finally:
        d_dec_conn.close()

    # 4. bp.behavior.plot(..., kind="scatter" | "forest") -> stats
    d_beh_sc = bp.behavior.plot(df, x="x", y="y", kind="scatter")
    try:
        assert isinstance(d_beh_sc, bp.Display) and d_beh_sc.kind == "stats"
    finally:
        d_beh_sc.close()

    d_beh_for = bp.behavior.plot([0.4, -0.2], ci=[0.1, 0.12], kind="forest")
    try:
        assert isinstance(d_beh_for, bp.Display) and d_beh_for.kind == "stats"
    finally:
        d_beh_for.close()


def test_top_level_polymorphic_bp_plot_dispatch():
    info = _make_info(8)
    ev = _make_evoked(info)
    times = np.linspace(-0.2, 0.6, 31)
    freqs = np.linspace(4.0, 30.0, 10)
    rng = np.random.default_rng(77)

    # Evoked -> erp
    d1 = bp.plot(ev, picks=info.ch_names[:2])
    try:
        assert d1.kind == "erp"
    finally:
        d1.close()

    # Evoked + kind="joint" -> erp_joint
    d2 = bp.plot(ev, kind="butterfly_topomap", times=[0.1, 0.35])
    try:
        assert d2.kind == "erp_joint"
    finally:
        d2.close()

    # Dict of arrays -> erp
    d3 = bp.plot({"A": np.sin(times * 5), "B": np.cos(times * 5)}, times=times, unit="uV")
    try:
        assert d3.kind == "erp"
    finally:
        d3.close()

    # AverageTFR -> tfr
    tfr_obj = mne.time_frequency.AverageTFRArray(
        info=info, data=rng.normal(0, 1, (8, 10, 31)), times=times, freqs=freqs
    )
    d4 = bp.plot(tfr_obj, picks=info.ch_names[:2], reduce="mean")
    try:
        assert d4.kind == "tfr"
    finally:
        d4.close()

    # DataFrame -> behavior
    df = pd.DataFrame({"g": ["Ctrl"] * 6 + ["Exp"] * 6, "rt": rng.normal(400, 25, 12)})
    d5 = bp.plot(df, x="g", y="rt")
    try:
        assert d5.kind == "behavior"
    finally:
        d5.close()

    # SourceEstimate -> source
    stc = mne.SourceEstimate(
        rng.normal(0, 1, (8, 31)),
        vertices=[np.arange(4), np.arange(4)],
        tmin=float(times[0]),
        tstep=float(times[1] - times[0]),
    )
    d6 = bp.plot(stc)
    try:
        assert d6.kind == "source"
    finally:
        d6.close()


def test_centralized_eeg_io_single_source_of_truth():
    """Ensure mne.read_epochs and mne.io.read_info are centralized in brainplot/_readers/eeg_io.py."""
    pkg_root = REPO_ROOT / "brainplot"
    eeg_io_path = pkg_root / "_readers" / "eeg_io.py"
    assert eeg_io_path.is_file()

    offenders: list[str] = []
    for py_file in sorted(pkg_root.rglob("*.py")):
        if py_file == eeg_io_path:
            continue
        text = py_file.read_text(encoding="utf-8")
        if "mne.read_epochs" in text or "mne.io.read_info" in text:
            offenders.append(str(py_file.relative_to(REPO_ROOT)))
    assert not offenders, f"Direct mne.read_epochs/mne.io.read_info calls outside eeg_io.py: {offenders}"
