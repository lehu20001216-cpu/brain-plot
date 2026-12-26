"""End-to-end regression tests for all 7 systematic v5.0 breakpoints."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import matplotlib
import mne
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import brainplot as bp

REPO_ROOT = Path(__file__).resolve().parents[1]
MONTAGE_NAME = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"


def _make_info(n_ch: int = 8) -> mne.Info:
    montage = mne.channels.make_standard_montage(MONTAGE_NAME)
    info = mne.create_info(ch_names=montage.ch_names[:n_ch], sfreq=200.0, ch_types="eeg")
    info.set_montage(montage)
    return info


def _make_evoked(info: mne.Info, seed: int = 0) -> mne.EvokedArray:
    rng = np.random.default_rng(seed)
    times = np.linspace(-0.2, 0.6, 161)
    wave = 4e-6 * np.exp(-0.5 * ((times - 0.35) / 0.06) ** 2)
    data = wave[None, :] + rng.normal(0.0, 0.4e-6, size=(len(info.ch_names), times.size))
    return mne.EvokedArray(data, info, tmin=-0.2, nave=25, comment="Target", verbose=False)


# ---------------------------------------------------------------------------
# Breakpoint 1: Dict of NumPy arrays -> multi-condition ERP + clear missing times= error
# ---------------------------------------------------------------------------


def test_breakpoint1_dict_of_numpy_arrays_and_missing_times_error():
    times = np.linspace(-0.2, 0.6, 81)
    cond_a = 3.5 * np.exp(-0.5 * ((times - 0.30) / 0.05) ** 2)
    cond_b = -2.0 * np.exp(-0.5 * ((times - 0.20) / 0.04) ** 2)

    d1 = bp.erp.plot({"CondA": cond_a, "CondB": cond_b}, times=times, unit="uV")
    try:
        assert isinstance(d1, bp.Display) and d1.kind == "erp"
        labels = [ln.get_label() for ln in d1.ax.lines if not ln.get_label().startswith("_")]
        assert "CondA" in labels and "CondB" in labels
    finally:
        d1.close()

    # Also via top-level bp.plot()
    d2 = bp.plot({"CondA": cond_a, "CondB": cond_b}, times=times, unit="uV")
    try:
        assert isinstance(d2, bp.Display) and d2.kind == "erp"
    finally:
        d2.close()

    # Missing times= must raise clear English message
    with pytest.raises(ValueError, match=r"Array input needs a sample grid in seconds \(pass times=\.\.\.\)\."):
        bp.erp.plot({"CondA": cond_a, "CondB": cond_b}, unit="uV")


# ---------------------------------------------------------------------------
# Breakpoint 2: Directory scan (MNE dirs not skipped) & wide CSV -> erp_table
# ---------------------------------------------------------------------------


def test_breakpoint2_directory_scan_mne_and_wide_csv(tmp_path: Path):
    # 1. Directory containing an MNE evoked -ave.fif file must be discovered
    mne_dir = tmp_path / "mne_folder"
    mne_dir.mkdir()
    info = _make_info(6)
    ev = _make_evoked(info)
    ev.save(mne_dir / "grand-ave.fif", overwrite=True, verbose=False)
    b_dir = bp.load(mne_dir)
    assert isinstance(b_dir[0], mne.Evoked)
    assert b_dir[0].times is not None and len(b_dir[0].times) == len(ev.times)

    # 2. Wide CSV (time_ms,Fz,Cz,Pz) -> erp_table preserving channel names
    csv_path = tmp_path / "wide_erp.csv"
    csv_path.write_text(
        "time_ms,Fz,Cz,Pz\n-100,0.1,0.2,0.0\n0,0.0,0.1,-0.1\n100,1.5,2.0,1.2\n300,3.2,4.5,5.1\n",
        encoding="utf-8",
    )
    rep = bp.inspect(csv_path)
    assert rep["details"]["legacy_inspect"]["detected_kind"] == "erp_table"
    b_csv = bp.load(csv_path)
    assert b_csv.artifact_type == "waveforms"
    assert list(b_csv.ch_names) == ["Fz", "Cz", "Pz"]
    assert b_csv.times_ms is not None and len(b_csv.times_ms) == 4

    # End-to-end bp.plot(bp.load(wide_csv)).save(..., validate_qa=True) must preserve CSV channel names in legend
    disp_csv = bp.plot(b_csv)
    try:
        leg = disp_csv.ax.get_legend()
        assert leg is not None, "Wide CSV plot must include a legend with CSV channel names"
        legend_labels = [t.get_text() for t in leg.get_texts()]
        assert legend_labels == ["Fz", "Cz", "Pz"]
        out_png = tmp_path / "wide_csv_erp.png"
        saved = disp_csv.save(out_png, dpi=150, validate_qa=True)
        assert saved.is_file()
    finally:
        disp_csv.close()


# ---------------------------------------------------------------------------
# Breakpoint 3: Default QA passes on built-in scalar figures; missing_colorbar stays FAIL
# ---------------------------------------------------------------------------


def test_breakpoint3_default_qa_passes_and_missing_colorbar_stays_tier1_fail():
    info = _make_info(8)
    ev = _make_evoked(info)
    times = np.linspace(-0.2, 0.6, 41)
    freqs = np.linspace(4.0, 30.0, 12)
    rng = np.random.default_rng(19)

    displays = [
        bp.topo.plot(ev, time=0.35),
        bp.topo.plot(ev, times=[0.1, 0.35]),
        bp.topo.plot(rng.uniform(0.5, 2.0, 8), info=info, by="band", band_label="Alpha"),
        bp.tfr.plot(rng.normal(0, 1, (12, 41)), times=times, freqs=freqs, unit="dB"),
        bp.erp.erpimage_waveform(rng.normal(0, 2, (12, 41)), times=times, unit="uV"),
        bp.decoding.plot(times, 0.5 + 0.15 * np.eye(41), chance=0.5),
        bp.stats.plot(rng.normal(0, 2, (4, 41)), kind="raster", times=times, channels=["Fz", "Cz", "Pz", "Oz"]),
        bp.stats.plot(np.eye(4) * 0.5 + 0.2, labels=["F", "C", "P", "O"], kind="connectivity"),
        bp.source.plot(rng.normal(0, 1, (10, 10)), kind="slice"),
        bp.erp.joint(ev, times=[0.12, 0.35]),
    ]
    for d in displays:
        try:
            qa = d.qa()
            assert qa["fail_count"] == 0, f"Built-in {d.kind} failed default QA: {qa}"
        finally:
            d.close()

    # Tier-1 missing_colorbar gate MUST remain strict FAIL when colorbar is manually omitted
    fig, ax = plt.subplots(figsize=(4, 3))
    try:
        ax.imshow(rng.normal(0, 1, (10, 10)))
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        report = bp.Display(fig, ax).qa()
        cb_checks = [c for c in report["checks"] if c["check_id"] == "missing_colorbar"]
        assert len(cb_checks) == 1 and cb_checks[0]["severity"] == "FAIL"
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Breakpoint 4: Fidelity mode QA propagation
# ---------------------------------------------------------------------------


def test_breakpoint4_fidelity_mode_qa_propagation(tmp_path: Path):
    times = np.linspace(-0.2, 0.6, 51)
    y = 3.0 * np.sin(times * 8.0)

    with bp.theme(style_mode="fidelity"):
        disp = bp.erp.plot(y, times=times, unit="uV")
        try:
            assert getattr(disp.fig, "_brainplot_qa_mode", None) == "fidelity"
            qa = disp.qa()
            assert qa["mode"] == "fidelity"
            assert qa["fail_count"] == 0
            saved = disp.save(tmp_path / "fidelity_erp.png", validate_qa=True)
            assert saved.is_file()
        finally:
            disp.close()


# ---------------------------------------------------------------------------
# Breakpoint 5: Mosaic SubFigure style inheritance & label_panels() placement
# ---------------------------------------------------------------------------


def test_breakpoint5_mosaic_style_inheritance_and_label_panels():
    times = np.linspace(-0.2, 0.6, 41)
    y = np.sin(times * 6.0)

    with bp.theme("nature", panel_label_case="upper"):
        with bp.mosaic("AB", subfigure_keys={"A", "B"}, figsize=(8.0, 3.6)) as m:
            bp.erp.plot(y, times=times, unit="uV", subfig=m["A"], title="Panel One")
            bp.erp.plot(-y, times=times, unit="uV", subfig=m["B"], title="Panel Two")
            m.label_panels()
            # Panel labels should be anchored to child data axes in uppercase ("A", "B")
            texts_a = [t.get_text() for t in m["A"].axes[0].texts]
            texts_b = [t.get_text() for t in m["B"].axes[0].texts]
            assert "A" in texts_a
            assert "B" in texts_b
            disp = m.to_display()
        try:
            assert disp.qa()["fail_count"] == 0
        finally:
            disp.close()


# ---------------------------------------------------------------------------
# Breakpoint 6: Unified ppt_context restoring rcParams on exit & exception
# ---------------------------------------------------------------------------


def test_breakpoint6_unified_ppt_context_restoration():
    rc_before = dict(matplotlib.rcParams)
    ctx_before = bp.active_style_context()

    # Both bp.ppt_context and bp.ppt.ppt_context work with dark= and dark_slide=
    with bp.ppt_context(dark=True) as st:
        assert st.ppt_theme == "dark"
        assert matplotlib.rcParams["figure.facecolor"] != rc_before["figure.facecolor"]

    assert dict(matplotlib.rcParams) == rc_before
    assert bp.active_style_context() == ctx_before

    with pytest.raises(RuntimeError, match="ppt boom"):
        with bp.ppt.ppt_context(dark_slide=True):
            assert matplotlib.rcParams["axes.edgecolor"] != rc_before["axes.edgecolor"]
            raise RuntimeError("ppt boom")

    assert dict(matplotlib.rcParams) == rc_before
    assert bp.active_style_context() == ctx_before


# ---------------------------------------------------------------------------
# Breakpoint 7: Zero import-time side effects
# ---------------------------------------------------------------------------


def test_breakpoint7_zero_import_time_side_effects():
    code = (
        "import sys, matplotlib\n"
        "rc_before = dict(matplotlib.rcParams)\n"
        "import brainplot\n"
        "assert dict(matplotlib.rcParams) == rc_before, 'import brainplot mutated rcParams'\n"
        "for mod in ('pyvista', 'nilearn', 'nibabel', 'matplotlib.pyplot'):\n"
        "    assert mod not in sys.modules, f'{mod} was eagerly imported'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
