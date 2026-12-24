"""Tests for Feature A: ERP Joint Butterfly + Peak Topomaps (bp.erp.joint)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import mne
import numpy as np
import pytest

matplotlib.use("Agg")
from matplotlib.patches import ConnectionPatch

import brainplot as bp

MONTAGE_NAME = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"


def _make_evoked(n_ch: int = 16, seed: int = 42) -> mne.EvokedArray:
    rng = np.random.default_rng(seed)
    montage = mne.channels.make_standard_montage(MONTAGE_NAME)
    info = mne.create_info(ch_names=montage.ch_names[:n_ch], sfreq=250.0, ch_types="eeg")
    info.set_montage(montage)
    times = np.linspace(-0.2, 0.7, 226)
    # Three distinct peaks (N1 at 0.12s, P2 at 0.25s, P3 at 0.42s) with spatial gradients
    weights1 = np.linspace(-1.0, 1.0, n_ch)
    weights2 = np.cos(np.linspace(0.0, np.pi, n_ch))
    weights3 = np.sin(np.linspace(0.0, np.pi, n_ch))
    data = (
        weights1[:, None] * (-3.5e-6) * np.exp(-0.5 * ((times - 0.12) / 0.025) ** 2)
        + weights2[:, None] * (4.0e-6) * np.exp(-0.5 * ((times - 0.25) / 0.03) ** 2)
        + weights3[:, None] * (5.5e-6) * np.exp(-0.5 * ((times - 0.42) / 0.045) ** 2)
        + rng.normal(0.0, 0.25e-6, size=(n_ch, times.size))
    )
    return mne.EvokedArray(data, info, tmin=-0.2, nave=40, comment="Target", verbose=False)


def test_erp_joint_auto_peaks_and_qa_pass():
    evoked = _make_evoked()
    disp = bp.erp.joint(evoked, title="Grand-Average ERP Joint")
    try:
        assert isinstance(disp, bp.Display)
        assert disp.kind == "erp_joint"
        # Butterfly axis + topomap axes + shared colorbar axis
        assert len(disp.fig.axes) >= 5
        # Callout leader lines connecting waveform peaks to topomaps
        conn_patches = [a for a in disp.fig.artists if isinstance(a, ConnectionPatch)]
        assert len(conn_patches) >= 2
        # Default QA must pass with 0 Tier-1 failures
        qa = disp.qa()
        assert qa["fail_count"] == 0, f"Unexpected QA failures: {qa}"
    finally:
        disp.close()


def test_erp_joint_explicit_times_and_dispatch_aliases(tmp_path: Path):
    evoked = _make_evoked(seed=7)
    out_png = tmp_path / "erp_joint.png"

    # Explicit times via bp.erp.plot(..., kind="joint")
    d_joint = bp.erp.plot(
        evoked,
        kind="butterfly_topomap",
        times=[0.12, 0.25, 0.42],
        title="Explicit Peaks",
        caption="Synthetic ERP joint",
        save=out_png,
    )
    try:
        assert d_joint.kind == "erp_joint"
        assert d_joint.caption() == "Synthetic ERP joint"
        assert out_png.is_file() and out_png.stat().st_size > 0
        conn_patches = [a for a in d_joint.fig.artists if isinstance(a, ConnectionPatch)]
        assert len(conn_patches) == 3
        assert d_joint.qa()["fail_count"] == 0
    finally:
        d_joint.close()

    # The old kind="combo" on one Evoked drew this figure and still does
    with pytest.warns(FutureWarning, match="bp.erp.butterfly_topomap"):
        d_combo = bp.erp.plot(evoked, kind="combo", times=[0.12, 0.42])
    try:
        assert d_combo.kind == "erp_joint"
        assert len([a for a in d_combo.fig.artists if isinstance(a, ConnectionPatch)]) == 2
    finally:
        d_combo.close()

    # Top-level polymorphic bp.plot(evoked, kind="joint", times=...)
    d_poly = bp.plot(evoked, kind="butterfly_topomap", times=[0.12, 0.42])
    try:
        assert d_poly.kind == "erp_joint"
        assert d_poly.qa()["fail_count"] == 0
    finally:
        d_poly.close()


def test_erp_joint_dark_ppt_slide_mode():
    evoked = _make_evoked(seed=11)
    with bp.ppt_context(dark=True):
        disp = bp.erp.joint(evoked, times=[0.12, 0.42], title="Dark Slide Joint")
        try:
            assert getattr(disp.fig, "_brainplot_ppt_dark_slide", False) is True
            r, g, b, _ = disp.fig.get_facecolor()
            assert (r + g + b) / 3.0 < 0.25
            qa = disp.qa()
            assert qa["fail_count"] == 0, f"Dark slide QA failed: {qa}"
        finally:
            disp.close()


def test_erp_joint_inside_mosaic_subfig():
    evoked = _make_evoked(seed=13)
    with bp.mosaic("AB", subfigure_keys={"A", "B"}, figsize=(11.0, 4.4)) as m:
        d_left = bp.erp.joint(evoked, times=[0.12, 0.42], subfig=m["A"], title="Joint Panel")
        d_right = bp.erp.plot(evoked, picks=evoked.ch_names[:2], ax=m["B"].subplots(), title="Waveform")
        assert d_left.fig is m.fig
        assert d_right.fig is m.fig
        m.label_panels()
        disp = m.to_display()
    try:
        assert disp.qa()["fail_count"] == 0
    finally:
        disp.close()


def test_erp_joint_rejects_non_evoked_without_info():
    with pytest.raises((TypeError, ValueError)):
        bp.erp.joint(np.zeros((8, 50)))
