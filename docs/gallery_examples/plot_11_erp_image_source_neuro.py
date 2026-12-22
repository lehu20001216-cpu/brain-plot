"""
Single-trial ERP image, cortical ROI time-courses, and ITC
==========================================================

Demonstrates ``bp.erp.plot(..., kind="erpimage")``, ``bp.source.plot(..., kind="traces")``,
and ``bp.tfr.plot(..., measure="itc")`` on real PhysioNet EEGBCI Motor Imagery EEG
(zero ``pyvista`` dependency required for 2-D source-space visualization).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

import brainplot as bp

if "__file__" in globals():
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

from examples.real_eeg_data import load_real_eeg_fixture  # noqa: E402

d = load_real_eeg_fixture()
trials = d["single_trials_pz_uv"]
# Sort single trials by mean amplitude in the 300-450 ms window
win = (d["erp_times"] >= 0.30) & (d["erp_times"] <= 0.45)
sort_key = trials[:, win].mean(axis=1)
itc_c3 = d["itc_left"][:, 0, :, :].mean(axis=0)

with bp.house_context():
    fig, axes = plt.subplots(1, 3, figsize=(183 / 25.4, 58 / 25.4), dpi=200, layout="constrained")

    cax_img = axes[0].inset_axes([1.02, 0.18, 0.035, 0.64])
    bp.erp.plot(
        trials,
        kind="erpimage",
        times=d["erp_times"],
        unit="uV",
        sort_by=sort_key,
        sigma=1.0,
        ax=axes[0],
        cax=cax_img,
    )
    axes[0].set_title("A. Single-Trial ERP Image (Pz/CPz/Cz)", loc="left")

    bp.source.plot(
        d["stc_rois"],
        kind="traces",
        labels=d["source_roi_names"],
        ax=axes[1],
    )
    axes[1].set_title("B. Cortical ROI Time-Courses (EEGBCI)", loc="left")

    cax_itc = axes[2].inset_axes([1.02, 0.18, 0.035, 0.64])
    bp.tfr.plot(
        itc_c3,
        kind="tfr",
        measure="itc",
        times=d["tfr_times"],
        freqs=d["tfr_freqs"],
        ax=axes[2],
        cax=cax_itc,
    )
    axes[2].set_title("C. Inter-Trial Coherence (C3)", loc="left")

    plt.show()
