"""
Single-trial ERP image, cortical ROI time-courses, and ITC
==========================================================

Demonstrates ``bp.erp.plot(..., kind="image")``, ``bp.source.plot(..., kind="traces")``,
and ``bp.tfr.plot(..., kind="itc")`` on real PhysioNet EEGBCI Motor Imagery EEG
(zero ``pyvista`` dependency required for 2-D source-space visualization).
"""

import matplotlib.pyplot as plt

import brainplot as bp
from examples.real_eeg_data import load_real_eeg_fixture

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
        kind="image",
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
        kind="timecourse",
        labels=d["source_roi_names"],
        ax=axes[1],
    )
    axes[1].set_title("B. Cortical ROI Time-Courses (EEGBCI)", loc="left")

    cax_itc = axes[2].inset_axes([1.02, 0.18, 0.035, 0.64])
    bp.tfr.plot(
        itc_c3,
        kind="itc",
        times=d["tfr_times"],
        freqs=d["tfr_freqs"],
        ax=axes[2],
        cax=cax_itc,
    )
    axes[2].set_title("C. Inter-Trial Coherence (C3)", loc="left")

    plt.show()
