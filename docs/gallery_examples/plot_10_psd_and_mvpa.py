"""
Real resting alpha PSD, band topomap, and motor imagery decoding
================================================================

Demonstrates ``bp.tfr.plot(..., kind="psd")``, ``bp.topo.plot(..., kind="psd")``,
``bp.decoding.plot(..., kind="timecourse")``, and
``bp.decoding.plot(..., kind="generalization")`` on real PhysioNet EEGBCI EEG.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import brainplot as bp

if "__file__" in globals():
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

from examples.real_eeg_data import load_real_eeg_fixture  # noqa: E402

d = load_real_eeg_fixture()
occ_idx = [d["ch_names"].index(c) for c in ("O1", "Oz", "O2", "POz") if c in d["ch_names"]]
psd_ec = d["psd_ec"][:, occ_idx, :].mean(axis=(0, 1))
psd_eo = d["psd_eo"][:, occ_idx, :].mean(axis=(0, 1))
scores_mean = d["decoding_scores"].mean(axis=0)
scores_sem = d["decoding_scores"].std(axis=0, ddof=1) / np.sqrt(len(d["subjects"]))
sig_mask = (scores_mean - 1.96 * scores_sem) > 0.5
gen_mean = d["decoding_gen"].mean(axis=0)

with bp.house_context():
    fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 118 / 25.4), dpi=200, layout="constrained")

    bp.tfr.plot(
        d["psd_freqs"],
        np.vstack([psd_ec, psd_eo]),
        kind="psd",
        labels=["Eyes Closed", "Eyes Open"],
        bands=True,
        ax=axes[0, 0],
    )
    y0, y1 = axes[0, 0].get_ylim()
    axes[0, 0].set_ylim(y0, y1 + 3.0)
    axes[0, 0].legend(loc="lower left", frameon=False, fontsize=7.0)
    axes[0, 0].set_title("A. Resting Alpha PSD (EEGBCI O1/Oz/O2)", loc="left")

    bp.topo.plot(
        d["alpha_diff_topo"] * 1e12,
        info=d["info"],
        kind="psd",
        band_label="B. Occipital Alpha (8-12 Hz, EC - EO)",
        ax=axes[0, 1],
    )

    bp.decoding.plot(
        d["decoding_times"],
        scores_mean,
        kind="timecourse",
        sem=scores_sem,
        chance=0.5,
        sig_mask=sig_mask,
        metric="Accuracy",
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("C. Time-Resolved Imagery vs. Rest Decoding", loc="left")

    cax = axes[1, 1].inset_axes([1.02, 0.18, 0.035, 0.64])
    bp.decoding.plot(
        d["decoding_times"],
        gen_mean,
        kind="generalization",
        chance=0.5,
        metric="Accuracy",
        ax=axes[1, 1],
        cax=cax,
    )
    axes[1, 1].set_title("D. Temporal Generalization Matrix", loc="left")

    plt.show()
