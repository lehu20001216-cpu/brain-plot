"""
Real alpha-band functional connectivity and microstate transitions
==================================================================

Demonstrates ``bp.stats.plot(..., kind="connectivity")`` (matrix and circular
connectogram) on real PhysioNet EEGBCI 8--13 Hz alpha-envelope correlations
across 8 canonical electrodes, alongside ``bp.microstate.plot(..., kind="coverage")``
and ``kind="transitions"`` on real Eyes-Closed microstate sequences.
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
raw_labels = bp.microstate.segment(d["ev_ms_ec"].data, d["ms_templates"], d["sfreq"], min_ms=25.0, sensitive=False)
state_names = [f"S{int(i) + 1}" for i in raw_labels]

with bp.house_context():
    fig, axes = plt.subplots(1, 3, figsize=(183 / 25.4, 58 / 25.4), dpi=200, layout="constrained")

    cax_mat = axes[0].inset_axes([1.02, 0.18, 0.035, 0.64])
    bp.stats.plot(
        d["conn_matrix"],
        kind="connectivity",
        labels=d["conn_roi_names"],
        ax=axes[0],
        cax=cax_mat,
    )
    axes[0].set_title("A. Alpha-Band Matrix (EEGBCI)", loc="left")

    cax_circ = axes[1].inset_axes([1.02, 0.18, 0.035, 0.64])
    bp.stats.plot(
        d["conn_matrix"],
        kind="connectogram",
        labels=d["conn_roi_names"],
        top_k=16,
        bundling=0.72,
        ax=axes[1],
        cax=cax_circ,
    )
    axes[1].set_title("B. Circular Connectogram", loc="left")

    bp.microstate.plot(
        state_names,
        kind="transitions",
        state_order=["S1", "S2", "S3", "S4"],
        ax=axes[2],
    )
    axes[2].set_title("C. Microstate Transition Matrix", loc="left")

    plt.show()
