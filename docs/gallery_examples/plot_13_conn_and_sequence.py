"""
Real alpha-band functional connectivity and microstate transitions
==================================================================

Demonstrates ``bp.stats.plot(..., kind="conn")`` (matrix and circular
connectogram) on real PhysioNet EEGBCI 8--13 Hz alpha-envelope correlations
across 8 canonical electrodes, alongside ``bp.microstate.plot(..., kind="occupancy")``
and ``kind="transitions"`` on real Eyes-Closed microstate sequences.
"""

import matplotlib.pyplot as plt

import brainplot as bp
from examples.real_eeg_data import load_real_eeg_fixture

d = load_real_eeg_fixture()
raw_labels = bp.microstate.segment(d["ev_ms_ec"].data, d["ms_templates"], d["sfreq"], min_ms=25.0, sensitive=False)
state_names = [f"S{int(i) + 1}" for i in raw_labels]

with bp.house_context():
    fig, axes = plt.subplots(1, 3, figsize=(183 / 25.4, 58 / 25.4), dpi=200, layout="constrained")

    cax = axes[0].inset_axes([1.02, 0.18, 0.035, 0.64])
    bp.stats.plot(
        d["conn_matrix"],
        kind="matrix",
        labels=d["conn_roi_names"],
        ax=axes[0],
        cax=cax,
    )
    axes[0].set_title("A. Alpha-Band Connectivity (EEGBCI)", loc="left")

    bp.microstate.plot(
        state_names,
        kind="occupancy",
        state_order=["S1", "S2", "S3", "S4"],
        ax=axes[1],
    )
    axes[1].set_title("B. Microstate Occupancy", loc="left")

    bp.microstate.plot(
        state_names,
        kind="transitions",
        state_order=["S1", "S2", "S3", "S4"],
        ax=axes[2],
    )
    axes[2].set_title("C. Microstate Transition Matrix", loc="left")

    plt.show()
