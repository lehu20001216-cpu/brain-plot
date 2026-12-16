"""
Mark significant sensor-space statistics on a cluster raster
============================================================

Uses ``bp.stats.plot(..., kind="cluster")`` on paired t-statistics comparing
real PhysioNet EEGBCI Motor Imagery vs. Rest across 12 canonical EEG channels,
outlining significant channel-by-time clusters (p < 0.05).
"""

import matplotlib.pyplot as plt

import brainplot as bp
from examples.real_eeg_data import load_real_eeg_fixture

d = load_real_eeg_fixture()
sig_mask = d["cluster_pvals"] < 0.05

with bp.house_context():
    fig, ax = plt.subplots(figsize=(89 / 25.4, 64 / 25.4), dpi=300, layout="constrained")
    cax = ax.inset_axes([1.03, 0.20, 0.025, 0.60])
    bp.stats.plot(
        d["cluster_tvals"],
        kind="cluster",
        times=d["erp_times"],
        channels=d["cluster_chs"],
        sig_mask=sig_mask,
        statistic="t",
        ax=ax,
        cax=cax,
    )
    ax.set_title("Imagery vs. Rest paired t-raster (EEGBCI)", loc="left")
    plt.show()
