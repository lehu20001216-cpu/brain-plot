"""
Quantile difference
===================

Difference between Face and Car (and Scrambled face and Scrambled car) across amplitude percentiles (0 to 0.6 s, PO7/PO8/P7/P8, 39 participants).
"""

import mne
import numpy as np

import brainplot as bp

table = bp.datasets.n170()
roi = ["PO7", "PO8", "P7", "P8"]
percentiles = np.linspace(10, 90, 9)

# Compute each person's percentiles before subtracting conditions.
window = table.evoked.apply(mne.Evoked.crop, tmin=0.0, tmax=0.6)
data = window.apply(mne.Evoked.get_data, picks=roi, units="uV")
waves = np.mean(data.tolist(), axis=1)
table["percentiles"] = list(np.percentile(waves, percentiles, axis=1).T)
paired = table.pivot(index="subject", columns="condition", values="percentiles")
intact_diff = paired["Face"] - paired["Car"]
scrambled_diff = paired["Scrambled face"] - paired["Scrambled car"]

bp.behavior.quantiles(
    {"Intact": intact_diff.tolist(), "Scrambled": scrambled_diff.tolist()},
    times=percentiles,
    ci=0.95,
    ylabel="Face − Car (µV)",
)
