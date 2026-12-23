"""
Quantile difference
===================

Difference between Face and Car (and Scrambled face and Scrambled car) across amplitude percentiles (0 to 0.6 s, PO7/PO8/P7/P8, 39 participants).
"""

import numpy as np

import brainplot as bp

table = bp.datasets.n170()
roi = ["PO7", "PO8", "P7", "P8"]
percentiles = np.linspace(10, 90, 9)


def subject_quantiles(condition):
    rows = []
    for ev in table.loc[table.condition == condition, "evoked"]:
        sig = ev.copy().crop(0.0, 0.6).get_data(picks=roi).mean(axis=0) * 1e6
        rows.append(np.percentile(sig, percentiles))
    return np.array(rows)


intact_diff = subject_quantiles("Face") - subject_quantiles("Car")
scrambled_diff = subject_quantiles("Scrambled face") - subject_quantiles(
    "Scrambled car"
)

bp.behavior.quantiles(
    {"Intact": intact_diff, "Scrambled": scrambled_diff},
    times=percentiles,
    ci=0.95,
    ylabel="Face − Car (µV)",
)
