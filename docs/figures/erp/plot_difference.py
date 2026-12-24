"""
Difference waves
================

One condition minus another, with the zero line as the reference.
"""

import numpy as np

import brainplot as bp

roi = ["PO7", "PO8", "P7", "P8"]
table = bp.datasets.n170()
gap = bp.difference(table, condition=("Face", "Car"))
times = gap.evoked[0].times


def rows(evokeds):
    """One row per person: the mean of the channels, in µV."""
    return np.array(
        [ev.get_data(picks=roi).mean(axis=0) * 1e6 for ev in evokeds]
    )


bp.erp.difference({"Face − Car": rows(gap.evoked).mean(axis=0)}, times=times)

# %%
# One row per person, with a 95 % interval and significant times
# ----------------------------------------------------------------
#
# Paired cluster permutation test across 39 people (1000 permutations,
# two-sided cluster-forming threshold at p < 0.05).

from mne.stats import permutation_cluster_1samp_test
from scipy.stats import t as student_t

diff = rows(gap.evoked)
threshold = float(student_t.ppf(1 - 0.05 / 2, df=len(diff) - 1))
clusters = permutation_cluster_1samp_test(
    diff,
    n_permutations=1000,
    threshold=threshold,
    seed=0,
    out_type="mask",
    verbose=False,
)
bp.erp.difference(
    {"Face − Car": diff},
    times=times,
    ci=0.95,
    mask=clusters,
    alpha=0.05,
)

# %%
# Two differences
# -----------------

scrambled = bp.difference(table, condition=("Scrambled face", "Scrambled car"))
bp.erp.difference(
    {"Intact": rows(gap.evoked), "Scrambled": rows(scrambled.evoked)},
    times=times,
)
