"""
Difference waves
================

One condition minus another, with the zero line as the reference.
"""

import mne
import numpy as np

import brainplot as bp

roi = ["PO7", "PO8", "P7", "P8"]
table = bp.datasets.n170()
gap = bp.difference(table, condition=("Face", "Car"))
times = gap.evoked[0].times

waves = gap.evoked.apply(mne.Evoked.get_data, picks=roi, units="uV")
diff = np.mean(waves.tolist(), axis=1)
bp.erp.difference({"Face − Car": diff.mean(axis=0)}, times=times)

# %%
# One row per person, with a 95 % interval and significant times
# ----------------------------------------------------------------
#
# Paired cluster permutation test across 39 people (1000 permutations,
# two-sided cluster-forming threshold at p < 0.05).

clusters = mne.stats.permutation_cluster_1samp_test(
    diff,
    n_permutations=1000,
    seed=0,
    out_type="mask",
    verbose=False,
)
bp.erp.difference(
    {"Face − Car": diff},
    times=times,
    ci=0.95,
    mask=clusters,
)

# %%
# Two differences
# -----------------

scrambled = bp.difference(table, condition=("Scrambled face", "Scrambled car"))
waves = scrambled.evoked.apply(mne.Evoked.get_data, picks=roi, units="uV")
scrambled_diff = np.mean(waves.tolist(), axis=1)
bp.erp.difference(
    {"Intact": diff, "Scrambled": scrambled_diff},
    times=times,
)
