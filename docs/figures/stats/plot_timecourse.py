"""
Any measure over time
=====================

Mean Face minus Car difference across 39 people at PO7/PO8/P7/P8, with a
95 % interval.
"""

import mne
import numpy as np

import brainplot as bp

table = bp.datasets.n170()
roi = ["PO7", "PO8", "P7", "P8"]
intact = bp.difference(table, condition=("Face", "Car"))
scrambled = bp.difference(table, condition=("Scrambled face", "Scrambled car"))
times = intact.evoked.iloc[0].times
waves = intact.evoked.apply(mne.Evoked.get_data, picks=roi, units="uV")
diff_intact = np.mean(waves.tolist(), axis=1)
waves = scrambled.evoked.apply(mne.Evoked.get_data, picks=roi, units="uV")
diff_scr = np.mean(waves.tolist(), axis=1)

bp.stats.timecourse(
    {"Intact": diff_intact, "Scrambled": diff_scr},
    times=times,
    ci=0.95,
    ylabel="Face minus Car (µV)",
)

# %%
# Significant intervals marked
# ------------------------------
#
# Paired t-test against zero at each sample (FDR-corrected across time, q < 0.05).

res = bp.compute.compute_paired_or_onesample_stats(diff_intact)
bp.stats.timecourse(
    {"Face minus Car": diff_intact},
    times=times,
    ci=0.95,
    mask=res["sig_mask"],
    mask_window=(0.11, 0.15),
    mask_title="N170",
    ylabel="Difference (µV)",
)
