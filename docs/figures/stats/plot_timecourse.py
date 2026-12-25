"""
Any measure over time
=====================

Mean Face minus Car difference across 39 people at PO7/PO8/P7/P8, with a
95 % interval.
"""

import numpy as np

import brainplot as bp

table = bp.datasets.n170()
face = list(table.evoked[table.condition == "Face"])
car = list(table.evoked[table.condition == "Car"])
times = face[0].times
roi = ["PO7", "PO8", "P7", "P8"]
idx = [face[0].ch_names.index(ch) for ch in roi]

diff_intact = (
    np.array([(f.data[idx] - c.data[idx]).mean(0) for f, c in zip(face, car)])
    * 1e6
)
sface = list(table.evoked[table.condition == "Scrambled face"])
scar = list(table.evoked[table.condition == "Scrambled car"])
diff_scr = (
    np.array([(f.data[idx] - c.data[idx]).mean(0) for f, c in zip(sface, scar)])
    * 1e6
)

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

res = bp.compute.compute_paired_or_onesample_stats(
    diff_intact, method="fdr", alpha=0.05
)
bp.stats.timecourse(
    {"Face minus Car": diff_intact},
    times=times,
    ci=0.95,
    mask=res["sig_mask"],
    mask_window=(0.11, 0.15),
    mask_title="N170",
    ylabel="Difference (µV)",
)
