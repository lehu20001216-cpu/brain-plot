"""
Table of effects
================

Mean Face minus Car amplitude (µV) across 39 people in four time windows.
"""

import numpy as np
import pandas as pd

import brainplot as bp

table = bp.datasets.n170()
face = list(table.evoked[table.condition == "Face"])
car = list(table.evoked[table.condition == "Car"])
times = face[0].times
ch_names = face[0].ch_names
rois = ["PO7", "PO8", "P7", "P8", "O1", "O2"]
windows = {
    "P1": (0.08, 0.12),
    "N170": (0.11, 0.15),
    "P2": (0.20, 0.28),
    "Late": (0.40, 0.55),
}

means = pd.DataFrame(index=rois, columns=list(windows), dtype=float)
pvals = np.ones((len(rois), len(windows)))
for r_i, ch in enumerate(rois):
    ci = ch_names.index(ch)
    for c_i, (wname, (t0, t1)) in enumerate(windows.items()):
        sel = (times >= t0) & (times <= t1)
        d = (
            np.array(
                [
                    (f.data[ci, sel] - c.data[ci, sel]).mean()
                    for f, c in zip(face, car)
                ]
            )
            * 1e6
        )
        means.loc[ch, wname] = d.mean()
        res = bp.compute.compute_paired_or_onesample_stats(d, method="none")
        pvals[r_i, c_i] = float(res["pvals"])

bp.stats.heatmap(means, quantity="µV")

# %%
# Significant cells framed
# --------------------------
#
# Bonferroni-corrected across the 24 channel-by-window cells (alpha = 0.05).

p_corr = np.clip(pvals * pvals.size, 0.0, 1.0)
bp.stats.heatmap(means, mask=p_corr < 0.05, alpha=0.05, quantity="µV")
