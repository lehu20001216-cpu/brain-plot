"""
Statistic raster with scalp map
===============================

Paired Face minus Car t-values across 39 people (FDR-corrected, q < 0.05) and
the mean scalp map of the N170 window (110-150 ms).
"""

import numpy as np

import brainplot as bp

table = bp.datasets.n170()
face = list(table.evoked[table.condition == "Face"])
car = list(table.evoked[table.condition == "Car"])
x_face = np.stack([ev.data for ev in face], axis=0)
x_car = np.stack([ev.data for ev in car], axis=0)
stat = bp.compute.compute_paired_or_onesample_stats(
    x_face, x_car, method="fdr", alpha=0.05
)

bp.stats.raster_topomap(
    stat["tvals"],
    times=face[0].times,
    info=face[0].info,
    mask=stat["sig_mask"],
    windows=(0.11, 0.15),
)
