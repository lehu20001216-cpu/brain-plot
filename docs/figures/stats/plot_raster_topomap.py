"""
Statistic raster with scalp map
===============================

Paired Face minus Car t-values across 39 people (FDR-corrected, q < 0.05) and
the mean scalp map of the N170 window (110-150 ms).
"""

import mne

import brainplot as bp

table = bp.datasets.n170()
gap = bp.difference(table, condition=("Face", "Car"))
first = gap.evoked.iloc[0]
waves = gap.evoked.map(mne.Evoked.get_data)
stat = bp.compute.compute_paired_or_onesample_stats(waves.tolist())

bp.stats.raster_topomap(
    stat["tvals"],
    times=first.times,
    info=first.info,
    mask=stat["sig_mask"],
    windows=(0.11, 0.15),
)
