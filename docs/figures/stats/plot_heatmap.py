"""
Table of effects
================

Mean Face minus Car amplitude (µV) across 39 people in four time windows.
"""

import mne
import numpy as np
import pandas as pd

import brainplot as bp

table = bp.datasets.n170()
gap = bp.difference(table, condition=("Face", "Car"))
rois = ["PO7", "PO8", "P7", "P8", "O1", "O2"]
windows = {
    "P1": (0.08, 0.12),
    "N170": (0.11, 0.15),
    "P2": (0.20, 0.28),
    "Late": (0.40, 0.55),
}

# Each window gives one amplitude per person and electrode.
waves = gap.evoked.apply(mne.Evoked.get_data, picks=rois, units="uV")
data = np.array(waves.tolist())
times = gap.evoked.iloc[0].times
amps = []
for window in windows.values():
    amps.append(bp.compute.extract_window_amplitude(data, times, window))
values = np.moveaxis(amps, 0, -1)
means = pd.DataFrame(values.mean(axis=0), index=rois, columns=windows)

bp.stats.heatmap(means, quantity="µV")

# %%
# Significant cells framed
# --------------------------
#
# Bonferroni-corrected across the 24 channel-by-window cells (alpha = 0.05).

result = bp.compute.compute_paired_or_onesample_stats(
    values, method="bonferroni"
)
bp.stats.heatmap(means, mask=result["sig_mask"], quantity="µV")
