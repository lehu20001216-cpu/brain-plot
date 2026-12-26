"""
Effects with their intervals
============================

Paired Face minus Car difference (µV) and 95 % CI across 39 people in the
110-150 ms window.
"""

import numpy as np
import pandas as pd
from scipy import stats

import brainplot as bp

table = bp.datasets.n170()
gap = bp.difference(table, condition=("Face", "Car"))
channels = ["PO7", "PO8", "P7", "P8", "O1", "O2", "Oz", "Pz"]
amps = gap.evoked.apply(
    bp.compute.extract_window_amplitude,
    times=None,
    window=(0.11, 0.15),
    ch_names=channels,
)
values = np.array(amps.tolist()) * 1e6
interval = stats.ttest_1samp(values, 0).confidence_interval()
effect = values.mean(axis=0)
df = pd.DataFrame(
    {"label": channels, "effect": effect, "ci": interval.high - effect}
)
bp.stats.forest(df, xlabel="Face minus Car (µV)")
