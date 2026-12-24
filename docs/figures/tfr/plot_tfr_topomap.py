"""
Time-frequency map with scalp maps
==================================

Morlet power from the 73 Face epochs of one participant, with scalp maps at chosen times and frequencies.
"""

import numpy as np

import brainplot as bp

trials, _ = bp.datasets.n170_trials()
freqs = np.arange(4, 21, 1.0)
power = trials.compute_tfr(
    "morlet",
    freqs=freqs,
    n_cycles=freqs / 2.0,
    average=True,
    verbose="ERROR",
)

bp.tfr.tfr_topomap(
    power,
    baseline=(-0.2, 0.0),
    mode="logratio",
    timefreqs=[(0.13, 6), (0.13, 10), (0.25, 8)],
)
