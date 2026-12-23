"""
Waveform with time-frequency map
================================

The Face average waveform paired with Morlet power from the 73 Face epochs of one participant.
"""

import numpy as np

import brainplot as bp

trials, _ = bp.datasets.n170_trials()
evoked = trials.average()
freqs = np.arange(4, 21, 1.0)
power = trials.compute_tfr(
    "morlet",
    freqs=freqs,
    n_cycles=freqs / 2.0,
    average=True,
    verbose="ERROR",
)
roi = ["PO7", "PO8", "P7", "P8"]

bp.tfr.waveform_tfr(
    evoked.copy().pick(roi),
    power.copy().pick(roi),
    picks=roi,
    baseline=(-0.2, 0.0),
    mode="logratio",
)
