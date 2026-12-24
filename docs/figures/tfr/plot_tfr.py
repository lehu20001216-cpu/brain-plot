"""
Time-frequency maps
===================

Morlet power and inter-trial coherence computed from the 73 Face epochs of one ERP CORE N170 participant (low-pass filtered at 20 Hz).
"""

import numpy as np

import brainplot as bp

trials, _ = bp.datasets.n170_trials()
freqs = np.arange(4, 21, 1.0)
power, itc = trials.compute_tfr(
    "morlet",
    freqs=freqs,
    n_cycles=freqs / 2.0,
    return_itc=True,
    average=True,
    verbose="ERROR",
)

bp.tfr.tfr(
    power.copy().pick(["PO7", "PO8", "P7", "P8"]),
    baseline=(-0.2, 0.0),
    mode="logratio",
    combine="mean",
)

# %%
# Inter-trial coherence
# -----------------------

bp.tfr.tfr(
    itc.copy().pick(["PO7", "PO8", "P7", "P8"]), measure="itc", combine="mean"
)

# %%
# Every electrode at its place on the head
# -------------------------------------------

bp.tfr.tfr(power, baseline=(-0.2, 0.0), mode="logratio", by="electrode")
