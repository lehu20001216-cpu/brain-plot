"""
Empirical cumulative distribution
=================================

Response times of 73 correct Face trials, and N170 amplitude across 39 participants.
"""

import mne
import numpy as np

import brainplot as bp

_, rts = bp.datasets.n170_trials()

bp.behavior.ecdf(rts * 1000, xlabel="Response time (ms)")

# %%
# Two conditions
# ----------------

df = bp.datasets.n170()
roi = ["PO7", "PO8", "P7", "P8"]
# Crop each average to the N170 window, then average the four channels and samples.
window = df.pop("evoked").apply(mne.Evoked.crop, tmin=0.11, tmax=0.15)
data = window.apply(mne.Evoked.get_data, picks=roi, units="uV")
df["n170_uv"] = data.map(np.mean)
two = df[df["condition"].isin(["Face", "Car"])]
bp.behavior.ecdf(two, x="n170_uv", hue="condition", xlabel="N170 (µV)")
