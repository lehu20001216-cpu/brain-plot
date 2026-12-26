"""
Bar plot
========

Mean N170 amplitude (110 to 150 ms, PO7/PO8/P7/P8) with 95 % intervals across 39 ERP CORE participants.
"""

import mne
import numpy as np

import brainplot as bp

df = bp.datasets.n170()
roi = ["PO7", "PO8", "P7", "P8"]
# Crop each average to the N170 window, then average the four channels and samples.
window = df.pop("evoked").apply(mne.Evoked.crop, tmin=0.11, tmax=0.15)
data = window.apply(mne.Evoked.get_data, picks=roi, units="uV")
df["n170_uv"] = data.map(np.mean)

bp.behavior.bar(df, x="condition", y="n170_uv", ylabel="N170 (µV)")
