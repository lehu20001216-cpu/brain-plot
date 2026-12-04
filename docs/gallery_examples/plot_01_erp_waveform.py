"""
Compare ERP conditions with a confidence band
=============================================

Each Evoked represents one independent observation. The curves are ROI means
across selected channels, then equally weighted means across observations.
The shaded regions are pointwise 95% Student t intervals, not a significance test.
"""

import matplotlib.pyplot as plt
import mne
import numpy as np

import brainplot as bp

times = np.linspace(-0.2, 0.6, 201)  # seconds
info = mne.create_info(["CPz", "Pz"], sfreq=250, ch_types="eeg")
conditions = {}
for condition, height in [("Standard", 2.2), ("Target", 4.7)]:
    group = []
    for offset in [-0.8, -0.3, 0.1, 0.4, 0.7]:
        peak = (height + offset) * np.exp(-0.5 * ((times - 0.32 - 0.02 * offset) / 0.065) ** 2)
        trough = 1.4 * np.exp(-0.5 * ((times - 0.13) / 0.035) ** 2)
        trace = peak - trough
        volts = np.vstack([trace, 1.12 * trace]) * 1e-6
        group.append(mne.EvokedArray(volts, info, tmin=times[0], verbose=False))
    conditions[condition] = group

fig, ax = plt.subplots(figsize=(6.3, 2.8), layout="constrained")
bp.plot_erp_waveform(
    conditions, picks=["CPz", "Pz"], band="ci95",
    windows=[(0.25, 0.4, "P3")], ax=ax,
)
ax.set_title("Synthetic ERP condition comparison", loc="left")
plt.show()
