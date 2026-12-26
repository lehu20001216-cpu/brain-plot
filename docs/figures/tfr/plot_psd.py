"""
Power spectrum
==============

Power spectral density computed from the 73 Face epochs of one participant, and from the 39 participants' Face and Car averages.
"""

import mne
import numpy as np
from scipy.signal import welch

import brainplot as bp

trials, _ = bp.datasets.n170_trials()
spectrum = trials.compute_psd(fmin=1, fmax=20, verbose="ERROR")

bp.tfr.psd(spectrum)

# %%
# With 1/f fit
# --------------

bp.tfr.psd(spectrum, aperiodic=True)

# %%
# Two conditions across 39 people
# ---------------------------------

table = bp.datasets.n170()
roi = ["PO7", "PO8", "P7", "P8"]
sfreq = table.evoked.iloc[0].info["sfreq"]
data = table.evoked.apply(mne.Evoked.get_data, picks=roi, units="uV")
waves = np.mean(data.tolist(), axis=1)
f, power = welch(waves, fs=sfreq, nperseg=128)
mask = (f >= 1) & (f <= 20)
power = power[:, mask]
bp.tfr.psd(
    {
        "Face": power[table.condition == "Face"],
        "Car": power[table.condition == "Car"],
    },
    freqs=f[mask],
    ci=0.95,
    unit="µV²/Hz",
)
