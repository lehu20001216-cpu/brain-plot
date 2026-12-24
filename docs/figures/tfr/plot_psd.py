"""
Power spectrum
==============

Power spectral density computed from the 73 Face epochs of one participant, and from the 39 participants' Face and Car averages.
"""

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
by_cond = {}
for name in ("Face", "Car"):
    curves = []
    for ev in table.loc[table.condition == name, "evoked"]:
        f, p = welch(
            ev.get_data(picks=roi).mean(axis=0) * 1e6, fs=sfreq, nperseg=128
        )
        curves.append(p)
    by_cond[name] = np.array(curves)

mask = (f >= 1) & (f <= 20)
bp.tfr.psd(
    {k: v[:, mask] for k, v in by_cond.items()},
    freqs=f[mask],
    ci=0.95,
    unit="dB re 1 µV²/Hz",
)
