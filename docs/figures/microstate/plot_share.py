"""
Share of people in each microstate
==================================
"""

import mne
import numpy as np

import brainplot as bp

ms = bp.datasets.n170_microstates()
templates, info, state_times = ms["face"][4], ms["info"], ms["times"]
state_names = np.array(["S1", "S2", "S3", "S4"])

table = bp.datasets.n170().set_index("condition")
evokeds = table.loc[["Face", "Car"], "evoked"]
# Fit the same four templates to each recording separately.
window = evokeds.apply(mne.Evoked.crop, tmin=0.0, tmax=0.6)
data = window.apply(mne.Evoked.get_data, units="uV")
numbers = data.apply(
    bp.microstate.segment,
    centers=templates,
    sfreq=info["sfreq"],
    min_ms=30,
    sensitive=True,
)
states = numbers.map(state_names.take)
face = np.array(states["Face"].tolist())
car = np.array(states["Car"].tolist())

bp.microstate.share(face, times=state_times)

# %%
# Two conditions
# ----------------

bp.microstate.share({"Face": face, "Car": car}, times=state_times)
