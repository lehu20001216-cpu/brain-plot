"""
Transitions between microstates
===============================
"""

import mne
import numpy as np

import brainplot as bp

ms = bp.datasets.n170_microstates()
templates, info = ms["face"][4], ms["info"]
state_names = np.array(["S1", "S2", "S3", "S4"])

table = bp.datasets.n170().set_index("condition")
evokeds = table.loc[["Face", "Car"], "evoked"]
averages = bp.datasets.n170_average()
evokeds.loc["Face average"] = averages["Face"]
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

bp.microstate.transitions(states["Face average"])

# %%
# Two conditions, all people
# ----------------------------

# Keep one row per person so no transition crosses a recording boundary.
face = np.stack(states["Face"].tolist())
car = np.stack(states["Car"].tolist())
bp.microstate.transitions({"Face": face, "Car": car})
