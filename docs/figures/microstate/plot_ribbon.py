"""
Sequence of microstates
=======================
"""

import numpy as np

import brainplot as bp

ms = bp.datasets.n170_microstates()
templates, info, state_times = ms["face"][4], ms["info"], ms["times"]
state_names = np.array(["S1", "S2", "S3", "S4"])


def states(evoked):
    x = evoked.copy().crop(0.0, 0.6).data * 1e6
    number = bp.microstate.segment(
        x, templates, info["sfreq"], min_ms=30.0, sensitive=True
    )
    return state_names[np.asarray(number, dtype=int)]


evokeds = bp.datasets.n170_average()
bp.microstate.ribbon(states(evokeds["Face"]), times=state_times)

# %%
# Two conditions
# ----------------

bp.microstate.ribbon(
    {name: states(evokeds[name]) for name in ("Face", "Car")},
    times=state_times,
)

# %%
# One row per person
# --------------------

table = bp.datasets.n170()
face_rows = np.array(
    [states(ev) for ev in table.loc[table.condition == "Face", "evoked"]]
)
bp.microstate.ribbon(face_rows, times=state_times, by="subject")
