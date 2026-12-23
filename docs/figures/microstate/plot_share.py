"""
Share of people in each microstate
==================================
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


table = bp.datasets.n170()
state_rows = {
    name: np.array(
        [states(ev) for ev in table.loc[table.condition == name, "evoked"]]
    )
    for name in ("Face", "Car")
}

bp.microstate.share(state_rows["Face"], times=state_times)

# %%
# Two conditions
# ----------------

bp.microstate.share(state_rows, times=state_times)
