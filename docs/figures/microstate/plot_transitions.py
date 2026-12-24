"""
Transitions between microstates
===============================
"""

import numpy as np

import brainplot as bp

ms = bp.datasets.n170_microstates()
templates, info = ms["face"][4], ms["info"]
state_names = np.array(["S1", "S2", "S3", "S4"])


def states(evoked):
    x = evoked.copy().crop(0.0, 0.6).data * 1e6
    number = bp.microstate.segment(
        x, templates, info["sfreq"], min_ms=30.0, sensitive=True
    )
    return state_names[np.asarray(number, dtype=int)]


evokeds = bp.datasets.n170_average()
bp.microstate.transitions(states(evokeds["Face"]))

# %%
# Two conditions, all people
# ----------------------------

table = bp.datasets.n170()
state_rows = {
    name: np.array(
        [states(ev) for ev in table.loc[table.condition == name, "evoked"]]
    )
    for name in ("Face", "Car")
}
bp.microstate.transitions(
    {name: rows.ravel() for name, rows in state_rows.items()}
)
