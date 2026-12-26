"""
Global field power by microstate
================================
"""

import numpy as np

import brainplot as bp

ms = bp.datasets.n170_microstates()
templates, info = ms["face"][4], ms["info"]
evokeds = bp.datasets.n170_average()
faces = evokeds["Face"]
two = {"Face": faces, "Car": evokeds["Car"]}

bp.microstate.gfp(faces)

# %%
# Coloured by state
# -------------------

inside = faces.copy().crop(0.0, 0.6)
x = inside.data * 1e6
idx = bp.microstate.segment(
    x, templates, info["sfreq"], min_ms=30.0, sensitive=True
)
labels = np.array(["S1", "S2", "S3", "S4"])[idx]
bp.microstate.gfp(inside, labels=labels)

# %%
# With the variance the states explain
# --------------------------------------

x_c = x - x.mean(axis=0, keepdims=True)
t_unit = templates / np.linalg.norm(templates, axis=1, keepdims=True)
# Project each scalp map onto the template assigned to that sample.
projection = np.sum(x_c.T * t_unit[idx], axis=1)
gev = np.sum(projection**2) / np.sum(x_c**2)
bp.microstate.gfp(inside, labels=labels, gev=gev)

# %%
# Two conditions
# ----------------

bp.microstate.gfp(two)
