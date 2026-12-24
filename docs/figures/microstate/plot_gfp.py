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
idx = np.asarray(
    bp.microstate.segment(
        x, templates, info["sfreq"], min_ms=30.0, sensitive=True
    ),
    dtype=int,
)
labels = np.array(["S1", "S2", "S3", "S4"])[idx]
bp.microstate.gfp(inside, labels=labels)

# %%
# With the variance the states explain
# --------------------------------------

x_c = x - x.mean(axis=0, keepdims=True)
t_unit = templates / np.linalg.norm(templates, axis=1, keepdims=True)
x_norm = np.linalg.norm(x_c, axis=0)
corr = np.array(
    [
        x_c[:, i] @ t_unit[idx[i]] / max(x_norm[i], 1e-30)
        for i in range(x_c.shape[1])
    ]
)
gev = float(np.sum((x_norm * corr) ** 2) / np.sum(x_norm**2))
bp.microstate.gfp(inside, labels=labels, gev=gev)

# %%
# Two conditions
# ----------------

bp.microstate.gfp(two)
