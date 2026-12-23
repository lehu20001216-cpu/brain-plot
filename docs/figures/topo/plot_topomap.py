"""
Scalp maps
==========

One map, a row over time, a condition by component table, frequency bands, or a mean with its standard error.
"""

import brainplot as bp

evokeds = bp.datasets.n170_average()
faces = evokeds["Face"]

bp.topo.topomap(faces, times=0.13)

# %%
# A row over time
# -----------------

bp.topo.topomap(faces, times=[0.08, 0.13, 0.25, 0.35, 0.45])

# %%
# Conditions and components
# ---------------------------

bp.topo.topomap(
    {"Face": evokeds["Face"], "Car": evokeds["Car"]},
    components=[("P1", 0.08, 0.12), ("N170", 0.11, 0.15), ("P2", 0.20, 0.28)],
)

# %%
# Frequency bands
# -----------------

trials, _ = bp.datasets.n170_trials()
spectrum = trials.compute_psd(fmin=1, fmax=20, verbose="ERROR")
bp.topo.topomap(
    spectrum,
    bands={"Delta": (1, 4), "Theta": (4, 8), "Alpha": (8, 13)},
    db=True,
)

# %%
# Mean and standard error across 39 people
# ------------------------------------------

table = bp.datasets.n170()
face_people = list(table.loc[table.condition == "Face", "evoked"])
bp.topo.topomap(face_people, times=(0.11, 0.15), error="se")
