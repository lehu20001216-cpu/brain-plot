"""
TANOVA with field power and maps
================================

Paired within-subject permutation test of global map dissimilarity across 39 participants (2000 sign-flip permutations; mask shows p < 0.05, uncorrected).
"""

import brainplot as bp

ms = bp.datasets.n170_microstates()
tn = ms["tanova"]
evokeds = bp.datasets.n170_average()
two = {"Face": evokeds["Face"], "Car": evokeds["Car"]}

bp.microstate.tanova_gfp_topomap(
    {"Face − Car": tn["face_car"]},
    two,
    windows=[(0.08, 0.12, "P1"), (0.11, 0.15, "N170"), (0.20, 0.28, "P2")],
    mask=tn["face_car_p"] < 0.05,
)

# %%
# Four conditions
# -----------------

bp.microstate.tanova_gfp_topomap(
    {"Face − Car": tn["face_car"]},
    evokeds,
    windows=[(0.08, 0.12, "P1"), (0.11, 0.15, "N170")],
)
