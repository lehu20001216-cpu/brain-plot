"""
TANOVA
======

Paired within-subject single-sample sign-flip permutation test of global map dissimilarity across 39 participants (2000 permutations; uncorrected p < 0.05). Plots start at 0 ms because baseline amplitude is small and dissimilarity is unstable before stimulus onset.
"""

import brainplot as bp

ms = bp.datasets.n170_microstates()
tn = ms["tanova"]
times = tn["times"]
late = times > 0

bp.microstate.tanova(
    {"Face − Car": tn["face_car"][late]},
    times=times[late],
)

# %%
# Significant times (p < 0.05, uncorrected)
# -------------------------------------------

bp.microstate.tanova(
    {"Face − Car": tn["face_car"][late]},
    times=times[late],
    mask=tn["face_car_p"][late] < 0.05,
)

# %%
# Two comparisons
# -----------------

bp.microstate.tanova(
    {
        "Intact": tn["face_car"][late],
        "Scrambled": tn["scrambled"][late],
    },
    times=times[late],
)
