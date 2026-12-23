"""
TANOVA
======
"""

import numpy as np
from demo import average, cars, faces, times

import brainplot as bp


def dissimilarity(a, b):
    a, b = (x.data - x.data.mean(axis=0) for x in (a, b))
    return np.sqrt(((a / a.std(axis=0) - b / b.std(axis=0)) ** 2).mean(axis=0))


late = times > 0
bp.microstate.tanova(
    {"Face − Car": dissimilarity(faces, cars)[late]}, times=times[late]
)

# %%
# Significant times
# -------------------

bp.microstate.tanova(
    {"Face − Car": dissimilarity(faces, cars)[late]},
    times=times[late],
    sig_mask=(times[late] > 0.1) & (times[late] < 0.2),
)

# %%
# Two comparisons
# -----------------

bp.microstate.tanova(
    {
        "Intact": dissimilarity(faces, cars)[late],
        "Scrambled": dissimilarity(
            average["Scrambled face"], average["Scrambled car"]
        )[late],
    },
    times=times[late],
)
