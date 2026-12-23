"""
TANOVA with field power and maps
================================
"""

import numpy as np
from demo import average, cars, faces, times, two

import brainplot as bp


def dissimilarity(a, b):
    a, b = (x.data - x.data.mean(axis=0) for x in (a, b))
    return np.sqrt(((a / a.std(axis=0) - b / b.std(axis=0)) ** 2).mean(axis=0))


bp.microstate.tanova_gfp_topomap(
    two,
    {"Face − Car": dissimilarity(faces, cars)},
    windows=[(0.08, 0.12, "P1"), (0.13, 0.20, "N170"), (0.25, 0.35, "P2")],
    sig_mask=(times > 0.1) & (times < 0.2),
)

# %%
# Four conditions
# -----------------

bp.microstate.tanova_gfp_topomap(
    average,
    {"Face − Car": dissimilarity(faces, cars)},
    windows=[(0.08, 0.12, "P1"), (0.13, 0.20, "N170")],
)
