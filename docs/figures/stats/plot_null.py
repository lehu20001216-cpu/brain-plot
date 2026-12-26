"""
Permutation null distribution
=============================

Largest absolute mean difference under 500 sign flips (39 people, Face
minus Car in the 110-150 ms window at PO7/PO8/P7/P8).
"""

import numpy as np

import brainplot as bp

table = bp.datasets.n170()
gap = bp.difference(table, condition=("Face", "Car"))
roi = ["PO7", "PO8", "P7", "P8"]
amps = gap.evoked.apply(
    bp.compute.extract_window_amplitude,
    times=None,
    window=(0.11, 0.15),
    ch_names=roi,
)
diff = amps.map(np.mean).to_numpy() * 1e6
rng = np.random.default_rng(0)
signs = rng.choice([-1, 1], size=(500, len(diff)))
null = np.abs((signs * diff).mean(axis=1))
observed = abs(diff.mean())

bp.stats.null(
    null, observed=observed, xlabel="Absolute Face minus Car difference (µV)"
)

# %%
# Stricter threshold
# --------------------

bp.stats.null(
    null,
    observed=observed,
    alpha=0.01,
    xlabel="Absolute Face minus Car difference (µV)",
)
