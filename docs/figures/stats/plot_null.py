"""
Permutation null distribution
=============================

Largest absolute mean difference under 500 sign flips (39 people, Face
minus Car in the 110-150 ms window at PO7/PO8/P7/P8).
"""

import numpy as np

import brainplot as bp

table = bp.datasets.n170()
face = list(table.evoked[table.condition == "Face"])
car = list(table.evoked[table.condition == "Car"])
roi = ["PO7", "PO8", "P7", "P8"]
idx = [face[0].ch_names.index(ch) for ch in roi]
win = (face[0].times >= 0.11) & (face[0].times <= 0.15)
diff = np.array(
    [
        (f.data[idx][:, win] - c.data[idx][:, win]).mean()
        for f, c in zip(face, car)
    ]
)

rng = np.random.default_rng(0)
null = np.array(
    [
        np.abs((diff * rng.choice([-1.0, 1.0], size=len(diff))).mean()) * 1e6
        for _ in range(500)
    ]
)
observed = float(np.abs(diff.mean()) * 1e6)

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
