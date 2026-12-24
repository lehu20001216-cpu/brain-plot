"""
Circular connectivity graph
===========================

Strongest across-subject correlations of mean N170 amplitude (110-150 ms) for
faces across 39 people.
"""

import numpy as np

import brainplot as bp

table = bp.datasets.n170()
face = list(table.evoked[table.condition == "Face"])
win = (face[0].times >= 0.11) & (face[0].times <= 0.15)
amps = np.array([ev.data[:, win].mean(axis=1) for ev in face])
corr = np.corrcoef(amps, rowvar=False)
np.fill_diagonal(corr, 0.0)

disp = bp.stats.connectogram(
    corr, labels=face[0].ch_names, n_lines=30, vlim=(-1.0, 1.0)
)
disp.fig.axes[-1].yaxis.label.set_text("r")
disp

# %%
# Grouped by hemisphere
# -----------------------

names = face[0].ch_names
groups = {
    "Left": [ch for ch in names if ch.endswith(("1", "3", "5", "7"))],
    "Midline": [ch for ch in names if ch.endswith("z")],
    "Right": [ch for ch in names if ch.endswith(("2", "4", "6", "8"))],
}
disp = bp.stats.connectogram(
    corr,
    labels=names,
    n_lines=30,
    node_groups=groups,
    bundling=0.7,
    vlim=(-1.0, 1.0),
)
disp.fig.axes[-1].yaxis.label.set_text("r")
disp
