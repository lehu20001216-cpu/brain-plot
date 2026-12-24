"""
Connectivity matrix
===================

Across-subject Pearson correlation of mean N170 amplitude (110-150 ms) between
pairs of electrodes for faces (39 people).
"""

import numpy as np

import brainplot as bp

table = bp.datasets.n170()
face = list(table.evoked[table.condition == "Face"])
win = (face[0].times >= 0.11) & (face[0].times <= 0.15)
amps = np.array([ev.data[:, win].mean(axis=1) for ev in face])
corr = np.corrcoef(amps, rowvar=False)
np.fill_diagonal(corr, 0.0)

disp = bp.stats.connectivity(corr, labels=face[0].ch_names, vlim=(-1.0, 1.0))
disp.fig.axes[-1].yaxis.label.set_text("r")
disp

# %%
# Thresholded strongest correlations
# ------------------------------------

disp = bp.stats.connectivity(
    corr,
    labels=face[0].ch_names,
    threshold=0.6,
    vlim=(-1.0, 1.0),
)
disp.fig.axes[-1].yaxis.label.set_text("r")
disp
