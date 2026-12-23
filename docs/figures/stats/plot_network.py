"""
Connections on the head
=======================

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

bp.stats.network(corr, face[0].info, n_edges=25, quantity="r")
