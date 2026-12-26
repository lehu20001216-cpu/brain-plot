"""
Connections on the head
=======================

Strongest across-subject correlations of mean N170 amplitude (110-150 ms) for
faces across 39 people.
"""

import numpy as np

import brainplot as bp

table = bp.datasets.n170()
face = table.loc[table.condition == "Face", "evoked"]
amps = face.apply(
    bp.compute.extract_window_amplitude, times=None, window=(0.11, 0.15)
)
corr = np.corrcoef(amps.tolist(), rowvar=False)
np.fill_diagonal(corr, 0.0)

bp.stats.network(corr, face.iloc[0].info, n_edges=25, quantity="r")
