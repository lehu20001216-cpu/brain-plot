"""
Circular connectivity graph
===========================

Strongest across-subject correlations of mean N170 amplitude (110-150 ms) for
faces across 39 people.
"""

import numpy as np
import pandas as pd

import brainplot as bp

table = bp.datasets.n170()
face = table.loc[table.condition == "Face", "evoked"]
amps = face.apply(
    bp.compute.extract_window_amplitude, times=None, window=(0.11, 0.15)
)
corr = np.corrcoef(amps.tolist(), rowvar=False)
np.fill_diagonal(corr, 0.0)

disp = bp.stats.connectogram(
    corr, labels=face.iloc[0].ch_names, n_lines=30, vlim=(-1.0, 1.0)
)
disp.fig.axes[-1].yaxis.label.set_text("r")
disp

# %%
# Grouped by hemisphere
# -----------------------

# Keep the electrodes in recording order within each group.
names = pd.Index(face.iloc[0].ch_names)
groups = {
    "Left": names[names.str.endswith(("1", "3", "5", "7"))].tolist(),
    "Midline": names[names.str.endswith("z")].tolist(),
    "Right": names[names.str.endswith(("2", "4", "6", "8"))].tolist(),
}
disp = bp.stats.connectogram(
    corr,
    labels=names.tolist(),
    n_lines=30,
    node_groups=groups,
    vlim=(-1.0, 1.0),
)
disp.fig.axes[-1].yaxis.label.set_text("r")
disp
