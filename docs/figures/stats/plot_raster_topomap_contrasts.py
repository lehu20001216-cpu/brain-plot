"""
Multi-contrast cluster layout (columns)
=======================================

Side-by-side Left / Midline / Right statistic rasters above 8-bin scalp maps
for three contrasts from ERP CORE N170 (spatio-temporal cluster permutation).
"""

import mne
import numpy as np

import brainplot as bp

table = bp.datasets.n170()
face = list(table.evoked[table.condition == "Face"])
car = list(table.evoked[table.condition == "Car"])
scrambled = list(table.evoked[table.condition == "Scrambled face"])

info = face[0].info
times = face[0].times
adjacency, _ = mne.channels.find_ch_adjacency(info, ch_type="eeg")

x_face = np.stack([ev.data for ev in face], axis=0).transpose(0, 2, 1)
x_car = np.stack([ev.data for ev in car], axis=0).transpose(0, 2, 1)
x_scr = np.stack([ev.data for ev in scrambled], axis=0).transpose(0, 2, 1)

res_fc = mne.stats.spatio_temporal_cluster_1samp_test(
    x_face - x_car,
    adjacency=adjacency,
    n_permutations=200,
    seed=0,
    out_type="mask",
    verbose=False,
)
res_fs = mne.stats.spatio_temporal_cluster_1samp_test(
    x_face - x_scr,
    adjacency=adjacency,
    n_permutations=200,
    seed=0,
    out_type="mask",
    verbose=False,
)

bp.stats.raster_topomap(
    {"Face − Car": res_fc, "Face − Scrambled": res_fs},
    times=times,
    info=info,
    alpha=0.05,
)
