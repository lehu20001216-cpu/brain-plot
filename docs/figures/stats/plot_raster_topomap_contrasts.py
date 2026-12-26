"""
Multi-contrast cluster layout (columns)
=======================================

Side-by-side Left / Midline / Right statistic rasters above 8-bin scalp maps
for two contrasts from ERP CORE N170 (spatio-temporal cluster permutation).
"""

import mne
import numpy as np

import brainplot as bp

table = bp.datasets.n170()
gap = bp.difference(table, condition=("Face", "Car"))
waves = gap.evoked.map(mne.Evoked.get_data)
diff = np.array(waves.tolist()).swapaxes(1, 2)
first = gap.evoked.iloc[0]
adjacency, _ = mne.channels.find_ch_adjacency(first.info, "eeg")
options = dict(
    adjacency=adjacency,
    n_permutations=200,
    seed=0,
    out_type="mask",
    verbose=False,
)
res_fc = mne.stats.spatio_temporal_cluster_1samp_test(diff, **options)

gap = bp.difference(table, condition=("Face", "Scrambled face"))
waves = gap.evoked.map(mne.Evoked.get_data)
diff = np.array(waves.tolist()).swapaxes(1, 2)
res_fs = mne.stats.spatio_temporal_cluster_1samp_test(diff, **options)

bp.stats.raster_topomap(
    {"Face − Car": res_fc, "Face − Scrambled": res_fs},
    times=first.times,
    info=first.info,
)
