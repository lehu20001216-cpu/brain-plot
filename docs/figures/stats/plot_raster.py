"""
Channel by time statistic
=========================

Paired Face minus Car t-values across 39 people.
"""

import mne
import numpy as np

import brainplot as bp

table = bp.datasets.n170()
face = list(table.evoked[table.condition == "Face"])
car = list(table.evoked[table.condition == "Car"])

bp.stats.raster((face, car))

# %%
# Bonferroni correction
# -----------------------

bp.stats.raster((face, car), stat_method="bonferroni")

# %%
# Spatio-temporal cluster permutation
# -------------------------------------
#
# One-sample test on Face minus Car (39 people, 200 permutations, cluster-forming
# threshold p < 0.05).

gap = bp.difference(table, condition=("Face", "Car"))
waves = gap.evoked.map(mne.Evoked.get_data)
diff = np.array(waves.tolist()).swapaxes(1, 2)
ch_adj, _ = mne.channels.find_ch_adjacency(face[0].info, ch_type="eeg")
result = mne.stats.spatio_temporal_cluster_1samp_test(
    diff,
    adjacency=ch_adj,
    n_permutations=200,
    seed=0,
    out_type="mask",
    verbose="ERROR",
)

bp.stats.raster(
    result[0].T,
    times=face[0].times,
    ch_names=face[0].ch_names,
    mask=result,
    mask_window=(0.11, 0.15),
)
