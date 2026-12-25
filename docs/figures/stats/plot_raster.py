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

bp.stats.raster((face, car), stat_method="bonferroni", alpha=0.05)

# %%
# Spatio-temporal cluster permutation
# -------------------------------------
#
# One-sample test on Face minus Car (39 people, 200 permutations, cluster-forming
# threshold p < 0.05).

diff = np.stack([f.data - c.data for f, c in zip(face, car)], axis=0)
ch_adj, _ = mne.channels.find_ch_adjacency(face[0].info, ch_type="eeg")
t_obs, clusters, p_vals, _ = mne.stats.spatio_temporal_cluster_1samp_test(
    np.transpose(diff, (0, 2, 1)),
    adjacency=ch_adj,
    n_permutations=200,
    tail=0,
    seed=0,
    out_type="mask",
    verbose="ERROR",
)
sig = np.zeros_like(t_obs, dtype=bool)
for mask, p in zip(clusters, p_vals):
    if p < 0.05:
        sig |= mask

bp.stats.raster(
    t_obs.T,
    times=face[0].times,
    ch_names=face[0].ch_names,
    mask=sig.T,
    mask_window=(0.11, 0.15),
)
