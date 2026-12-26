"""
.. _tut-statistics:

================================
Cluster permutation tests
================================

Do the responses to faces and cars differ anywhere on the scalp?
We will test all electrodes and times together with MNE-Python, then
draw the same result twice. One figure shows the voltages behind the
test. The other shows where each cluster extends.
"""

# %%
# Pair the observations
# =====================
#
# In the N170 experiment of ERP CORE :footcite:`KappenmanEtAl2021`,
# each participant saw both faces and cars. A participant with a large
# response to both pictures may have a small difference between them.
# Subtract within people before testing across people.

import mne
import numpy as np

import brainplot as bp

table = bp.datasets.n170()
paired = table.pivot(index="subject", columns="condition", values="evoked")
print(paired.count())

# %%
# Now one row holds the averages of one person. Keep this order for
# both the test and the waveforms. Each cell contains an Evoked object.
# :func:`brainplot.difference` pairs the conditions by participant.
# MNE needs time before channels, so swap the last two axes.

gap = bp.difference(table, condition=("Face", "Car"))
waves = gap.evoked.map(mne.Evoked.get_data)
difference = np.array(waves.tolist()).swapaxes(1, 2)
print(difference.shape)

# %%
# The three axes are people, times and electrodes. A positive value
# means a more positive voltage for faces. Keep the signs because
# opposite effects at adjacent electrodes should not cancel in a mean.
#
# Define neighbours
# =================
#
# An effect can extend over consecutive samples and nearby electrodes.
# MNE knows which samples are consecutive. It needs a list of neighbours
# on the scalp. Check that the rows of the adjacency matrix follow the
# channels of the data.

first = gap.evoked.iloc[0]
adjacency, names = mne.channels.find_ch_adjacency(first.info, "eeg")
print(names == first.ch_names)

# %%
# ``False`` means that your averages also hold other channels, such as
# eye channels. Keep the EEG alone before you go on:
# ``table["evoked"] = [ev.copy().pick("eeg") for ev in table.evoked]``.
#
# Test the difference against zero
# ================================
#
# :func:`mne.stats.spatio_temporal_cluster_1samp_test` computes a paired
# comparison here because its input is already a difference. MNE forms
# clusters of neighbouring samples that pass a two-sided t threshold
# with the same sign. It sums the t values in each cluster.
#
# Under the null hypothesis of exchangeable condition labels, swapping
# the labels for one person reverses the sign of that person's entire
# difference. This preserves the correlations across time and space.
# The largest absolute cluster mass from each permutation provides the
# reference for testing clusters :footcite:`MarisOostenveld2007`.

options = dict(
    adjacency=adjacency,
    n_permutations=1000,
    seed=0,
    out_type="mask",
    verbose=False,
)
face_car = mne.stats.spatio_temporal_cluster_1samp_test(difference, **options)
t_values, clusters, p_values, null = face_car
print(t_values.shape)
print(p_values[p_values < 0.05])

# %%
# ``seed`` makes the random sign flips reproducible. ``out_type="mask"``
# gives one Boolean array per cluster, with the same time and electrode
# axes as the t values. The p value belongs to the whole cluster.
#
# Return to the voltages
# ======================
#
# A t value alone cannot tell us whether the conditions have opposite
# polarities or simply differ in amplitude. Give the original averages
# to :func:`brainplot.stats.topomap_waveform` in subtraction order.

conditions = {"Face": paired["Face"].tolist(), "Car": paired["Car"].tolist()}
bp.stats.topomap_waveform(face_car, conditions=conditions)

# %%
# Four clusters pass the 0.05 threshold. Look at the maps at 133 and
# 125 ms. The positive difference over the front and the negative one
# over the back overlap in time. Averaging the whole scalp would obscure
# this pattern. Each pair of curves averages the six electrodes marked
# on its map. Those electrodes were selected using
# these data. Their separation illustrates the result and would exaggerate
# the evidence if we tested the selected electrodes again.
#
# Compare two contrasts
# =====================
#
# Replacing cars with scrambled faces changes the question. Now the
# comparison is between a face and its scrambled counterpart. Use the
# same participants, neighbours and permutation settings.

gap = bp.difference(table, condition=("Face", "Scrambled face"))
waves = gap.evoked.map(mne.Evoked.get_data)
difference = np.array(waves.tolist()).swapaxes(1, 2)
face_scrambled = mne.stats.spatio_temporal_cluster_1samp_test(
    difference, **options
)
print(face_scrambled[2][face_scrambled[2] < 0.05])

# %%
# :func:`brainplot.stats.raster_topomap` keeps every electrode in view.
# Read across a row for one electrode, or down a column for one instant.
# The maps summarise t values over the same windows in both contrasts.
# Changing these windows changes the display only.

contrasts = {"Face − Car": face_car, "Face − Scrambled": face_scrambled}
windows = [(0.1, 0.15), (0.15, 0.2), (0.2, 0.3), (0.3, 0.4)]
bp.stats.raster_topomap(
    contrasts, times=first.times, info=first.info, windows=windows
)

# %%
# Two clusters pass the threshold for faces versus scrambled faces.
# Each test accounts for the search across times and electrodes within
# its own contrast. Neither accounts for testing two contrasts. A cluster
# in only one column does not establish a difference between the contrasts.
# Nor do its edges identify the precise onset or location of an effect
# :footcite:`SassenhagenDraschkow2019`.

# %%
# References
# ==========
#
# .. footbibliography::
