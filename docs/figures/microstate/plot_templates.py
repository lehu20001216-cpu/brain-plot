"""
Microstate templates
====================

Cluster your data first with MICROSTATELAB (an EEGLAB plugin), pycrostates (Python) or Cartool.
"""

# %%
# What your data look like
# ------------------------
#
# An array with one row per state and one column per electrode, and the names and positions of the electrodes (``info``).

import brainplot as bp

# Put the .set file saved by MICROSTATELAB here; it holds the templates
file = bp.load("face_templates.set", is_templates=True)
templates = file.templates[4]  # the solution with 4 states
info = file.info

print(templates.shape)
print(info.ch_names[:5])
print(templates[:, :5].round(2))

# %%
# The columns must follow the order of ``info.ch_names``. The unit does not matter: colours are scaled to the maximum.
#
# Draw them
# ---------

bp.microstate.templates(templates, info)

# %%
# pycrostates keeps the templates in ``cluster_centers_``. Take ``info`` from the data you clustered.

from pycrostates.cluster import ModKMeans
from pycrostates.io import ChData

evoked = bp.datasets.n170_average()["Face"].crop(0, 0.6)
fit = ModKMeans(n_clusters=4, random_state=0)
fit.fit(ChData(evoked.data, evoked.info), verbose="error")

bp.microstate.templates(fit.cluster_centers_, evoked.info)

# %%
# If you only have an array (``.mat``, ``.npy``, ``.csv``), take ``info`` from an EEG file with the same electrodes::
#
#     info = bp.load("sub-01.set").info
#     bp.microstate.templates(templates, info)
#
# Common mistakes
# ---------------
#
# The electrodes are in another order
#     **There is no error, but the maps are wrong.** An array has no electrode names, so brainplot cannot notice. Compare the
#     electrode list of your clustering software, ``my_names``, with ``info.ch_names``. If the order differs, use
#     ``templates[:, [my_names.index(c) for c in info.ch_names]]``.
#
# ``centers must have shape (K, n_channels)``
#     If rows and columns are swapped, use ``templates.T``. If the numbers differ, ``info`` may also hold eye or reference
#     electrodes. Keep the ones you clustered (after ``import mne``):
#     ``info = mne.pick_info(info, [info.ch_names.index(c) for c in my_names])``.
#
# ``No electrode position for ...``
#     ``info`` has no electrode positions. Take it from a file that has them.
#
# Red and blue are the other way round than in another figure
#     Clustering that ignores polarity, as is usual at rest, leaves the sign without meaning. Flip the first map with
#     ``templates[0] *= -1``.
#
# 3 to 6 states
# -------------
#
# Similar maps share a column, so the numbers can differ from those above.

bp.microstate.templates(file)

# %%
# Correlation with reference templates
# ------------------------------------

ms = bp.datasets.n170_microstates()
bp.microstate.templates(
    {"Face": ms["face"][4], "Car": ms["car"]},
    ms["info"],
    reference=ms["face"][4],
    correlation=True,
)

# %%
# Name the states
# ---------------

bp.microstate.templates(
    ms["face"][4],
    ms["info"],
    labels=["P1 and P2", "300–450 ms", "N170", "Late"],
)
