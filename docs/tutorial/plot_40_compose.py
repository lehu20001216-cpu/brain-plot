"""
.. _tut-compose:

===========================
Composing a paper figure
===========================

Is the face–car difference visible on both sides of the head? A reader
needs to compare two waveforms and see where the electrodes lie in the
scalp pattern. We will build one figure for this question with
:func:`brainplot.compose`.
"""

# %%
# Decide what to compare
# ======================
#
# Use the grand averages from the ERP CORE N170 experiment
# :footcite:`KappenmanEtAl2021`. Keep the condition names and their
# order throughout. The line colours and the sign of the difference
# will then have the same meaning wherever they appear.

import brainplot as bp

evokeds = bp.datasets.n170_average()
two = {"Face": evokeds["Face"], "Car": evokeds["Car"]}
left = ["PO7", "P7"]
right = ["PO8", "P8"]
window = (0.11, 0.15)

# %%
# Start with one region. Averaging the two electrodes gives one curve
# per condition. A shaded interval ties the reader's attention to the
# window we will use for the maps.

bp.erp.waveform(two, picks=left, mask_window=window)

# %%
# One row of panels
# =================
#
# To place a second waveform beside the first, add ``.panel`` to
# the same plotting call. This defers drawing until brainplot knows
# how much space each plot has. Pass one list for the first row.

a = bp.erp.waveform.panel(two, picks=left, mask_window=window)
b = bp.erp.waveform.panel(two, picks=right, mask_window=window)
bp.compose([a, b])

# %%
# The panels share a voltage scale and a key. Compare the distance
# between the curves inside the shaded interval. On both sides the
# face curve lies below the car curve on average. To check the sign,
# subtract first and then take a mean for each region.

import mne

diff = mne.combine_evoked([two["Face"], two["Car"]], weights=[1, -1])
inside = (diff.times >= window[0]) & (diff.times <= window[1])
print(diff.get_data(left)[:, inside].mean() * 1e6)
print(diff.get_data(right)[:, inside].mean() * 1e6)

# %%
# The differences are −2.73 µV on the left and −3.25 µV on the right. To test whether the effect
# is larger on one side we would need each participant's left minus
# right difference of differences.
#
# A row of maps
# =============
#
# The curves leave out the rest of the head. Put the two conditions
# and their difference in a table of maps. Keep the N170 window
# identical to the shaded interval. The flanking windows show how
# the pattern changes before and after it.

components = {"P1": (0.08, 0.11), "N170": window, "P2": (0.20, 0.28)}
maps = bp.topo.topomap.panel(two, windows=components, difference=True)
figure = bp.compose([a, b], [maps])
figure

# %%
# Read across the top row to compare sides, then down the N170 column
# to compare conditions. The letters follow reading order. Here is a
# caption to go with the figure:
#
#     Responses to faces and cars in ERP CORE. Panels a and b show the mean
#     of PO7 and P7 (a) and PO8 and P8 (b). Shading marks 110–150 ms.
#     Panel c shows mean scalp voltages and Face minus Car in three windows.
#
# Fit the journal page
# ====================
#
# Give the maximum width in millimetres if the journal specifies one.
# Reuse the panels so that changing the layout cannot change which
# electrodes or windows enter the figure.

final = bp.compose([a, b], [maps], max_width_mm=165)
print(final.fig.get_size_inches() * 25.4)

# %%
# Check the labels at the intended print size. Save the assembled
# figure once so that the letters, axes and key stay in place:
#
# .. code-block:: python
#
#     final.save("figure2.pdf")
#     final.save("figure2.tiff", dpi=600)

# %%
# References
# ==========
#
# .. footbibliography::
