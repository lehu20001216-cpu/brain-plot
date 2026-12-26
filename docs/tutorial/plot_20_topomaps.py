"""
.. _tut-topomaps:

===========================
Scalp maps and waveforms
===========================

A waveform at PO8 tells us when the responses to faces and cars differ.
Is PO8 typical of the rest of the scalp? Here we follow the voltage across
electrodes and then put the maps beside the waveforms.
"""

# %%
# Start with the grand averages from the N170 experiment of ERP CORE
# :footcite:`KappenmanEtAl2021`. Each :class:`mne.Evoked` carries both
# the voltages and the positions of the electrodes.

import brainplot as bp

evokeds = bp.datasets.n170_average()
face = evokeds["Face"]
car = evokeds["Car"]

# %%
# One instant
# ===========
#
# Give :func:`brainplot.topo.topomap` a time in seconds. The nose points
# up and the left ear is on the left. The colour at an electrode represents
# the voltage there. Between electrodes the colours are interpolated.

bp.topo.topomap(face, times=0.13)

# %%
# At 256 Hz, 130 ms falls between two samples. Here is the time of the
# nearest one, in milliseconds:

sample = face.time_as_index(0.13, use_rounding=True)
print(face.times[sample] * 1000)

# %%
# A row of maps gives the instant some context. Follow the back of the
# head from left to right. A common colour scale lets us compare voltages
# across maps.

bp.topo.topomap(face, times=[0.08, 0.13, 0.25, 0.35])

# %%
# A time window
# =============
#
# A single sample is sensitive to noise. To describe a component, average
# over a window chosen before comparing the conditions. For the N170 we
# use 110–150 ms as in :ref:`tut-waveforms`. Give the endpoints to
# ``windows``. Passing them to ``times`` here would give two separate maps.

window = (0.11, 0.15)
bp.topo.topomap(face, windows=window)

# %%
# Comparing conditions
# ====================
#
# Give the conditions names and put them in the order of the subtraction.
# Read from left to right to compare the two means and their difference.

two = {"Face": face, "Car": car}
bp.topo.topomap(two, windows={"N170": window}, difference=True)

# %%
# A negative difference need not mean a negative voltage. Check PO8
# directly. MNE stores EEG in volts, so multiply by a million for µV.
# Select samples inside the window without rounding its endpoints.

inside = (face.times >= 0.11) & (face.times <= 0.15)
face_uv = face.get_data("PO8")[0, inside].mean() * 1e6
car_uv = car.get_data("PO8")[0, inside].mean() * 1e6
print(face_uv, car_uv, face_uv - car_uv)

# %%
# At PO8 both means are positive (0.27 and 3.75 µV), yet Face minus
# Car is negative (−3.48 µV).
# The difference map alone cannot tell us which curve lies above zero.
#
# Where the window falls
# ======================
#
# :func:`brainplot.erp.waveform_topomap` lets us see both curves.
# ``picks`` selects the electrode for the waveform. The maps still
# need the full montage, so keep all the channels in the two averages.

bp.erp.waveform_topomap(two, picks="PO8", windows=window)

# %%
# To return to the region in :ref:`tut-waveforms`, average four
# electrodes for the curves. Add an earlier and a later window to see
# how much of the spatial pattern persists outside the N170.

roi = ["PO7", "PO8", "P7", "P8"]
bp.erp.waveform_topomap(
    two,
    picks=roi,
    windows=[(0.08, 0.11, "P1"), (0.11, 0.15, "N170"), (0.20, 0.28, "P2")],
)

# %%
# Variation between people
# ========================
#
# The grand average no longer contains the variation between people.
# Pass the individual averages to put the standard error beside the
# mean. With a list of individual averages and ``error="se"``, a pair
# in ``times`` gives the interval to average within each person.
# The standard error here concerns faces alone. For uncertainty
# about the contrast we need paired differences, as in :ref:`tut-statistics`.

table = bp.datasets.n170()
faces = list(table.loc[table.condition == "Face", "evoked"])
bp.topo.topomap(faces, times=window, error="se")

# %%
# References
# ==========
#
# .. footbibliography::
