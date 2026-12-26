"""
.. _tut-waveforms:

========================
Plotting ERP waveforms
========================

This tutorial shows how to draw the waveforms of an ERP study with :func:`brainplot.erp.waveform`: from the average of one
condition to grand averages with confidence bands, difference waves, and the result of a cluster test.

It starts where preprocessing ends. If you do not have averages yet, see the MNE-Python tutorial
:ref:`tut-erp`.
"""

# %%
# The data are from ERP CORE :footcite:`KappenmanEtAl2021`. In its N170 experiment, people looked at pictures of faces and cars, and at
# scrambled versions of both. The N170 is a negative deflection over the back of the head, about 170 ms after a picture
# appears, and it is larger for faces. The examples of brainplot hold the averages of 39 of the 40 participants;
# participant 16 is left out because only two trials with faces remained.
#
# As usual, we start by importing the modules we need:

import mne
import numpy as np

import brainplot as bp

# %%
# Averages of conditions
# ======================
#
# :func:`brainplot.datasets.n170_average` returns a dict with one :class:`mne.Evoked` object per condition, here the mean over all
# participants:

evokeds = bp.datasets.n170_average()
print(evokeds["Face"])

# %%
# With your own recordings, you get the same kind of dict from :class:`mne.Epochs`:
#
# .. code-block:: python
#
#     evokeds = {"Face": epochs["Face"].average(), "Car": epochs["Car"].average()}
#
# The dict is all that :func:`brainplot.erp.waveform` needs. The names become the legend:

two = {"Face": evokeds["Face"], "Car": evokeds["Car"]}
bp.erp.waveform(two)

# %%
# Without further instructions, the figure shows three electrodes on the midline, Fz, Cz and Pz, all on the same scale.
# brainplot prints every such choice, so that you can change it.
#
#
# Choosing electrodes
# ===================
#
# ``picks`` takes the name of an electrode, or a list. **The electrodes of a list are averaged** into one curve, and their
# names stand above it:

roi = ["PO7", "PO8", "P7", "P8"]
bp.erp.waveform(two, picks=roi)

# %%
# To compare regions, pass a dict. Each region gets a panel:

bp.erp.waveform(two, picks={"Left": ["PO7", "P7"], "Right": ["PO8", "P8"]})

# %%
# ``by="electrode"`` draws every electrode at its place on the head. This is a good first look at a new data set:

bp.erp.waveform(two, by="electrode")

# %%
# Marking a component
# ===================
#
# ``mask_window`` shades a time window, and ``mask_title`` names it. Times are always in seconds, as in MNE-Python, although the
# axis shows milliseconds. The window of 110–150 ms is the one that the authors of ERP CORE recommend for the N170
# :footcite:`KappenmanEtAl2021`:

bp.erp.waveform(two, picks=roi, mask_window=(0.11, 0.15), mask_title="N170")

# %%
# Showing uncertainty
# ===================
#
# A mean over participants says nothing about how much they differ. For that, brainplot needs the average of every participant.
# :func:`brainplot.datasets.n170` returns them as a table, with one row per participant and condition:

table = bp.datasets.n170()
print(table[["subject", "sex", "condition"]].head())

# %%
# For your own files, :func:`brainplot.load` makes such a table from a folder of ``-ave.fif`` or ``.erp`` files (for
# epoched files, follow with :func:`brainplot.average`). A column of the table
# chooses the rows to draw, here ``condition``. ``ci=0.95`` adds the 95% confidence interval of the mean:

bp.erp.waveform(table, picks=roi, condition=["Face", "Car"], ci=0.95)

# %%
# These bands are wide because the size of an ERP differs a lot between people. Every participant saw both conditions, though, so
# these differences do not matter for the comparison of faces and cars. ``within`` removes them
# :footcite:`Cousineau2005,Morey2008`:

fig = bp.erp.waveform(
    table, picks=roi, condition=["Face", "Car"], ci=0.95, within="condition"
)
fig

# %%
# Say in your paper which of the two bands you show. The caption that brainplot writes already does:

print(fig.caption())

# %%
# Difference waves
# ================
#
# :func:`brainplot.difference` subtracts one condition from the other within each participant. The result is again a table, so it goes
# into the same function. If the band leaves out zero, the difference is reliable at that moment, without correction for the
# number of moments:

difference = bp.difference(table, condition=("Face", "Car"))
bp.erp.waveform(difference, picks=roi, ci=0.95)

# %%
# .. _tut-waveform-test:
#
# Adding a statistical test
# =========================
#
# Use a cluster permutation test to compare the conditions across time
# :footcite:`MarisOostenveld2007`. MNE needs one row per person and one column
# per time point. Average the four electrodes (axis 1) to get this shape.
# MNE uses a two-sided t threshold at p = 0.05 to form clusters.

waves = difference.evoked.apply(mne.Evoked.get_data, picks=roi)
X = np.mean(waves.tolist(), axis=1)
result = mne.stats.permutation_cluster_1samp_test(X, seed=0, out_type="mask")

# %%
# Pass the whole MNE result to ``mask=``. A bar marks clusters with p < 0.05.
# Add ``alpha=0.01`` to mark only clusters with p < 0.01.

bp.erp.waveform(
    table,
    picks=roi,
    condition=["Face", "Car"],
    ci=0.95,
    within="condition",
    mask=result,
)

# %%
# The test finds one cluster, at the time of the N170. Note that a cluster test shows *that* the conditions differ, but
# not exactly *when* the difference starts and ends :footcite:`SassenhagenDraschkow2019`.
#
#
# Two factors
# ===========
#
# The experiment crosses the object (face or car) with the image (intact or scrambled). Write both factors into the names,
# separated by ``/``, and ``split`` gives each level of one factor its own panel. ``0`` is the first factor in the names, ``1`` the
# second:

crossed = {
    "Face/Intact": evokeds["Face"],
    "Car/Intact": evokeds["Car"],
    "Face/Scrambled": evokeds["Scrambled face"],
    "Car/Scrambled": evokeds["Scrambled car"],
}
bp.erp.waveform(crossed, picks=roi, split=1)

# %%
# Changing the look
# =================
#
# Many papers draw negative voltage upwards. ``invert_y`` does this, and ``colors`` sets the color of each condition:

fig = bp.erp.waveform(
    two,
    picks=roi,
    invert_y=True,
    colors={"Face": "#C8553D", "Car": "#2E6F95"},
)
fig

# %%
# Saving the figure
# =================
#
# The figure has the width of one journal column. ``save`` writes it at this size, and the ending of the file name sets the
# format:
#
# .. code-block:: python
#
#     fig.save("figure1.pdf")
#     fig.save("figure1.tiff", dpi=600)
#
# All arguments are explained in the reference of :func:`brainplot.erp.waveform`. To put scalp maps beside the waveforms, see
# :func:`brainplot.erp.waveform_topomap`.
#
#
# References
# ==========
#
# .. footbibliography::
