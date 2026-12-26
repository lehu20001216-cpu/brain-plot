"""
.. _tut-eeglab:

=============================
Coming from EEGLAB or ERPLAB
=============================

This tutorial starts with the files that EEGLAB and ERPLAB save, ``.set`` and ``.erp``, and ends with a figure of a whole
group. Filter, reject artifacts and epoch the data in EEGLAB as usual; brainplot draws what comes out.
"""

# %%
# The file in this example is participant 1 of the N170 experiment of ERP CORE :footcite:`KappenmanEtAl2021`. To run the
# example, download the `.set <https://osf.io/download/p7sz2/>`__ and the `.fdt <https://osf.io/download/gu7r6/>`__ file
# and save them as ``sub-01.set`` and ``sub-01.fdt`` in a folder ``N170``. With a file of your own, change the path.
#
# Read a .set file
# ================
#
# :func:`brainplot.load` reads the file and prints what it holds:

import brainplot as bp

epochs = bp.load("N170/sub-01.set")

# %%
# Compare this with the EEGLAB window:
#
# - The stimulus is at 0 s, so the time range starts before 0.
# - Eye channels are counted as ``eog``, not as ``eeg``.
# - Electrodes without a position cannot be drawn on a scalp map. Add them in EEGLAB with *Edit > Channel locations*.
# - Epochs that you marked in EEGLAB or ERPLAB but did not delete are left out. ``keep_marked=True`` keeps them.
#
# ``epochs`` is an :class:`mne.Epochs` object, so everything in MNE-Python works on it.
#
# Draw the ERP
# ============
#
# A ``.set`` file holds single trials. Average them by condition first, like *Compute averaged ERPs* in ERPLAB:

evokeds = epochs.average(by_event_type=True)
faces, cars = evokeds[:2]

roi = ["PO7", "PO8", "P7", "P8"]
bp.erp.waveform([faces, cars], picks=roi)

# %%
# Times are in seconds, so 110 to 150 ms is ``(0.11, 0.15)``:

bp.topo.topomap([faces, cars], windows=(0.11, 0.15))

# %%
# Read an ERPLAB .erp file
# ========================
#
# An ``.erp`` file holds averages already, one per bin, and can be drawn at once::
#
#     evokeds = bp.load("sub-01.erp")
#     bp.erp.waveform(evokeds, picks="PO8")
#
# Bins without any accepted trial are left out, and their names are printed.
#
# Read a whole group
# ==================
#
# Put the files of all participants in one folder, or write the path with ``{subject}`` where the name of the participant
# is. The result is a table with a row per participant; :func:`brainplot.average` averages the trials of each one::
#
#     table = bp.average(bp.load("N170/{subject}.set"))
#
# With ``.erp`` files there is nothing to average::
#
#     table = bp.load("N170/{subject}.erp")
#
# brainplot comes with such a table of 39 participants. It has a row per participant and condition:

table = bp.datasets.n170()
print(table[["subject", "condition"]].head())

# %%
# The figures take the table as it is. ``ci=0.95`` adds the 95% confidence interval of the mean:

bp.erp.waveform(table, picks=roi, condition=["Face", "Car"], ci=0.95)

# %%
# Measure an amplitude
# ====================
#
# :func:`brainplot.amplitude` does what *Mean amplitude between two fixed latencies* does in the ERP Measurement Tool. It
# gives one number in µV per participant and condition, ready for statistics:

scores = bp.amplitude(table, (0.11, 0.15), "PO8")
print(scores.head())

# %%
# Save it for SPSS, JASP or R with ``scores.to_csv("n170.csv")``.
#
# What is it called here?
# =======================
#
# .. list-table::
#    :header-rows: 1
#
#    * - EEGLAB or ERPLAB
#      - brainplot
#    * - Load existing dataset
#      - ``bp.load("sub-01.set")``
#    * - Load existing ERPset(s)
#      - ``bp.load("sub-01.erp")``
#    * - Load existing study
#      - ``bp.load("n170.study")``
#    * - Compute averaged ERPs
#      - ``epochs.average(by_event_type=True)``, or ``bp.average(table)`` for a group
#    * - Average across ERPsets (Grand Average)
#      - done by the figure when you give it the table
#    * - Plot ERP waveforms
#      - :func:`brainplot.erp.waveform`
#    * - Plot ERP scalp maps
#      - :func:`brainplot.topo.topomap`
#    * - ERP Measurement Tool
#      - :func:`brainplot.amplitude`
#
# What does bp.load return?
# =========================
#
# .. list-table::
#    :header-rows: 1
#
#    * - File
#      - One participant
#      - A group
#    * - ``.set``, continuous
#      - :class:`mne.io.Raw`
#      - table with a column ``raw``
#    * - ``.set``, epoched
#      - :class:`mne.Epochs`
#      - table with a column ``epochs``
#    * - ``.erp``, or a ``.set`` that holds an average
#      - list of :class:`mne.Evoked`
#      - table with a column ``evoked``
#
# If a ``.set`` file with a single trial could be either continuous data or an average, brainplot asks you to say which,
# for example ``bp.load("sub-01.set", level="evoked")``.
#
# References
# ==========
#
# .. footbibliography::
