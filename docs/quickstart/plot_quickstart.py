"""
Quickstart
==========

Click a function in the code for its page.
"""

import brainplot as bp

evokeds = bp.datasets.n170_average()  # an mne.Evoked per condition
two = {"Face": evokeds["Face"], "Car": evokeds["Car"]}
roi = ["PO7", "PO8", "P7", "P8"]

bp.erp.waveform(two)

# %%
# The data are enough; an argument changes one thing. Times are in seconds.
# The N170 window (110–150 ms) follows Kappenman et al. (2021), Table 2.

bp.erp.waveform(two, picks=roi, mask_window=(0.11, 0.15), mask_title="N170")

# %%
# ``.save("n170.png", dpi=600)`` after any figure writes it at its printed size, as PNG, PDF or SVG.
#
# Scalp maps
# ----------

bp.topo.topomap(two, windows=(0.11, 0.15))

# %%

bp.erp.butterfly_topomap(evokeds["Face"], times=[0.10, 0.15, 0.25])

# %%
# Several figures in one
# ----------------------
#
# Every figure has a ``.panel(...)`` with the same arguments. Give one list per row.

bp.compose(
    [
        bp.erp.waveform.panel(two, picks=roi),
        bp.topo.topomap.panel(
            two, windows=(0.11, 0.15, "N170"), difference=True
        ),
    ]
)

# %%
# ``inset=`` puts the maps inside the frame of the waveform.

bp.compose([bp.erp.waveform.panel(two, picks=roi, inset=(0.11, 0.15, "N170"))])

# %%
# Groups of people
# ----------------
#
# :func:`brainplot.load` reads a folder or path pattern into a table (for epoched files, follow with
# :func:`brainplot.average`). Say who is in which group in the code, in the path or with a file::
#
#     table = bp.load("evoked/", groups={"HC": range(1, 23), "AD": ["sub-23"]})
#     table = bp.load("data/{group}/{subject}-ave.fif")
#     table = bp.average(bp.load("epochs/", groups="participants.tsv"))
#
# ``hue=`` names the column that gives the colours, ``split=`` the one that gives a panel each. Any other column chooses
# rows.

table = bp.datasets.n170()
bp.erp.waveform(
    table, picks=roi, hue="condition", split="sex", condition=["Face", "Car"]
)

# %%
# ``ci=0.95`` is the interval over people; ``within="condition"`` takes the differences between people out of it.

bp.erp.waveform(table, picks=roi, hue="sex", condition="Face", ci=0.95)

# %%
# Whether the groups differ in the effect:

gap = bp.difference(table, condition=("Face", "Car"))
bp.erp.waveform(gap, picks=roi, hue="sex", ci=0.95)

# %%
# See :ref:`Adding a statistical test <tut-waveform-test>` to mark clusters on a waveform.
# For a test across electrodes and time, see :ref:`tut-statistics`.
#
# Editing ``fig`` and ``ax``
# --------------------------
#
# Every call returns a ``Display`` holding ``.fig`` and ``.ax``. Modify them with Matplotlib
# and save at the figure's physical size in millimetres.

disp = bp.erp.waveform(two, picks=roi, size_mm=(90, 58))
disp.ax.axvline(0.17, color="#64748B", lw=0.8, ls=":")
disp.ax.set_ylabel("Amplitude (µV)")
disp.save("n170_edited.png", dpi=300)
disp

# %%
# Colours
# -------

bp.set_style(theme="lagoon")
bp.compose(
    [
        bp.erp.waveform.panel(two, picks=roi),
        bp.topo.topomap.panel(two, windows=(0.11, 0.15)),
    ]
)

# %%
# Files of other software
# -----------------------
#
# :func:`brainplot.load` reads MNE, EEGLAB (``.set``, ``.erp``, ``.study``), FieldTrip, BESA, Cartool, BIDS and tables,
# returning native MNE objects for recordings::
#
#     evokeds = bp.load("sub-01.erp")
#     bp.erp.waveform(evokeds, picks="Pz")
