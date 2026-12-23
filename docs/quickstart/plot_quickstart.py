"""
Quickstart
==========

Click a function in the code for its page.
"""

import brainplot as bp

evokeds = bp.datasets.n170_average()  # an mne.Evoked per condition
two = {"Face": evokeds["Face"], "Car": evokeds["Car"]}
roi = ["PO7", "PO8", "P7", "P8"]

bp.erp.waveform(two, picks=roi)

# %%
# Times are in seconds. A window is ``(start, end)`` or ``(start, end, name)``.

bp.erp.waveform(two, picks=roi, windows=[(0.13, 0.20, "N170")])

# %%
# ``.save("n170.png", dpi=600)`` after any figure writes it at its printed size, as PNG, PDF or SVG.
#
# Scalp maps
# ----------

bp.topo.topomap(two, window=(0.13, 0.20))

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
            two, window=(0.13, 0.20, "N170"), difference=True
        ),
    ]
)

# %%
# ``inset=`` puts the maps inside the frame of the waveform.

bp.compose([bp.erp.waveform.panel(two, picks=roi, inset=(0.13, 0.20, "N170"))])

# %%
# Groups of people
# ----------------
#
# :func:`brainplot.read_evokeds` reads the averages of everybody into a table with a row per person and condition. Say
# who is in which group in the code, in the path or with a file::
#
#     table = bp.read_evokeds("evoked/", groups={"HC": range(1, 23), "AD": ["sub-23"]})
#     table = bp.read_evokeds("data/{group}/{subject}-ave.fif")
#     table = bp.read_evokeds("evoked/", groups="participants.tsv")
#
# ``hue=`` names the column that gives the colours, ``split=`` the one that gives a panel each. Any other column chooses
# rows.

table = bp.datasets.n170()
bp.erp.waveform(
    table, picks=roi, hue="condition", split="sex", condition=["Face", "Car"]
)

# %%
# ``band="ci95"`` is the interval over people; ``within="condition"`` takes the differences between people out of it.

bp.erp.waveform(table, picks=roi, hue="sex", condition="Face", band="ci95")

# %%
# Whether the groups differ in the effect:

gap = bp.difference(table, condition=("Face", "Car"))
bp.erp.waveform(gap, picks=roi, hue="sex", band="ci95")

# %%
# Colours
# -------

bp.set_style(theme="lagoon")
bp.compose(
    [
        bp.erp.waveform.panel(two, picks=roi),
        bp.topo.topomap.panel(two, window=(0.13, 0.20)),
    ]
)

# %%
# Files of other software
# -----------------------
#
# :func:`brainplot.load` reads Cartool, FieldTrip, EEGLAB, BESA, MNE and tables. What it returns goes into the figures
# as it is::
#
#     two = {"Face": bp.load("s01_face.set"), "Car": bp.load("s01_car.set")}
#     bp.erp.waveform(two, picks="Pz")
