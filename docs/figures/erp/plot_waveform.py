"""
Waveforms of conditions and groups
==================================

Averages by name, or a table with a row per person and condition.
"""

import brainplot as bp

evokeds = bp.datasets.n170_average()
two = {"Face": evokeds["Face"], "Car": evokeds["Car"]}
roi = ["PO7", "PO8", "P7", "P8"]

bp.erp.waveform(two, picks=roi)

# %%
# One component marked
# ----------------------

bp.erp.waveform(two, picks=roi, mask_window=(0.11, 0.15), mask_title="N170")

# %%
# Every electrode at its place on the head
# -------------------------------------------

bp.erp.waveform(two, by="electrode")

# %%
# Everybody, with a 95 % interval
# ---------------------------------
#
# :func:`brainplot.datasets.n170` has a row per person and condition, like the table of :func:`brainplot.load` (or :func:`brainplot.average`).

table = bp.datasets.n170()
bp.erp.waveform(
    table, picks=roi, hue="condition", condition=["Face", "Car"], ci=0.95
)

# %%
# Six steps of response time
# ----------------------------

bp.erp.waveform(bp.datasets.n170_speeds(), picks=roi)

# %%
# Two factors
# -------------

crossed = {
    "Face/Intact": evokeds["Face"],
    "Car/Intact": evokeds["Car"],
    "Face/Scrambled": evokeds["Scrambled face"],
    "Car/Scrambled": evokeds["Scrambled car"],
}
bp.erp.waveform(crossed, picks=roi, split=1)

# %%
# Long names
# ------------

long = {
    "Upright photographs of faces": evokeds["Face"],
    "Upright photographs of cars": evokeds["Car"],
}
bp.erp.waveform(long, picks=roi)

# %%
# Groups of people
# ------------------

bp.erp.waveform(
    table, picks=roi, hue="condition", split="sex", condition=["Face", "Car"]
)

# %%
# The difference of two conditions, compared between groups
# -----------------------------------------------------------

bp.erp.waveform(
    bp.difference(table, condition=("Face", "Car")),
    picks=roi,
    hue="sex",
    ci=0.95,
)
