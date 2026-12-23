"""
waveform
========
"""

from demo import cars, crossed, faces, people, roi, speeds, table, two

import brainplot as bp

bp.erp.waveform(two, picks=roi)

# %%
# One component marked
# ----------------------

bp.erp.waveform(two, picks=roi, windows=[(0.13, 0.20, "N170")])

# %%
# Every electrode at its place on the head
# -------------------------------------------

bp.erp.waveform(two, by="electrode")

# %%
# People as lists, with a 95 % interval
# ---------------------------------------

bp.erp.waveform({"Face": people["Face"], "Car": people["Car"]}, picks=roi, band="ci95")

# %%
# Six steps of response time
# ----------------------------

bp.erp.waveform(speeds, picks=roi)

# %%
# Two factors
# -------------

bp.erp.waveform(crossed, picks=roi, split=1)

# %%
# Long names
# ------------

bp.erp.waveform({"Upright photographs of faces": faces, "Upright photographs of cars": cars}, picks=roi)

# %%
# Groups of people
# ------------------
#
# A table with a row per person and condition; see ``bp.read_evokeds``.

bp.erp.waveform(table, picks=roi, hue="condition", split="sex", condition=["Face", "Car"])

# %%
# The difference of two conditions, compared between groups
# -----------------------------------------------------------

bp.erp.waveform(bp.difference(table, condition=("Face", "Car")), picks=roi, hue="sex", band="ci95")
