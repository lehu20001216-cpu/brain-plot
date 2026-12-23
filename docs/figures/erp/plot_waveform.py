"""
waveform
========
"""

from demo import cars, crossed, everybody, faces, people, people_table, roi, speeds, two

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
# The table says who is in which group; the error bands are those within people, as each panel compares conditions.

study = bp.study(everybody, people_table, by="sex", conditions=["Face", "Car"])
bp.erp.waveform(study, picks=roi, split="sex", band="ci95")

# %%
# The difference of two conditions, compared between groups
# -----------------------------------------------------------

bp.erp.waveform(study.difference("Face", "Car"), picks=roi, band="ci95")
