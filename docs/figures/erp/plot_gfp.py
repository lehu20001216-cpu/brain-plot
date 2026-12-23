"""
Global field power
==================

How far the voltage spreads over the scalp at each time.
"""

import brainplot as bp

evokeds = bp.datasets.n170_average()
two = {"Face": evokeds["Face"], "Car": evokeds["Car"]}
bp.erp.gfp({"Face": evokeds["Face"]})

# %%
# Two conditions
# ----------------

bp.erp.gfp(two)

# %%
# Everybody, with a 95 % interval
# ---------------------------------

table = bp.datasets.n170()
bp.erp.gfp(table, hue="condition", condition=["Face", "Car"], band="ci95")

# %%
# Six steps of response time
# ----------------------------

bp.erp.gfp(bp.datasets.n170_speeds())
