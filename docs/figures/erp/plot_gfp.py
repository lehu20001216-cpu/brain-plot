"""
gfp
===
"""

from demo import faces, people, speeds, two

import brainplot as bp

bp.erp.gfp({"Face": faces})

# %%
# Two conditions
# ----------------

bp.erp.gfp(two)

# %%
# People as lists, with a 95 % interval
# ---------------------------------------

bp.erp.gfp({"Face": people["Face"], "Car": people["Car"]}, band="ci95")

# %%
# Six steps of response time
# ----------------------------

bp.erp.gfp(speeds)
