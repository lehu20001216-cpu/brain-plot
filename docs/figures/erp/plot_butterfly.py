"""
Butterfly plot of all channels
==============================

Every channel as a curve.
"""

import brainplot as bp

evokeds = bp.datasets.n170_average()
faces = evokeds["Face"]

bp.erp.butterfly(faces)

# %%
# With the global field power
# -----------------------------

bp.erp.butterfly(faces, show_gfp=True)

# %%
# Two conditions
# ----------------

bp.erp.butterfly({"Face": faces, "Car": evokeds["Car"]})
