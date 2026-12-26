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
# Global field power is shown by default. Add ``show_gfp=False`` to hide it.

bp.erp.butterfly(faces)

# %%
# Two conditions
# ----------------

bp.erp.butterfly({"Face": faces, "Car": evokeds["Car"]})
