"""
Butterfly plot with scalp maps
==============================

Maps at the peaks of the global field power.
"""

import brainplot as bp

faces = bp.datasets.n170_average()["Face"]
bp.erp.butterfly_topomap(faces)

# %%
# Five peaks
# ------------

bp.erp.butterfly_topomap(faces, n_peaks=5)

# %%
# Without the global field power
# --------------------------------

bp.erp.butterfly_topomap(faces, show_gfp=False)
