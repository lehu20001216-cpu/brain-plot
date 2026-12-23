"""
butterfly_topomap
=================
"""

from demo import faces

import brainplot as bp

bp.erp.butterfly_topomap(faces)

# %%
# Five peaks
# ------------

bp.erp.butterfly_topomap(faces, n_peaks=5)

# %%
# Without the global field power
# --------------------------------

bp.erp.butterfly_topomap(faces, show_gfp=False)
