"""
butterfly
=========
"""

from demo import faces, two

import brainplot as bp

bp.erp.butterfly(faces)

# %%
# With the global field power
# -----------------------------

bp.erp.butterfly(faces, show_gfp=True)

# %%
# Two conditions
# ----------------

bp.erp.butterfly(two)
