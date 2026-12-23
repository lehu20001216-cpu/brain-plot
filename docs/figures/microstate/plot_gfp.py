"""
Global field power by microstate
================================
"""

from demo import faces, states, two

import brainplot as bp

bp.microstate.gfp(faces)

# %%
# Coloured by state
# -------------------

inside = faces.copy().crop(0.0, 0.6)
bp.microstate.gfp(inside, labels=states(faces))

# %%
# With the variance the states explain
# --------------------------------------

bp.microstate.gfp(inside, labels=states(faces), gev=0.85)

# %%
# Two conditions
# ----------------

bp.microstate.gfp(two)
