"""
Time covered by each microstate
===============================
"""

from demo import state_rows

import brainplot as bp

bp.microstate.coverage(state_rows["Face"].ravel())

# %%
# Two conditions
# ----------------

bp.microstate.coverage(
    {name: rows.ravel() for name, rows in state_rows.items()}
)
