"""
Transitions between microstates
===============================
"""

from demo import faces, state_rows, states

import brainplot as bp

bp.microstate.transitions(states(faces))

# %%
# Two conditions, all people
# ----------------------------

bp.microstate.transitions(
    {name: rows.ravel() for name, rows in state_rows.items()}
)
