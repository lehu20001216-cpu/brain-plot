"""
Sequence of microstates
=======================
"""

from demo import faces, state_rows, state_times, states, two

import brainplot as bp

bp.microstate.ribbon(states(faces), times=state_times)

# %%
# Two conditions
# ----------------

bp.microstate.ribbon(
    {name: states(ev) for name, ev in two.items()}, times=state_times
)

# %%
# One row per person
# --------------------

bp.microstate.ribbon(state_rows["Face"], times=state_times, by="subject")
