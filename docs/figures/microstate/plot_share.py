"""
Share of people in each microstate
==================================
"""

from demo import state_rows, state_times

import brainplot as bp

bp.microstate.share(state_rows["Face"], times=state_times)

# %%
# Two conditions
# ----------------

bp.microstate.share(state_rows, times=state_times)
