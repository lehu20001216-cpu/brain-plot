"""
erpimage
========
"""

from demo import reaction_times, trials

import brainplot as bp

bp.erp.erpimage(trials, picks="PO8")

# %%
# Sorted by reaction time, smoothed over trials
# -----------------------------------------------

bp.erp.erpimage(trials, picks="PO8", sort_by=reaction_times, show_sort_curve=True, sigma=2)
