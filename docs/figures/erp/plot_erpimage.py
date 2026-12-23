"""
erpimage
========
"""

from demo import response_times, trials

import brainplot as bp

bp.erp.erpimage(trials, picks="PO8")

# %%
# Sorted by response time, smoothed over trials
# -----------------------------------------------

bp.erp.erpimage(trials, picks="PO8", sort_by=response_times, show_sort_curve=True, sigma=2)
