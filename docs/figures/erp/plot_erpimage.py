"""
Single trials as an image
=========================

A row per trial, the voltage as colour.
"""

import brainplot as bp

trials, response_times = bp.datasets.n170_trials()
bp.erp.erpimage(trials, picks="PO8")

# %%
# Sorted by response time, smoothed over trials
# -----------------------------------------------

bp.erp.erpimage(
    trials, picks="PO8", sort_by=response_times, show_sort_curve=True, sigma=2
)
