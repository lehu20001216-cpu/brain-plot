"""
Single trials above their average
=================================

The image of all trials with their average below.
"""

import brainplot as bp

trials, response_times = bp.datasets.n170_trials()
bp.erp.erpimage_waveform(trials, picks="PO8")

# %%
# Sorted by response time, the average split into fast and slow
# ---------------------------------------------------------------

bp.erp.erpimage_waveform(
    trials,
    picks="PO8",
    sort_by=response_times,
    show_sort_curve=True,
    erp_split="extremes",
    sigma=2,
)
