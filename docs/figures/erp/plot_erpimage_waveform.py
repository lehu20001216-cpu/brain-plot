"""
erpimage_waveform
=================
"""

from demo import reaction_times, trials

import brainplot as bp

bp.erp.erpimage_waveform(trials, picks="PO8")

# %%
# Sorted by reaction time, the average split into fast and slow
# ---------------------------------------------------------------

bp.erp.erpimage_waveform(
    trials, picks="PO8", sort_by=reaction_times, show_sort_curve=True, erp_split="extremes", sigma=2
)
