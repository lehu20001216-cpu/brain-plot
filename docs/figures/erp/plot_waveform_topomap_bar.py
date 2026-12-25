"""
Waveforms with scalp maps and amplitude bars
============================================

The curve, where on the scalp, and how large per condition with every person behind it.
"""

import brainplot as bp

table = bp.datasets.n170()
two = table[table.condition.isin(["Face", "Car"])]
bp.erp.waveform_topomap_bar(
    two,
    picks="PO8",
    windows={"P1": (0.08, 0.11), "N170": (0.11, 0.15)},
)

# %%
# One component
# -------------

bp.erp.waveform_topomap_bar(two, picks="PO8", windows=(0.11, 0.15))

# %%
# Four conditions
# ---------------

bp.erp.waveform_topomap_bar(
    table,
    picks="PO8",
    windows={"P1": (0.08, 0.11), "N170": (0.11, 0.15)},
)

# %%
# Negative up
# -----------

bp.erp.waveform_topomap_bar(
    two,
    picks="PO8",
    windows={"P1": (0.08, 0.11), "N170": (0.11, 0.15)},
    invert_y=True,
)
