"""
Points with confidence intervals
================================

N170 mean amplitude (110 to 150 ms, PO7/PO8/P7/P8) for 39 ERP CORE participants.
"""

import brainplot as bp

df = bp.datasets.n170()
roi = ["PO7", "PO8", "P7", "P8"]
df = bp.amplitude(df, (0.11, 0.15), roi)

bp.behavior.points(df, x="condition", y="amplitude", ylabel="N170 (µV)")

# %%
# Split by sex
# --------------

bp.behavior.points(
    df, x="condition", y="amplitude", hue="sex", ylabel="N170 (µV)"
)
