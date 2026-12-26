"""
Paired points
=============

Each participant joined across conditions (N170 mean amplitude, 110 to 150 ms, PO7/PO8/P7/P8, 39 participants).
"""

import brainplot as bp

df = bp.datasets.n170()
roi = ["PO7", "PO8", "P7", "P8"]
df = bp.amplitude(df, (0.11, 0.15), roi)
two = df[df["condition"].isin(["Face", "Car"])]

bp.behavior.paired(
    two, x="condition", y="amplitude", subject="subject", ylabel="N170 (µV)"
)

# %%
# Four conditions
# -----------------

bp.behavior.paired(
    df, x="condition", y="amplitude", subject="subject", ylabel="N170 (µV)"
)
