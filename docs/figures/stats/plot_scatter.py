"""
Correlation between two measures
================================

Mean N170 amplitude (110-150 ms, PO7/PO8/P7/P8) for faces against cars across
39 people.
"""

import brainplot as bp

table = bp.datasets.n170().query("condition in ['Face', 'Car']")
roi = ["PO7", "PO8", "P7", "P8"]

table = bp.amplitude(table, (0.11, 0.15), roi)
wide = table.pivot(
    index=["subject", "sex"], columns="condition", values="amplitude"
).reset_index()

bp.stats.scatter(wide, x="Face", y="Car", xlabel="Face (µV)", ylabel="Car (µV)")

# %%
# Coloured by group with the correlation
# ----------------------------------------

bp.stats.scatter(
    wide,
    x="Face",
    y="Car",
    hue="sex",
    annotate_stats=True,
    xlabel="Face (µV)",
    ylabel="Car (µV)",
)
