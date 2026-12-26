"""
Interaction plot
================

Category by form interaction in N170 mean amplitude (110 to 150 ms, PO7/PO8/P7/P8, 39 participants).
"""

import numpy as np

import brainplot as bp

df = bp.datasets.n170()
roi = ["PO7", "PO8", "P7", "P8"]
df = bp.amplitude(df, (0.11, 0.15), roi)

condition = df.pop("condition")
df["category"] = condition.str.split().str[-1].str.title()
df["form"] = np.where(
    condition.str.startswith("Scrambled"), "Scrambled", "Intact"
)
bp.behavior.interaction(
    df, x="form", y="amplitude", hue="category", ylabel="N170 (µV)"
)
