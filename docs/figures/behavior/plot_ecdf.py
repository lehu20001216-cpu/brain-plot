"""
Empirical cumulative distribution
=================================

Response times of 73 correct Face trials, and N170 amplitude across 39 participants.
"""

import brainplot as bp

_, rts = bp.datasets.n170_trials()

bp.behavior.ecdf(rts * 1000, xlabel="Response time (ms)")

# %%
# Two conditions
# ----------------

df = bp.datasets.n170()
roi = ["PO7", "PO8", "P7", "P8"]
df = bp.amplitude(df, (0.11, 0.15), roi)
two = df[df["condition"].isin(["Face", "Car"])]
bp.behavior.ecdf(two, x="amplitude", hue="condition", xlabel="N170 (µV)")
