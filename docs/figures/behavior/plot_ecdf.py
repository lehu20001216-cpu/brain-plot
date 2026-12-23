"""
Empirical cumulative distribution
=================================

Response times of 73 correct Face trials, and N170 amplitude across 39 participants.
"""

import pandas as pd

import brainplot as bp

_, rts = bp.datasets.n170_trials()

bp.behavior.ecdf(rts * 1000, xlabel="Response time (ms)")

# %%
# Two conditions
# ----------------

table = bp.datasets.n170()
roi = ["PO7", "PO8", "P7", "P8"]
df = pd.DataFrame(
    {
        "condition": table["condition"],
        "n170_uv": [
            ev.copy().crop(0.11, 0.15).get_data(picks=roi).mean() * 1e6
            for ev in table["evoked"]
        ],
    }
)
two = df[df["condition"].isin(["Face", "Car"])]
bp.behavior.ecdf(two, value="n170_uv", group="condition", xlabel="N170 (µV)")
