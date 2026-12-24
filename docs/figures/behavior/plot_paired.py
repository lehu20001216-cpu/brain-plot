"""
Paired points
=============

Each participant joined across conditions (N170 mean amplitude, 110 to 150 ms, PO7/PO8/P7/P8, 39 participants).
"""

import pandas as pd

import brainplot as bp

table = bp.datasets.n170()
roi = ["PO7", "PO8", "P7", "P8"]
df = pd.DataFrame(
    {
        "subject": table["subject"],
        "condition": table["condition"],
        "n170_uv": [
            ev.copy().crop(0.11, 0.15).get_data(picks=roi).mean() * 1e6
            for ev in table["evoked"]
        ],
    }
)
two = df[df["condition"].isin(["Face", "Car"])]

bp.behavior.paired(
    two, x="condition", y="n170_uv", subject="subject", ylabel="N170 (µV)"
)

# %%
# Four conditions
# -----------------

bp.behavior.paired(
    df, x="condition", y="n170_uv", subject="subject", ylabel="N170 (µV)"
)
