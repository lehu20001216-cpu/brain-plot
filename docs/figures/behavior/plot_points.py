"""
Points with confidence intervals
================================

N170 mean amplitude (110 to 150 ms, PO7/PO8/P7/P8) for 39 ERP CORE participants.
"""

import pandas as pd

import brainplot as bp

table = bp.datasets.n170()
roi = ["PO7", "PO8", "P7", "P8"]
df = pd.DataFrame(
    {
        "subject": table["subject"],
        "sex": table["sex"],
        "condition": table["condition"],
        "n170_uv": [
            ev.copy().crop(0.11, 0.15).get_data(picks=roi).mean() * 1e6
            for ev in table["evoked"]
        ],
    }
)

bp.behavior.points(df, x="condition", y="n170_uv", ylabel="N170 (µV)")

# %%
# Split by sex
# --------------

bp.behavior.points(
    df, x="condition", y="n170_uv", hue="sex", ylabel="N170 (µV)"
)
