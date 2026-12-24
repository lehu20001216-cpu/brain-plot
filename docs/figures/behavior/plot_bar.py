"""
Bar plot
========

Mean N170 amplitude (110 to 150 ms, PO7/PO8/P7/P8) with 95 % intervals across 39 ERP CORE participants.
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

bp.behavior.bar(df, x="condition", y="n170_uv", ylabel="N170 (µV)")
