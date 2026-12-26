"""
Bar plot with p-value brackets
==============================

Your own p values as brackets above the bars. brainplot computes no test.
The p values here are made up to show the brackets.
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

bp.behavior.bar(
    df,
    x="condition",
    y="n170_uv",
    ylabel="N170 (µV)",
    p_values={
        ("Face", "Car"): 0.0004,
        ("Face", "Scrambled face"): 0.003,
        ("Car", "Scrambled car"): 0.14,
    },
)
