"""
Bar plot with p-value brackets
==============================

Your own p values as brackets above the bars. brainplot computes no test.
The p values here are made up to show the brackets.
"""

import brainplot as bp

df = bp.datasets.n170()
roi = ["PO7", "PO8", "P7", "P8"]
df = bp.amplitude(df, (0.11, 0.15), roi)

bp.behavior.bar(
    df,
    x="condition",
    y="amplitude",
    ylabel="N170 (µV)",
    p_values={
        ("Face", "Car"): 0.0004,
        ("Face", "Scrambled face"): 0.003,
        ("Car", "Scrambled car"): 0.14,
    },
)
