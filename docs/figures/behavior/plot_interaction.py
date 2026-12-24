"""
Interaction plot
================

Category by form interaction in N170 mean amplitude (110 to 150 ms, PO7/PO8/P7/P8, 39 participants).
"""

import pandas as pd

import brainplot as bp

table = bp.datasets.n170()
roi = ["PO7", "PO8", "P7", "P8"]
df = pd.DataFrame(
    {
        "subject": table["subject"],
        "category": [
            "Face" if "face" in c.lower() else "Car" for c in table["condition"]
        ],
        "form": [
            "Scrambled" if "Scrambled" in c else "Intact"
            for c in table["condition"]
        ],
        "n170_uv": [
            ev.copy().crop(0.11, 0.15).get_data(picks=roi).mean() * 1e6
            for ev in table["evoked"]
        ],
    }
)

bp.behavior.interaction(
    df, x="form", y="n170_uv", hue="category", ylabel="N170 (µV)"
)
