"""
Effects with their intervals
============================

Paired Face minus Car difference (µV) and 95 % CI across 39 people in the
110-150 ms window.
"""

import numpy as np
import pandas as pd
from scipy import stats

import brainplot as bp

table = bp.datasets.n170()
face = list(table.evoked[table.condition == "Face"])
car = list(table.evoked[table.condition == "Car"])
times = face[0].times
ch_names = face[0].ch_names
win = (times >= 0.11) & (times <= 0.15)
rois = ["PO7", "PO8", "P7", "P8", "O1", "O2", "Oz", "Pz"]

rows = []
for ch in rois:
    ci = ch_names.index(ch)
    d = (
        np.array(
            [
                (f.data[ci, win] - c.data[ci, win]).mean()
                for f, c in zip(face, car)
            ]
        )
        * 1e6
    )
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    rows.append({"label": ch, "effect": d.mean(), "ci": half})

df = pd.DataFrame(rows)
bp.stats.forest(df, xlabel="Face minus Car (µV)")
