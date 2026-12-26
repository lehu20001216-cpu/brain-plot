"""
Correlation between two measures
================================

Mean N170 amplitude (110-150 ms, PO7/PO8/P7/P8) for faces against cars across
39 people.
"""

import mne
import numpy as np

import brainplot as bp

table = bp.datasets.n170().query("condition in ['Face', 'Car']")
roi = ["PO7", "PO8", "P7", "P8"]

times = table.evoked.iloc[0].times
inside = (times >= 0.11) & (times <= 0.15)
data = table.evoked.apply(mne.Evoked.get_data, picks=roi)
# Average the samples and electrodes for each person and condition.
waves = np.array(data.tolist()).swapaxes(1, 2)
window = waves[:, inside].copy()
table["amp_uv"] = window.mean(axis=(1, 2)) * 1e6
wide = table.pivot(
    index=["subject", "sex"], columns="condition", values="amp_uv"
).reset_index()

bp.stats.scatter(wide, x="Face", y="Car", xlabel="Face (µV)", ylabel="Car (µV)")

# %%
# Coloured by group with the correlation
# ----------------------------------------

bp.stats.scatter(
    wide,
    x="Face",
    y="Car",
    hue="sex",
    annotate_stats=True,
    xlabel="Face (µV)",
    ylabel="Car (µV)",
)
