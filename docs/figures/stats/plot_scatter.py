"""
Correlation between two measures
================================

Mean N170 amplitude (110-150 ms, PO7/PO8/P7/P8) for faces against cars across
39 people.
"""

import brainplot as bp

table = bp.datasets.n170()
roi = ["PO7", "PO8", "P7", "P8"]


def n170_mean(ev):
    idx = [ev.ch_names.index(ch) for ch in roi]
    sel = (ev.times >= 0.11) & (ev.times <= 0.15)
    return float(ev.data[idx][:, sel].mean() * 1e6)


df = table[table.condition.isin(["Face", "Car"])].copy()
df["amp_uv"] = df.evoked.map(n170_mean)
wide = df.pivot(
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
