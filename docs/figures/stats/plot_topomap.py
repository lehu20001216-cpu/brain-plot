"""
Statistic maps over time
========================

Paired Face minus Car t-values across 39 people.
"""

import brainplot as bp

table = bp.datasets.n170()
face = list(table.evoked[table.condition == "Face"])
car = list(table.evoked[table.condition == "Car"])

bp.stats.topomap((face, car))

# %%
# Selected windows with the cluster waveform
# --------------------------------------------

bp.stats.topomap(
    {"Face": face, "Car": car},
    windows=[(0.08, 0.12), (0.11, 0.15), (0.20, 0.28), (0.40, 0.55)],
    show_waveform=True,
)
