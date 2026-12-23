"""
Difference waves
================

One condition minus another, with the zero line as the reference.
"""

import numpy as np

import brainplot as bp

roi = ["PO7", "PO8", "P7", "P8"]
table = bp.datasets.n170()
gap = bp.difference(table, condition=("Face", "Car"))
times = gap.evoked[0].times


def rows(evokeds):
    """One row per person: the mean of the channels, in µV."""
    return np.array(
        [ev.get_data(picks=roi).mean(axis=0) * 1e6 for ev in evokeds]
    )


bp.erp.difference({"Face − Car": rows(gap.evoked).mean(axis=0)}, times=times)

# %%
# One row per person, with a 95 % interval and significant times
# ----------------------------------------------------------------

significant = (times > 0.13) & (times < 0.2)
bp.erp.difference(
    {"Face − Car": rows(gap.evoked)},
    times=times,
    band="ci95",
    sig_mask=significant,
)

# %%
# Two differences
# -----------------

scrambled = bp.difference(table, condition=("Scrambled face", "Scrambled car"))
bp.erp.difference(
    {"Intact": rows(gap.evoked), "Scrambled": rows(scrambled.evoked)},
    times=times,
)
