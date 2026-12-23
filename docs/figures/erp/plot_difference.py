"""
difference
==========
"""

import numpy as np
from demo import cars, faces, info, people, roi, times

import brainplot as bp

wave = (faces.data - cars.data)[[info.ch_names.index(c) for c in roi]].mean(axis=0) * 1e6
bp.erp.difference({"Face − Car": wave}, times=times)

# %%
# One row per person, with a 95 % interval and significant times
# ----------------------------------------------------------------

index = [info.ch_names.index(c) for c in roi]
rows = np.array([(f.data - c.data)[index].mean(axis=0) * 1e6 for f, c in zip(people["Face"], people["Car"])])
bp.erp.difference({"Face − Car": rows}, times=times, band="ci95", sig_mask=(times > 0.13) & (times < 0.2))

# %%
# Two differences
# -----------------

scrambled = np.array(
    [(f.data - c.data)[index].mean(axis=0) * 1e6 for f, c in zip(people["Scrambled face"], people["Scrambled car"])]
)
bp.erp.difference({"Intact": rows, "Scrambled": scrambled}, times=times)
