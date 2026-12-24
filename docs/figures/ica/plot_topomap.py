"""
ICA components
==============

One scalp map per component of a 12-component FastICA on 73 Face epochs from one ERP CORE participant.
"""

import brainplot as bp

ica = bp.datasets.n170_ica()

bp.ica.topomap(ica)

# %%
# A subset with one excluded
# ----------------------------

ica_marked = ica.copy()
ica_marked.exclude = [4]
bp.ica.topomap(ica_marked, picks=[0, 1, 2, 3, 4, 5], ncols=3)
