"""
Temporal generalization matrix
==============================

Train-time by test-time Face vs Car ROC AUC (5-fold GroupKFold mean across 39
people).
"""

import brainplot as bp

dec = bp.datasets.n170_decoding()

bp.decoding.generalization(dec["times"], dec["generalization"])

# %%
# Fixed colour scale
# --------------------

bp.decoding.generalization(dec["times"], dec["generalization"], vlim=(0.2, 0.8))
