"""
Decoding over time
==================

Cross-subject Face vs Car ROC AUC (5-fold GroupKFold across 39 people).
"""

import brainplot as bp

dec = bp.datasets.n170_decoding()
times = dec["times"]

bp.decoding.decoding(times, dec["face_car"].mean(axis=0), chance=0.5)

# %%
# Significant times from permutation testing
# --------------------------------------------
#
# 200 within-subject label-swap permutations using the maximum mean AUC across
# time points (family-wise error rate p < 0.05).

bp.decoding.decoding(
    times,
    dec["face_car"].mean(axis=0),
    chance=0.5,
    mask=dec["face_car_sig"],
)

# %%
# Two contrasts compared
# ------------------------

bp.decoding.decoding(
    {
        "Face vs Car": dec["face_car"].mean(axis=0),
        "Scrambled face vs car": dec["scrambled"].mean(axis=0),
    },
    times=times,
    chance=0.5,
)
