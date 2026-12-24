"""
Confusion matrix
================

Four-class decoding on mean N170 amplitude (110-150 ms, 5-fold GroupKFold
across 39 people). Values are shares of each true class.
"""

import brainplot as bp

dec = bp.datasets.n170_decoding()

bp.decoding.confusion(dec["confusion"], labels=dec["labels"])
