"""
Mixed-model predictions
=======================

The table of ``emmeans``, ``ggeffects`` or ``predict`` as R writes it. The numbers
here are made up.
"""

import pandas as pd

import brainplot as bp

pred = pd.DataFrame(
    {
        "task": ["met", "lit", "rep", "met", "lit", "rep"],
        "group": ["HWM", "HWM", "HWM", "LWM", "LWM", "LWM"],
        "emmean": [525.0, 560.0, 595.0, 575.0, 620.0, 670.0],
        "lower.CL": [505.0, 538.0, 570.0, 552.0, 596.0, 642.0],
        "upper.CL": [552.0, 590.0, 625.0, 605.0, 650.0, 706.0],
    }
)

bp.stats.sweep(pred, ylabel="Response time (ms)")
