"""
Q-Q plot
========

Response times of 73 correct Face trials from one ERP CORE N170 participant against a normal distribution.
"""

import brainplot as bp

_, rts = bp.datasets.n170_trials()

bp.behavior.qq(rts * 1000, ylabel="Response time (ms)")
