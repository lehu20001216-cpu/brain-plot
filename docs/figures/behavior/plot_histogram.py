"""
Histogram
=========

Response times of 73 correct Face trials from one ERP CORE N170 participant.
"""

import brainplot as bp

_, rts = bp.datasets.n170_trials()
rt_ms = rts * 1000

bp.behavior.histogram(rt_ms, xlabel="Response time (ms)")
