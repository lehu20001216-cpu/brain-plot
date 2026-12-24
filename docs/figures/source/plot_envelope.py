"""
Source activity envelope
========================

Mean and min-max range across ``fsaverage`` cortical vertices (Face minus Car,
39 people, dSPM).
"""

import brainplot as bp

stc = bp.datasets.n170_source()["surface"]

bp.source.envelope(stc, ylabel="dSPM")
