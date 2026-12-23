"""
Source time courses
===================

Right fusiform gyrus vertices (``fusiform-rh`` from ``fsaverage`` ``aparc``)
with their mean on top (Face minus Car, 39 people, dSPM).
"""

import brainplot as bp

source = bp.datasets.n170_source()
stc = source["surface"]

bp.source.traces(stc.data[source["fusiform"]], times=stc.times, ylabel="dSPM")

# %%
# Peak vertex of four cortical regions
# --------------------------------------

bp.source.traces(
    stc.data[list(source["peaks"].values())],
    times=stc.times,
    labels=list(source["peaks"]),
    ylabel="dSPM",
)
