"""
Cortical source map
===================

dSPM estimate of the grand-average Face minus Car difference (39 people) on
``fsaverage``, averaged over 110-150 ms.
"""

import brainplot as bp

stc = bp.datasets.n170_source()["surface"]

bp.source.cortex(stc, windows=(0.11, 0.15), colorbar_label="dSPM")

# %%
# Lateral and medial views
# --------------------------

bp.source.cortex(
    stc,
    windows=(0.11, 0.15),
    views=("lateral", "medial"),
    colorbar_label="dSPM",
)

# %%
# Pial surface at the peak time
# -------------------------------

bp.source.cortex(stc, time=0.137, surface="pial", colorbar_label="dSPM")
