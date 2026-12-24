"""
Orthogonal brain slices
=======================

Volumetric dSPM of the Face minus Car difference (39 people, 110-150 ms mean)
on the MNI template, interpolated from a 7 mm grid to 2 mm voxels.
"""

import brainplot as bp

vol = bp.datasets.n170_source()["volume"]

bp.source.ortho(vol, colorbar_label="dSPM")

# %%
# Higher threshold
# ------------------

bp.source.ortho(vol, threshold=2.0, colorbar_label="dSPM")
