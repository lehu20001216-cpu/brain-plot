"""
Single brain slice
==================

Axial slice of the volumetric dSPM (Face minus Car, 39 people, 110-150 ms mean),
interpolated from a 7 mm grid to 2 mm voxels.
"""

import brainplot as bp

vol = bp.datasets.n170_source()["volume"]

bp.source.slice(vol, axis=2, colorbar_label="dSPM")

# %%
# Sagittal and thresholded
# --------------------------

bp.source.slice(vol, axis=0, threshold=1.5, colorbar_label="dSPM")
