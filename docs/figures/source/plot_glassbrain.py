"""
Glass brain projection
======================

Volumetric dSPM of the Face minus Car difference (39 people, 110-150 ms mean),
interpolated from a 7 mm grid to 2 mm voxels.
"""

import brainplot as bp

vol = bp.datasets.n170_source()["volume"]

bp.source.glassbrain(vol, colorbar_label="dSPM")

# %%
# Four views
# ------------

bp.source.glassbrain(vol, display_mode="lyrz", colorbar_label="dSPM")
