"""
waveform_topomap
================
"""

from demo import crossed, delays, faces, roi, two

import brainplot as bp

bp.erp.waveform_topomap(two, picks=roi, window=(0.13, 0.20))

# %%
# Several components
# --------------------

bp.erp.waveform_topomap(two, picks=roi, windows=[(0.08, 0.12, "P1"), (0.13, 0.20, "N170"), (0.25, 0.35, "P2")])

# %%
# One condition
# ---------------

bp.erp.waveform_topomap({"Face": faces}, picks=roi, window=(0.13, 0.20))

# %%
# Two factors
# -------------

bp.erp.waveform_topomap(crossed, picks=roi, window=(0.13, 0.20))

# %%
# Six conditions
# ----------------

bp.erp.waveform_topomap(delays, picks=roi, window=(0.13, 0.20))
