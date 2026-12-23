"""
templates_gfp
=============
"""

from demo import cars, cluster, faces, noisy, templates

import brainplot as bp

bp.microstate.templates_gfp(faces, {"From faces": templates, "From cars": cluster(cars, 4)}, window_ms=(0, 600))

# %%
# Three to six states
# ---------------------

bp.microstate.templates_gfp(faces, {f"K = {k}": cluster(faces, k) for k in (3, 4, 5, 6)}, window_ms=(0, 600))

# %%
# Six solutions, matched to a reference
# ---------------------------------------

rough = {f"Noise {sd} µV": cluster(noisy(faces, sd), 4) for sd in (0.5, 1, 1.5, 2, 3, 4)}
bp.microstate.templates_gfp(faces, rough, reference=templates, correlation=True, window_ms=(0, 600))
