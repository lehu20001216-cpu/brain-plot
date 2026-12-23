"""
Templates with the field power they explain
===========================================
"""

from demo import cars, cluster, faces, speeds, templates

import brainplot as bp

bp.microstate.templates_gfp(
    faces,
    {"From faces": templates, "From cars": cluster(cars, 4)},
    window_ms=(0, 600),
)

# %%
# Three to six states
# ---------------------

bp.microstate.templates_gfp(
    faces,
    {f"K = {k}": cluster(faces, k) for k in (3, 4, 5, 6)},
    window_ms=(0, 600),
)

# %%
# Six steps of response time, matched to a reference
# ----------------------------------------------------

solutions = {name: cluster(evoked, 4) for name, evoked in speeds.items()}
bp.microstate.templates_gfp(
    faces, solutions, reference=templates, correlation=True, window_ms=(0, 600)
)
