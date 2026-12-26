"""
Templates with the field power they explain
===========================================
"""

import brainplot as bp

ms = bp.datasets.n170_microstates()
templates = ms["face"][4]
faces = bp.datasets.n170_average()["Face"]

bp.microstate.templates_gfp(
    {"From faces": templates, "From cars": ms["car"]},
    faces,
    windows=(0.0, 0.6),
)

# %%
# Three to six states
# ---------------------

bp.microstate.templates_gfp(
    {f"K = {k}": maps for k, maps in ms["face"].items()},
    faces,
    windows=(0.0, 0.6),
)

# %%
# Six steps of response time, matched to a reference
# ----------------------------------------------------

bp.microstate.templates_gfp(
    ms["speeds"],
    faces,
    reference=templates,
    correlation=True,
    windows=(0.0, 0.6),
)
