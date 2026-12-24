"""
Microstate templates
====================
"""

import brainplot as bp

ms = bp.datasets.n170_microstates()
templates = ms["face"][4]
info = ms["info"]

bp.microstate.templates(templates, info)

# %%
# Three to six states
# ---------------------

bp.microstate.templates(ms["face"], info)

# %%
# Correlation with a reference
# ------------------------------

bp.microstate.templates(
    {"Face": templates, "Car": ms["car"]},
    info,
    reference=templates,
    correlation=True,
)

# %%
# Named states
# --------------

bp.microstate.templates(
    templates, info, labels=["P1 and P2", "300–450 ms", "N170", "Late"]
)
