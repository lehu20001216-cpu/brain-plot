"""
Microstate templates
====================
"""

from demo import cars, cluster, faces, info, templates

import brainplot as bp

bp.microstate.templates(templates, info)

# %%
# Three to six states
# ---------------------

solutions = {k: cluster(faces, k) for k in (3, 4, 5, 6)}
bp.microstate.templates(solutions, info)

# %%
# Correlation with a reference
# ------------------------------

bp.microstate.templates(
    {"Face": templates, "Car": cluster(cars, 4)},
    info,
    reference=templates,
    correlation=True,
)

# %%
# Named states
# --------------

bp.microstate.templates(templates, info, labels=["P1", "N170", "P2", "Late"])
