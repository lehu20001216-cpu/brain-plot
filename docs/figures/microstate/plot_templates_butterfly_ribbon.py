"""
Templates, butterfly and sequence
=================================
"""

from demo import cluster, faces, speeds, templates, trials, two

import brainplot as bp

bp.microstate.templates_butterfly_ribbon(two, templates, windows=(0.0, 0.6))

# %%
# One person, averages of more and more trials, each with its own templates
# ----------------------------------------------------------------------------

averages = {f"{n} trials": trials[:n].average() for n in (10, 30, 73)}
bp.microstate.templates_butterfly_ribbon(
    averages,
    {name: cluster(ev, 4) for name, ev in averages.items()},
    reference=templates,
    windows=(0.0, 0.6),
)

# %%
# The same, maps above the global field power
# ---------------------------------------------

bp.microstate.templates_butterfly_ribbon(
    averages,
    {name: cluster(ev, 4) for name, ev in averages.items()},
    reference=templates,
    windows=(0.0, 0.6),
    layout="stacked",
)

# %%
# One condition
# ---------------

bp.microstate.templates_butterfly_ribbon(
    {"Face": faces}, templates, windows=(0.0, 0.6)
)

# %%
# Six steps of response time
# ----------------------------

bp.microstate.templates_butterfly_ribbon(speeds, templates, windows=(0.0, 0.6))
