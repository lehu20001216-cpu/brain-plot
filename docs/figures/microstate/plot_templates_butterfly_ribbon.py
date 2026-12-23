"""
Templates, butterfly and sequence
=================================
"""

from demo import cluster, faces, speeds, templates, trials, two

import brainplot as bp

bp.microstate.templates_butterfly_ribbon(two, templates, window_ms=(0, 600))

# %%
# One person, averages of more and more trials, each with its own templates
# ----------------------------------------------------------------------------

averages = {f"{n} trials": trials[:n].average() for n in (10, 30, 73)}
bp.microstate.templates_butterfly_ribbon(
    averages,
    {name: cluster(ev, 4) for name, ev in averages.items()},
    reference=templates,
    window_ms=(0, 600),
)

# %%
# The same, maps above the global field power
# ---------------------------------------------

bp.microstate.templates_butterfly_ribbon(
    averages,
    {name: cluster(ev, 4) for name, ev in averages.items()},
    reference=templates,
    window_ms=(0, 600),
    layout="stacked",
)

# %%
# One condition
# ---------------

bp.microstate.templates_butterfly_ribbon(
    {"Face": faces}, templates, window_ms=(0, 600)
)

# %%
# Six steps of response time
# ----------------------------

bp.microstate.templates_butterfly_ribbon(speeds, templates, window_ms=(0, 600))
