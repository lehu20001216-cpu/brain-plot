"""
templates_butterfly_ribbon
==========================
"""

from demo import cluster, delays, faces, noisy, templates, two

import brainplot as bp

bp.microstate.templates_butterfly_ribbon(two, templates, window_ms=(0, 600))

# %%
# Averages of more and more trials, each with its own templates
# ---------------------------------------------------------------

averages = {f"{n} trials": noisy(faces, 3 / n**0.5, seed=n) for n in (2, 4, 8)}
bp.microstate.templates_butterfly_ribbon(
    averages, {name: cluster(ev, 4) for name, ev in averages.items()}, reference=templates, window_ms=(0, 600)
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

bp.microstate.templates_butterfly_ribbon({"Face": faces}, templates, window_ms=(0, 600))

# %%
# Six conditions
# ----------------

bp.microstate.templates_butterfly_ribbon(delays, templates, window_ms=(0, 600))
