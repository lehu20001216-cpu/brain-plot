"""
Templates, butterfly and sequence
=================================
"""

import brainplot as bp

ms = bp.datasets.n170_microstates()
templates = ms["face"][4]
evokeds = bp.datasets.n170_average()
two = {"Face": evokeds["Face"], "Car": evokeds["Car"]}

bp.microstate.templates_butterfly_ribbon(templates, two, windows=(0.0, 0.6))

# %%
# One person, averages of more and more trials, each with its own templates
# ----------------------------------------------------------------------------

trials, _ = bp.datasets.n170_trials()
averages = {
    "10 trials": trials[:10].average(),
    "30 trials": trials[:30].average(),
    "73 trials": trials.average(),
}
maps = ms["trials"]
trial_templates = {
    "10 trials": maps[10],
    "30 trials": maps[30],
    "73 trials": maps[73],
}
bp.microstate.templates_butterfly_ribbon(
    trial_templates,
    averages,
    reference=templates,
    windows=(0.0, 0.6),
)

# %%
# The same, maps above the global field power
# ---------------------------------------------

bp.microstate.templates_butterfly_ribbon(
    trial_templates,
    averages,
    reference=templates,
    windows=(0.0, 0.6),
    layout="stacked",
)

# %%
# One condition
# ---------------

bp.microstate.templates_butterfly_ribbon(
    templates, {"Face": evokeds["Face"]}, windows=(0.0, 0.6)
)

# %%
# Six steps of response time
# ----------------------------

bp.microstate.templates_butterfly_ribbon(
    templates, bp.datasets.n170_speeds(), windows=(0.0, 0.6)
)
