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
averages = {f"{n} trials": trials[:n].average() for n in (10, 30, 73)}
trial_templates = {f"{n} trials": ms["trials"][n] for n in (10, 30, 73)}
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
