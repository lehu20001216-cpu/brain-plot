"""
Waveforms with scalp maps
=========================

The maps show the mean of the shaded window.
"""

import brainplot as bp

evokeds = bp.datasets.n170_average()
two = {"Face": evokeds["Face"], "Car": evokeds["Car"]}
roi = ["PO7", "PO8", "P7", "P8"]
bp.erp.waveform_topomap(two, picks=roi, windows=(0.13, 0.20))

# %%
# Several components
# --------------------

bp.erp.waveform_topomap(
    two,
    picks=roi,
    windows=[(0.08, 0.12, "P1"), (0.13, 0.20, "N170"), (0.25, 0.35, "P2")],
)

# %%
# One condition
# ---------------

bp.erp.waveform_topomap(
    {"Face": evokeds["Face"]}, picks=roi, windows=(0.13, 0.20)
)

# %%
# Two factors
# -------------

crossed = {
    "Face/Intact": evokeds["Face"],
    "Car/Intact": evokeds["Car"],
    "Face/Scrambled": evokeds["Scrambled face"],
    "Car/Scrambled": evokeds["Scrambled car"],
}
bp.erp.waveform_topomap(crossed, picks=roi, windows=(0.13, 0.20))

# %%
# Six steps of response time
# ----------------------------

bp.erp.waveform_topomap(
    bp.datasets.n170_speeds(), picks=roi, windows=(0.13, 0.20)
)
