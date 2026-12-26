"""
Source envelope with sensor waveform
====================================

Cortical dSPM envelope (Face minus Car) beside the PO7/PO8/P7/P8 ERP waveforms
(39 people).
"""

import brainplot as bp

stc = bp.datasets.n170_source()["surface"]
evokeds = bp.datasets.n170_average()
two = {"Face": evokeds["Face"], "Car": evokeds["Car"]}

disp = bp.source.envelope_waveform(
    stc,
    two,
    picks=["PO7", "PO8", "P7", "P8"],
    mask_window=(0.11, 0.15),
    mask_title="N170",
)
disp.fig.axes[0].set_ylabel("dSPM")
disp
