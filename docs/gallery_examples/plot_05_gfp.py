"""
Shade Global Field Power by real EEG microstates
================================================

Back-fits k=4 polarity-invariant microstate templates (fitted on GFP peaks of
real Eyes-Closed PhysioNet EEGBCI S001 EEG) using ``bp.microstate.segment()``
and renders the color-coded GFP envelope with ``bp.microstate.plot(..., kind="gfp")``.
"""

import matplotlib.pyplot as plt

import brainplot as bp
from examples.real_eeg_data import load_real_eeg_fixture

d = load_real_eeg_fixture()
ev_ec = d["ev_ms_ec"]
labels = bp.microstate.segment(ev_ec.data, d["ms_templates"], d["sfreq"], min_ms=25.0, sensitive=False)

with bp.house_context():
    fig, ax = plt.subplots(figsize=(89 / 25.4, 58 / 25.4), dpi=300, layout="constrained")
    bp.microstate.plot(ev_ec, kind="gfp", labels=labels, ax=ax)
    ax.set_title("Resting-state GFP microstates (EEGBCI S001)", loc="left")
    plt.show()
