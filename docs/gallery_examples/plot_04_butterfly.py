"""
Overlay all 64 real EEG channels with GFP
=========================================

Uses ``bp.microstate.plot(..., kind="butterfly", show_gfp=True)`` on real
Eyes-Closed resting-state 64-channel EEG (PhysioNet EEGBCI S001, 2--20 Hz) to
inspect multichannel spatial spread alongside the Global Field Power envelope.
"""

import matplotlib.pyplot as plt

import brainplot as bp
from examples.real_eeg_data import load_real_eeg_fixture

d = load_real_eeg_fixture()

with bp.house_context():
    fig, ax = plt.subplots(figsize=(89 / 25.4, 58 / 25.4), dpi=300, layout="constrained")
    bp.microstate.plot(d["ev_ms_ec"], kind="butterfly", show_gfp=True, ax=ax)
    ax.set_title("Eyes-Closed 64-ch butterfly + GFP (EEGBCI S001)", loc="left")
    plt.show()
