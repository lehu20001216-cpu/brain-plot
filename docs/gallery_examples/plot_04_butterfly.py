"""
Overlay all 64 real EEG channels with GFP
=========================================

Uses ``bp.microstate.plot(..., kind="butterfly", show_gfp=True)`` on real
Eyes-Closed resting-state 64-channel EEG (PhysioNet EEGBCI S001, 2--20 Hz) to
inspect multichannel spatial spread alongside the Global Field Power envelope.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

import brainplot as bp

if "__file__" in globals():
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

from examples.real_eeg_data import load_real_eeg_fixture  # noqa: E402

d = load_real_eeg_fixture()

with bp.house_context():
    fig, ax = plt.subplots(figsize=(89 / 25.4, 58 / 25.4), dpi=300, layout="constrained")
    bp.microstate.plot(d["ev_ms_ec"], kind="butterfly", show_gfp=True, ax=ax)
    ax.set_title("Eyes-Closed 64-ch butterfly + GFP (EEGBCI S001)", loc="left")
    plt.show()
