"""
Compare real cue-evoked ERP conditions with a confidence band
=============================================================

Real 64-channel human EEG from the PhysioNet EEGBCI Motor Imagery dataset
(subjects S001--S004) comparing Rest, Left Fist Imagery, and Right Fist Imagery
over central-parietal electrodes (Pz, CPz, Cz) with pointwise standard-error
ribbons and shaded N1/P3 component windows via ``bp.erp.plot()``.
"""

import matplotlib.pyplot as plt

import brainplot as bp
from examples.real_eeg_data import load_real_eeg_fixture

d = load_real_eeg_fixture()
conditions = {
    "Rest": d["ev_rest"],
    "Left Imagery": d["ev_left"],
    "Right Imagery": d["ev_right"],
}

with bp.house_context():
    fig, ax = plt.subplots(figsize=(89 / 25.4, 60 / 25.4), dpi=300, layout="constrained")
    bp.erp.plot(
        conditions,
        kind="waveform",
        picks=["Pz", "CPz", "Cz"],
        band="se",
        windows=[(0.10, 0.18, "N1"), (0.30, 0.45, "P3")],
        roi_label="Cz, CPz, Pz",
        ax=ax,
    )
    ax.set_title("Cue-evoked ERP (PhysioNet EEGBCI, N=4)", loc="left")
    plt.show()
