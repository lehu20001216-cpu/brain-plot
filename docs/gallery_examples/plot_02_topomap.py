"""
Plot a real scalp topography and uncertainty map
================================================

Uses ``bp.topo.plot()`` on real PhysioNet EEGBCI 64-channel EEG to render both
a single time-window scalp topography (360 ms cue-evoked response) and an
across-subject uncertainty map (mean Imagery - Rest amplitude alongside
per-channel standard error).
"""

import matplotlib.pyplot as plt

import brainplot as bp
from examples.real_eeg_data import load_real_eeg_fixture

d = load_real_eeg_fixture()

with bp.house_context():
    fig, axes = plt.subplots(1, 2, figsize=(130 / 25.4, 62 / 25.4), dpi=300, layout="constrained")
    bp.topo.plot(
        d["topo_diff_mean_uv"],
        info=d["info"],
        uncertainty=d["topo_diff_se_uv"],
        kind="uncertainty",
        unit="uV",
        uncertainty_label="SE, N=4",
        axes=axes,
    )
    fig.suptitle("Imagery - Rest (300-450 ms) · PhysioNet EEGBCI", fontsize=8.5)
    plt.show()
