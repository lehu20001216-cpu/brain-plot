"""
Compare house-style presets on real EEG data
============================================

Demonstrates ``bp.theme()`` / ``bp.house_context()`` style presets
(``"brain-paper"``, ``"nature"``, ``"cell"``) side-by-side on the same real
PhysioNet EEGBCI cue-evoked ERP without mutating global Matplotlib ``rcParams``.
"""

import matplotlib.pyplot as plt

import brainplot as bp
from examples.real_eeg_data import load_real_eeg_fixture

d = load_real_eeg_fixture()
conditions = {"Rest": d["ev_rest"], "Left Imagery": d["ev_left"], "Right Imagery": d["ev_right"]}

fig, axes = plt.subplots(1, 3, figsize=(183 / 25.4, 56 / 25.4), dpi=200, layout="constrained")
for ax, preset in zip(axes, ("brain-paper", "nature", "cell")):
    with bp.theme(preset):
        bp.erp.plot(
            conditions,
            kind="waveform",
            picks=["Pz", "CPz"],
            band="se",
            windows=[(0.30, 0.45, "P3")],
            ax=ax,
            style=preset,
        )
        ax.set_title(f'style="{preset}"', loc="left")
plt.show()
