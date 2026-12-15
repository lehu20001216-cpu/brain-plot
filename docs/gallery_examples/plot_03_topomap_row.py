"""
Compare scalp maps on a shared scale
====================================

Pass one row per prepared map and match columns to the Info channel order.
The time labels are supplied in seconds. A separate Axes holds the colorbar.
"""

import matplotlib.pyplot as plt
import mne
import numpy as np

import brainplot as bp

channels = ["Fp1", "Fp2", "F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "O2"]
info = mne.create_info(channels, 250, "eeg")
info.set_montage("biosemi64")
anterior = np.array([-3.0, -2.5, -2.2, -3.1, -2.0, -0.5, -0.7, 0.1, 1.4, 0.5, 1.3, 1.0, 1.4])
posterior = np.array([-1.5, -1.2, -0.7, -0.4, 0.2, 0.7, 1.9, 1.1, 2.6, 4.0, 3.2, 2.3, 2.7])
values_uv = np.vstack([anterior, 0.37 * anterior + 0.55 * posterior, posterior])

with bp.house_context():
    fig, panels = plt.subplots(
        1,
        3,
        figsize=(89 / 25.4, 34 / 25.4),
        dpi=300,
        layout="constrained",
    )
    cax = panels[-1].inset_axes([1.10, 0.12, 0.08, 0.76])
    bp.plot_topomap_row(
        values_uv,
        info=info,
        times=[0.12, 0.22, 0.32],
        unit="uV",
        axes=panels,
        cax=cax,
        group_title="Synthetic scalp topographies",
    )
    plt.show()
