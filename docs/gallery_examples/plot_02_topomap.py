"""
Map one scalp window
====================

Pick a center and a window width in seconds. Here 0.32 s and a 0.08 s
width average the available samples from 280 to 360 ms.
"""

import matplotlib.pyplot as plt
import mne
import numpy as np

import brainplot as bp

channels = ["Fp1", "Fp2", "F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "O2"]
info = mne.create_info(channels, 250, "eeg")
info.set_montage("biosemi64")
times = np.arange(-50, 151) / 250
weights = np.array([-1.5, -1.2, -0.7, -0.4, 0.2, 0.7, 1.9, 1.1, 2.6, 4.0, 3.2, 2.3, 2.7])
p3 = np.exp(-0.5 * ((times - 0.32) / 0.075) ** 2)
evoked = mne.EvokedArray(weights[:, None] * p3 * 1e-6, info, tmin=times[0], verbose=False)

with bp.house_context():
    fig, ax = plt.subplots(figsize=(42 / 25.4, 42 / 25.4), dpi=300, layout="constrained")
    bp.plot_topomap(evoked, time=0.32, average=0.08, ax=ax)
    ax.set_title("Synthetic P3 scalp window", loc="left")
    plt.show()
