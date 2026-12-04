"""
Overlay EEG channels in a butterfly plot
=========================================

This example passes channel-by-time arrays in microvolts. The dark overlay
is the population standard deviation across channels at each time point.
"""

import matplotlib.pyplot as plt
import numpy as np

import brainplot as bp

times = np.linspace(-0.2, 0.6, 201)  # seconds
early = np.exp(-0.5 * ((times - 0.14) / 0.045) ** 2)
late = np.exp(-0.5 * ((times - 0.33) / 0.083) ** 2)
weights = np.linspace(-2.2, 3.8, 11)
eeg_uv = weights[:, None] * late - weights[::-1, None] * early * 0.52
eeg_uv += 0.12 * np.sin(2 * np.pi * 8 * times + weights[:, None])

with bp.house_context():
    fig, ax = plt.subplots(figsize=(89 / 25.4, 48 / 25.4), dpi=300, layout="constrained")
    bp.plot_butterfly(eeg_uv, times=times, unit="uV", show_gfp=True, ax=ax)
    ax.set_title("Synthetic channel traces and GFP", loc="left")
    plt.show()
