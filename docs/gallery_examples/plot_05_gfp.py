"""
Visualize global field power (GFP)
==================================

GFP is the population standard deviation across selected channels at each
sample. This uses synthetic channel data rather than a precomputed GFP trace.
"""

import matplotlib.pyplot as plt
import numpy as np

import brainplot as bp

times = np.linspace(-0.2, 0.6, 201)  # seconds
early = 2.1 * np.exp(-0.5 * ((times - 0.14) / 0.04) ** 2)
late = 3.9 * np.exp(-0.5 * ((times - 0.34) / 0.075) ** 2)
weights = np.linspace(-1, 1, 8)
eeg_uv = weights[:, None] * (early + late)
eeg_uv += 0.10 * np.cos(2 * np.pi * 9 * times + weights[:, None])

fig, ax = plt.subplots(figsize=(6.3, 2.8), layout="constrained")
bp.plot_gfp(eeg_uv, times=times, unit="uV", ax=ax)
ax.set_title("Synthetic global field power", loc="left")
plt.show()
