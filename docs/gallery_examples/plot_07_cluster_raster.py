"""
Plot a cluster statistic and a supplied mask
============================================

This is a drawing example, not a cluster-permutation analysis. The outline
comes from an illustrative Boolean mask passed alongside the statistic.
"""

import matplotlib.pyplot as plt
import numpy as np

import brainplot as bp

times = np.linspace(-0.2, 0.6, 121)  # seconds
channels = ["Fz", "FCz", "Cz", "CPz", "Pz", "POz"]
t, row = np.meshgrid(times, np.arange(len(channels)))
positive = 4.6 * np.exp(-0.5 * (((t - 0.32) / 0.09) ** 2 + ((row - 3.7) / 1.35) ** 2))
negative = 2.1 * np.exp(-0.5 * (((t - 0.12) / 0.06) ** 2 + ((row - 1) / 1.15) ** 2))
statistic = positive - negative
mock_mask = (row >= 2) & (row <= 5) & (t >= 0.26) & (t <= 0.40)

fig, (ax, cax) = plt.subplots(
    1, 2, figsize=(6.3, 3.05), width_ratios=(1, 0.045), layout="constrained",
)
bp.plot_cluster_raster(statistic, times=times, channels=channels, sig_mask=mock_mask, ax=ax, cax=cax)
cax.set_ylabel("Statistic")
ax.set_title("Synthetic cluster raster", loc="left")
plt.show()
