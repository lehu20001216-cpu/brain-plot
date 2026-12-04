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

with bp.house_context():
    fig, ax = plt.subplots(figsize=(89 / 25.4, 66 / 25.4), dpi=300, layout="constrained")
    cax = ax.inset_axes([1.03, 0.20, 0.025, 0.60])
    bp.plot_cluster_raster(statistic, times=times, channels=channels, sig_mask=mock_mask, ax=ax, cax=cax)
    ax.set_title("Synthetic cluster raster", loc="left")
    plt.show()
