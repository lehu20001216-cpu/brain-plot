"""
Display prepared time-frequency power
=====================================

The values below represent a synthetic dB matrix of shape frequency by time.
The plotter does not transform or baseline-correct its input. Use
``measure="itc"`` for a prepared matrix of dimensionless fractions.
"""

import matplotlib.pyplot as plt
import numpy as np

import brainplot as bp

times = np.linspace(-0.3, 0.65, 120)  # seconds
freqs = np.linspace(4, 36, 48)  # Hertz
t, f = np.meshgrid(times, freqs)
theta = 3.2 * np.exp(-0.5 * (((t - 0.16) / 0.09) ** 2 + ((f - 6) / 2.1) ** 2))
alpha = 2.8 * np.exp(-0.5 * (((t - 0.34) / 0.12) ** 2 + ((f - 11) / 2.9) ** 2))
power_db = theta - alpha

fig, (ax, cax) = plt.subplots(
    1, 2, figsize=(6.3, 3.05), width_ratios=(1, 0.045), layout="constrained",
)
bp.plot_tfr(power_db, times=times, freqs=freqs, unit="dB", ax=ax, cax=cax)
ax.set_title("Synthetic power change", loc="left")
plt.show()
