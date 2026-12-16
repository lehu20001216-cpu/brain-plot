"""
Single-trial ERP image, source time courses, and neuroimaging slices
====================================================================

Demonstrates ``bp.erp_image()`` / ``bp.plot_erp_image()``, ``bp.source()`` /
``bp.plot_source()``, and ``bp.neuro_map()`` / ``bp.plot_neuro_map()`` in-process
without requiring optional 3-D backends.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import brainplot as bp

rng = np.random.default_rng(303)
times = np.linspace(-0.2, 0.8, 101)
n_trials = 30
rt = rng.uniform(0.25, 0.55, size=n_trials)
trials = np.array([4.5 * np.exp(-0.5 * ((times - r) / 0.05) ** 2) + rng.normal(0, 0.8, len(times)) for r in rt])

rois = np.vstack(
    [
        2.5 * np.exp(-0.5 * ((times - 0.18) / 0.04) ** 2),
        3.2 * np.exp(-0.5 * ((times - 0.34) / 0.06) ** 2),
        1.8 * np.exp(-0.5 * ((times - 0.45) / 0.07) ** 2),
    ]
) + rng.normal(0, 0.15, (3, len(times)))

grid = np.linspace(-1.0, 1.0, 32)
xx, yy, zz = np.meshgrid(grid, grid, grid, indexing="ij")
vol = np.exp(-((xx - 0.25) ** 2 + (yy + 0.1) ** 2 + zz**2) / 0.12) - 0.6 * np.exp(
    -((xx + 0.35) ** 2 + (yy - 0.25) ** 2 + zz**2) / 0.10
)

with bp.house_context():
    fig, axes = plt.subplots(1, 3, figsize=(183 / 25.4, 58 / 25.4), dpi=200, layout="constrained")
    bp.erp_image(trials, times=times, unit="uV", sort_by=rt, sigma=1.0, ax=axes[0])
    axes[0].set_title("A. Sorted ERP Image", loc="left")

    bp.source(rois, times=times, labels=["V1", "IPS", "PFC"], ax=axes[1])
    axes[1].set_title("B. Source ROI Time Courses", loc="left")

    bp.neuro_map(vol, axis=2, threshold=0.15, ax=axes[2])
    axes[2].set_title("C. Axial Neuroimaging Slice", loc="left")
    plt.show()
