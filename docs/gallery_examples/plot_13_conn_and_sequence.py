"""
Connectivity matrices, state sequences, and slide helpers
=========================================================

Demonstrates ``bp.conn()`` (matrix and circular connectogram), ``bp.sequence()``
(occupancy and transitions), and slide helpers ``bp.segment()`` and
``bp.state_colour()``.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import brainplot as bp

rng = np.random.default_rng(505)
labels = ["Fz", "Cz", "Pz", "Oz", "F3", "F4"]
raw = rng.uniform(-0.7, 0.9, size=(6, 6))
conn_mat = 0.5 * (raw + raw.T)
np.fill_diagonal(conn_mat, 1.0)

templates = np.eye(4)
samples = np.repeat(templates.T, 15, axis=1)
seg_idx = bp.segment(samples, templates, sfreq=100.0, min_ms=20.0, sensitive=True)
state_seq = [f"S{i + 1}" for i in seg_idx]

with bp.house_context():
    fig, axes = plt.subplots(1, 3, figsize=(183 / 25.4, 58 / 25.4), dpi=200, layout="constrained")
    bp.conn(conn_mat, labels=labels, kind="matrix", threshold=0.25, ax=axes[0])
    axes[0].set_title("A. Connectivity Matrix", loc="left")

    bp.conn(conn_mat, labels=labels, kind="circle", threshold=0.35, ax=axes[1])
    axes[1].set_title("B. Circular Connectogram", loc="left")

    bp.sequence(state_seq, kind="occupancy", ax=axes[2])
    axes[2].set_title("C. State Occupancy", loc="left")
    plt.show()
