"""
Behavior, distributions, statistical summaries, and grammar layers
==================================================================

Demonstrates ``bp.behavior()``, ``bp.distribution()``, ``bp.stats()``, and
``bp.grammar()`` with ``pandas.DataFrame`` inputs on Axes-level panels.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import brainplot as bp

rng = np.random.default_rng(404)
n = 24
df = pd.DataFrame(
    {
        "condition": ["Control"] * n + ["Patient"] * n,
        "rt_ms": np.concatenate([rng.normal(410, 35, n), rng.normal(465, 42, n)]),
        "p3_uv": np.concatenate([rng.normal(6.2, 1.4, n), rng.normal(4.1, 1.5, n)]),
    }
)

with bp.house_context():
    fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 118 / 25.4), dpi=200, layout="constrained")
    bp.behavior(df, x="condition", y="rt_ms", kind="raincloud", ax=axes[0, 0])
    axes[0, 0].set_title("A. Behavior Raincloud (bp.behavior)", loc="left")

    bp.distribution(df, value="rt_ms", group="condition", kind="ecdf", ax=axes[0, 1])
    axes[0, 1].set_title("B. ECDF Distribution (bp.distribution)", loc="left")

    bp.stats(
        {"effect": [0.42, -0.35, 0.68], "ci": [0.15, 0.18, 0.14], "label": ["N2", "P3", "RT"]},
        kind="forest",
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("C. Effect-Size Forest (bp.stats)", loc="left")

    bp.grammar(df, x="rt_ms", y="p3_uv", hue="condition", geom="point", ax=axes[1, 1])
    axes[1, 1].set_title("D. Grammar Layer (bp.grammar)", loc="left")
    plt.show()
