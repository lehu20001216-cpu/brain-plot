"""
Subject-level EEG metrics: behavior, distributions, stats, and grammar
======================================================================

Demonstrates ``bp.behavior.plot()`` (raincloud, ECDF distribution, grammar) and
``bp.stats.plot()`` (paired / scatter) using real subject-level alpha power and
motor-imagery ERD metrics extracted from PhysioNet EEGBCI subjects S001--S004.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import brainplot as bp

if "__file__" in globals():
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

from examples.real_eeg_data import load_real_eeg_fixture  # noqa: E402

d = load_real_eeg_fixture()
# Per-channel resting alpha power (dB) across 64 real electrodes for Eyes Closed vs Eyes Open
alpha_mask = (d["psd_freqs"] >= 8.0) & (d["psd_freqs"] <= 12.5)
ch_alpha_ec = 10.0 * np.log10(np.maximum(d["psd_ec"][:, :, alpha_mask].mean(axis=(0, 2)), 1e-20))
ch_alpha_eo = 10.0 * np.log10(np.maximum(d["psd_eo"][:, :, alpha_mask].mean(axis=(0, 2)), 1e-20))
df_alpha = pd.DataFrame(
    {
        "Condition": ["Eyes Closed"] * len(ch_alpha_ec) + ["Eyes Open"] * len(ch_alpha_eo),
        "Alpha_dB": np.concatenate([ch_alpha_ec, ch_alpha_eo]),
    }
)
df_corr = pd.DataFrame(
    {
        "EC_Alpha_dB": ch_alpha_ec,
        "EO_Alpha_dB": ch_alpha_eo,
        "Region": ["Posterior" if c.startswith(("O", "P")) else "Anterior/Central" for c in d["ch_names"]],
    }
)

with bp.house_context():
    fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 118 / 25.4), dpi=200, layout="constrained")

    bp.behavior.plot(df_alpha, x="Condition", y="Alpha_dB", kind="raincloud", ax=axes[0, 0])
    axes[0, 0].set_title("A. Channel Alpha Power (EC vs. EO)", loc="left")

    bp.behavior.plot(df_alpha, value="Alpha_dB", group="Condition", kind="ecdf", ax=axes[0, 1])
    axes[0, 1].set_title("B. Empirical CDF of Alpha Power", loc="left")

    bp.stats.plot(df_corr, x="EO_Alpha_dB", y="EC_Alpha_dB", kind="scatter", ax=axes[1, 0])
    axes[1, 0].set_title("C. Eyes Open vs. Eyes Closed Correlation", loc="left")

    bp.behavior.plot(
        df_corr,
        x="EO_Alpha_dB",
        y="EC_Alpha_dB",
        hue="Region",
        kind="grammar",
        geom="point",
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("D. Posterior vs. Anterior Alpha (Grammar)", loc="left")

    plt.show()
