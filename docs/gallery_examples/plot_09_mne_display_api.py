"""
Polymorphic bp.plot(), Display fluent chaining, and theme isolation
===================================================================

Demonstrates top-level polymorphic ``bp.plot()`` auto-dispatch on real
PhysioNet EEGBCI MNE objects (``Evoked``, ``AverageTFR``), fluent annotations
via ``Display.add_window()`` and ``Display.caption()``, and isolated styling
with ``bp.theme()``.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

import brainplot as bp

if "__file__" in globals():
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

from examples.real_eeg_data import load_real_eeg_fixture  # noqa: E402

d = load_real_eeg_fixture()

with bp.house_context("nature", palette="contrast"):
    fig, axes = plt.subplots(1, 3, figsize=(183 / 25.4, 58 / 25.4), dpi=200, layout="constrained")

    # 1. Auto-dispatch condition dict of Evoked -> ERP waveform + fluent add_window()
    disp = (
        bp.plot(
            {"Rest": d["ev_rest"], "Left Imagery": d["ev_left"]},
            picks=["Pz", "CPz"],
            band="se",
            ax=axes[0],
        )
        .add_window(0.30, 0.45, label="P3")
        .caption("Real EEGBCI cue-evoked ERP")
    )
    axes[0].set_title("A. bp.plot(evoked_dict) + add_window()", loc="left")

    # 2. Auto-dispatch Evoked with time= -> scalp topomap
    bp.plot(d["grand_left"], time=0.36, average=0.04, ax=axes[1])
    axes[1].set_title("B. bp.plot(evoked, time=0.36)", loc="left")

    # 3. Auto-dispatch AverageTFR -> time-frequency power
    cax = axes[2].inset_axes([1.02, 0.18, 0.035, 0.64])
    bp.plot(d["tfr_right"], picks=["C3"], unit="dB", ax=axes[2], cax=cax)
    axes[2].set_title("C. bp.plot(AverageTFR)", loc="left")

    plt.show()
