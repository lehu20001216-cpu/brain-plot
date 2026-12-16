"""
MNE-style direct API, Display fluent chaining, and theme isolation
==================================================================

Demonstrates direct in-process rendering with ``bp.erp()``, ``bp.topomap()``,
``bp.tfr()``, ``bp.microstate()``, and ``bp.cluster()`` returning
:class:`brainplot.Display`, fluent annotations via ``Display.add_window()`` and
``Display.caption()``, and isolated styling with ``bp.theme()``.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

import brainplot as bp

rng = np.random.default_rng(101)
montage = mne.channels.make_standard_montage("biosemi64")
info = mne.create_info(montage.ch_names[:16], sfreq=200.0, ch_types="eeg")
info.set_montage(montage)
times = np.linspace(-0.2, 0.6, 161)

std_data = 2.0e-6 * np.exp(-0.5 * ((times - 0.34) / 0.06) ** 2)[None, :] + rng.normal(0, 0.3e-6, (16, len(times)))
tgt_data = 5.2e-6 * np.exp(-0.5 * ((times - 0.36) / 0.06) ** 2)[None, :] + rng.normal(0, 0.3e-6, (16, len(times)))
ev_std = mne.EvokedArray(std_data, info, tmin=-0.2, verbose=False)
ev_tgt = mne.EvokedArray(tgt_data, info, tmin=-0.2, verbose=False)

with bp.theme("nature", palette="contrast"):
    disp = bp.erp({"Standard": ev_std, "Target": ev_tgt}, picks=info.ch_names[:4])
    disp.add_window(0.28, 0.44, label="P3").caption("Direct MNE-style ERP via bp.erp()")

with bp.house_context("nature", palette="contrast"):
    fig, axes = plt.subplots(1, 3, figsize=(183 / 25.4, 58 / 25.4), dpi=200, layout="constrained")
    bp.erp({"Standard": ev_std, "Target": ev_tgt}, picks=info.ch_names[:4], ax=axes[0]).add_window(
        0.28, 0.44, label="P3"
    )
    axes[0].set_title("A. bp.erp() + add_window()", loc="left")
    bp.topomap(ev_tgt, time=0.36, ax=axes[1])
    axes[1].set_title("B. bp.topomap() at 360 ms", loc="left")
    bp.microstate(ev_tgt, kind="butterfly", show_gfp=True, ax=axes[2])
    axes[2].set_title("C. bp.microstate() butterfly", loc="left")

disp.close()
plt.show()
