"""
Compare ERP conditions with a confidence band
=============================================

Realistic 64-channel synthetic ERP across three task conditions (Go, NoGo,
Oddball) showing N2 and P3 components with pointwise 95% Student t intervals.
"""

import matplotlib.pyplot as plt
import mne
import numpy as np

import brainplot as bp

rng = np.random.default_rng(7)
montage = mne.channels.make_standard_montage("biosemi64")
info = mne.create_info(montage.ch_names[:64], sfreq=250.0, ch_types="eeg")
info.set_montage(montage)
times = np.linspace(-0.2, 0.8, 251)  # seconds
pos = np.array([info["chs"][i]["loc"][:3] for i in range(64)])
w_n2 = np.exp(-np.sum((pos - pos[montage.ch_names.index("Fz")]) ** 2, axis=1) / 0.0045)
w_p3 = np.exp(-np.sum((pos - pos[montage.ch_names.index("Pz")]) ** 2, axis=1) / 0.0055)

conditions = {}
for ci, (cond, n2_uV, p3_uV) in enumerate([("Go", -3.2, 5.4), ("NoGo", -5.1, 7.6), ("Oddball", -4.2, 9.2)]):
    subjects = []
    for si in range(8):
        shift = (si - 3.5) * 0.25
        signal = (
            np.outer(w_n2, (n2_uV + 0.4 * shift) * 1e-6 * np.exp(-0.5 * ((times - 0.24) / 0.035) ** 2))
            + np.outer(w_p3, (p3_uV + 0.6 * shift) * 1e-6 * np.exp(-0.5 * ((times - 0.41) / 0.055) ** 2))
            + rng.normal(0.0, 0.5e-6, size=(64, len(times)))
        )
        subjects.append(mne.EvokedArray(signal, info, tmin=times[0], verbose=False))
    conditions[cond] = subjects

with bp.house_context():
    fig, ax = plt.subplots(figsize=(89 / 25.4, 60 / 25.4), dpi=300, layout="constrained")
    bp.plot_erp_waveform(
        conditions,
        picks=["Fz", "Cz", "Pz"],
        band="ci95",
        windows=[(0.20, 0.28, "N2"), (0.35, 0.48, "P3")],
        ax=ax,
    )
    ax.set_title("64-channel synthetic ERP (Go / NoGo / Oddball)", loc="left")
    plt.show()
