"""
PSD spectra, band topomaps, and MVPA decoding
=============================================

Demonstrates ``bp.psd()``, ``bp.plot_psd()``, ``bp.plot_psd_topomap()``,
``bp.mvpa()``, ``bp.plot_mvpa_timecourse()``, and
``bp.plot_mvpa_generalization()`` on synthetic EEG data.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

import brainplot as bp

rng = np.random.default_rng(202)
montage = mne.channels.make_standard_montage("biosemi64")
info = mne.create_info(montage.ch_names[:16], sfreq=200.0, ch_types="eeg")
info.set_montage(montage)

freqs = np.linspace(1.0, 40.0, 80)
psd_ec = 1e-11 / (freqs**1.1) + 5e-12 * np.exp(-0.5 * ((freqs - 10.0) / 1.4) ** 2)
psd_eo = 1e-11 / (freqs**1.1) + 1.5e-12 * np.exp(-0.5 * ((freqs - 10.0) / 1.4) ** 2)
alpha_topo = rng.uniform(0.5, 2.5, size=16)

times = np.linspace(-0.1, 0.6, 36)
scores = 0.5 + 0.24 * np.exp(-0.5 * ((times - 0.26) / 0.07) ** 2)
sem = np.full_like(times, 0.025)
sig_mask = times > 0.14
gen = 0.5 + 0.22 * np.exp(-0.5 * (((times[:, None] - times[None, :]) / 0.08) ** 2))

with bp.house_context():
    fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 118 / 25.4), dpi=200, layout="constrained")
    bp.psd(
        freqs,
        np.vstack([psd_ec, psd_eo]),
        labels=["Eyes Closed", "Eyes Open"],
        bands=True,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("A. Power Spectral Density (bp.psd)", loc="left")

    bp.plot_psd_topomap(alpha_topo, info, band_label="Alpha (8–12 Hz)", ax=axes[0, 1])

    bp.mvpa(times, scores, sem=sem, chance=0.5, sig_mask=sig_mask, metric="AUC", ax=axes[1, 0])
    axes[1, 0].set_title("C. MVPA Decoding Time-Course (bp.mvpa)", loc="left")

    bp.plot_mvpa_generalization(times, gen, chance=0.5, metric="AUC", ax=axes[1, 1])
    axes[1, 1].set_title("D. Temporal Generalization", loc="left")
    plt.show()
