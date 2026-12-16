"""
Display real motor imagery time-frequency ERD/ERS
=================================================

Uses ``bp.tfr.plot(..., kind="power")`` on Morlet wavelet time-frequency power
from real PhysioNet EEGBCI Right Fist Motor Imagery at contralateral
sensorimotor electrode C3 (dB change relative to -400..-50 ms baseline),
showing mu (8--13 Hz) and beta (15--25 Hz) event-related desynchronization.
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
tfr_c3 = d["tfr_right_db"][:, 0, :, :].mean(axis=0)  # C3 across subjects

with bp.house_context():
    fig, ax = plt.subplots(figsize=(89 / 25.4, 62 / 25.4), dpi=300, layout="constrained")
    cax = ax.inset_axes([1.03, 0.20, 0.025, 0.60])
    bp.tfr.plot(
        tfr_c3,
        kind="power",
        times=d["tfr_times"],
        freqs=d["tfr_freqs"],
        unit="dB",
        ax=ax,
        cax=cax,
    )
    ax.set_title("Right Motor Imagery ERD at C3 (EEGBCI, N=4)", loc="left")
    plt.show()
