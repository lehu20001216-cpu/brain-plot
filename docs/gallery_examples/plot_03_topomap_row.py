"""
Show real topography evolution across time
==========================================

Uses ``bp.topo.plot(..., kind="row")`` on the grand-average Left Fist Motor
Imagery evoked response from PhysioNet EEGBCI to display four time windows
(100, 220, 360, and 500 ms) on one shared symmetric voltage scale.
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

with bp.house_context():
    fig, axes = plt.subplots(1, 4, figsize=(183 / 25.4, 52 / 25.4), dpi=300, layout="constrained")
    cax = axes[-1].inset_axes([1.06, 0.16, 0.05, 0.68])
    bp.topo.plot(
        d["grand_left"],
        kind="row",
        times=[0.10, 0.22, 0.36, 0.50],
        average=0.04,
        axes=axes,
        cax=cax,
        group_title="Left Fist Imagery (PhysioNet EEGBCI, 64 ch)",
    )
    plt.show()
