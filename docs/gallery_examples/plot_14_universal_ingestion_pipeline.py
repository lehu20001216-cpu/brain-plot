"""
Universal multi-software ingestion, compute, and plotting pipeline
==================================================================

Demonstrates the 3-line researcher workflow (``bp.ingest.inspect_path``,
``bp.load``, ``bp.compute``, and ``bp.plot``) across real-EEG-backed golden
fixtures from **FieldTrip v7.3 HDF5**, **Cartool (.sef + .xyz)**, **BESA
(.avr + .elp)**, and **native MATLAB EEGLAB (.set)**.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt

import brainplot as bp
from brainplot import _qa as brain_qa
from brainplot.ingest import inspect_path

_REPO_ROOT = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path(bp.__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_GOLDEN = _REPO_ROOT / "brain-plot" / "test" / "data" / "golden_ingestion"
_EEGLAB = _REPO_ROOT / "brain-plot" / "test" / "data" / "eeglab" / "G1" / "sub01.set"

# 1. Inspect and load real golden fixtures (lossless, recomputed=False)
ft_v73_path = _GOLDEN / "fieldtrip" / "eegbci_timelock_v73.mat"
cartool_sef_path = _GOLDEN / "cartool" / "eegbci_erp.sef"
cartool_xyz_path = _GOLDEN / "cartool" / "eegbci_16ch.xyz"
besa_avr_path = _GOLDEN / "besa" / "eegbci_erp.avr"
besa_elp_path = _GOLDEN / "besa" / "eegbci_16ch.elp"
ft_freq_path = _GOLDEN / "fieldtrip" / "eegbci_freq_v5.mat"

rep_ft = inspect_path(ft_v73_path)
rep_eeglab = inspect_path(_EEGLAB)
b_ft = bp.load(ft_v73_path)
b_car = bp.load(cartool_sef_path, coords_path=cartool_xyz_path, tmin_ms=-200.0)
b_besa = bp.load(besa_avr_path, coords_path=besa_elp_path)
b_tfr = bp.load(ft_freq_path)
b_eeglab = bp.load(_EEGLAB)

# 2. Last-mile derived compute on loaded BESA waveforms (average-ref + GFP)
besa_ref = bp.compute.ensure_average_ref(b_besa.data)
besa_gfp = bp.compute.compute_gfp(besa_ref)

cz_idx = b_ft.ch_names.index("Cz")
times_s = b_ft.times_ms / 1000.0

with bp.house_context():
    fig, axes = plt.subplots(1, 3, figsize=(183 / 25.4, 58 / 25.4), dpi=200, layout="constrained")

    # Panel A: Lossless FieldTrip v7.3 HDF5 vs Cartool .sef waveform overlay at Cz
    bp.erp.plot(
        {"FieldTrip v7.3": b_ft.to_mne_evoked(), "Cartool .sef": b_car.to_mne_evoked()},
        picks=["Cz"],
        ax=axes[0],
    )
    axes[0].set_title(f"A. {rep_ft.software.title()} v7.3 & Cartool (Cz)", loc="left")

    # Panel B: BESA .avr derived GFP (bp.compute.compute_gfp)
    bp.microstate.plot(besa_gfp, kind="gfp", times=times_s, unit="uV", ax=axes[1])
    axes[1].set_title(f"B. BESA .avr GFP ({b_eeglab.software.upper()} n={len(b_eeglab.ch_names)} ch)", loc="left")

    # Panel C: FieldTrip v5 TFR power (mean across channels)
    tfr_payload = b_tfr.to_tfr_payload()
    cax = axes[2].inset_axes([1.03, 0.14, 0.04, 0.72])
    bp.tfr.plot(
        tfr_payload["data_2d"],
        times=tfr_payload["times"],
        freqs=tfr_payload["freqs"],
        unit=tfr_payload["unit"],
        ax=axes[2],
        cax=cax,
    )
    axes[2].set_title("C. FieldTrip v5 TFR Power", loc="left")

    qa = brain_qa.evaluate_figure(fig)
    assert qa["fail_count"] == 0, qa
    plt.show()
