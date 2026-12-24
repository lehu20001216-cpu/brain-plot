"""Shared loader for 100% real public datasets used by the brain-plot Executable Figure Atlas.

Datasets (zero synthetic / random data):
1. PhysioNet EEGBCI v1.0.0 64-channel real human EEG bundled in the repository at
   ``examples/data/eegbci_real_fixture.npz`` (Schalk et al., 2004; Goldberger et al., 2000; ODC-BY 1.0).
2. Nilearn built-in real neuroimaging templates & statistical maps:
   - ``nilearn.datasets.load_mni152_template(resolution=2)`` (ICBM 152 2009c nonlinear symmetric template)
   - ``nilearn.datasets.load_sample_motor_activation_image()`` (real human motor-task Z-stat volume)
"""

from __future__ import annotations

import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import mne
import nibabel as nib
import numpy as np
import pandas as pd

# Ensure MNE has a writable home directory in sandboxed environments.
_MNE_HOME = Path(tempfile.gettempdir()) / "mne_atlas_home"
_MNE_HOME.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("_MNE_FAKE_HOME_DIR", str(_MNE_HOME))

ATLAS_DIR = Path(__file__).resolve().parent
REPO_ROOT = ATLAS_DIR.parent.parent
FIXTURE_PATH = REPO_ROOT / "examples" / "data" / "eegbci_real_fixture.npz"
FIGURES_DIR = ATLAS_DIR / "figures"

# Publication physical widths & DPI
SINGLE_COL_MM = 89.0
DOUBLE_COL_MM = 183.0
MM_TO_IN = 1.0 / 25.4
DPI_PUB = 300
DPI_PPT = 200


def output_path_for(
    script_file: str, cli_args: list[str] | None = None
) -> Path:
    """Resolve output PNG path from CLI argv[1] or default to docs/atlas/figures/<stem>.png."""
    args = sys.argv[1:] if cli_args is None else cli_args
    if args:
        out = Path(args[0]).expanduser().resolve()
    else:
        out = FIGURES_DIR / f"{Path(script_file).stem}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def single_col_figsize(height_mm: float = 68.0) -> tuple[float, float]:
    """Return (width_in, height_in) for a publication single-column (89 mm) figure."""
    return (SINGLE_COL_MM * MM_TO_IN, height_mm * MM_TO_IN)


def double_col_figsize(height_mm: float = 82.0) -> tuple[float, float]:
    """Return (width_in, height_in) for a publication double-column (183 mm) figure."""
    return (DOUBLE_COL_MM * MM_TO_IN, height_mm * MM_TO_IN)


@lru_cache(maxsize=1)
def load_eegbci_raw_dict() -> dict[str, np.ndarray]:
    """Load all arrays from the repository's real PhysioNet EEGBCI v1.0.0 fixture."""
    if not FIXTURE_PATH.is_file():
        raise FileNotFoundError(
            f"Real EEGBCI fixture not found at {FIXTURE_PATH}"
        )
    with np.load(FIXTURE_PATH, allow_pickle=False) as npz:
        return {k: npz[k].copy() for k in npz.files}


@lru_cache(maxsize=1)
def make_eegbci_info(ch_names: tuple[str, ...] | None = None) -> mne.Info:
    """Build an ``mne.Info`` with standard 10-05 sensor coordinates for EEGBCI channels."""
    data = load_eegbci_raw_dict()
    names = (
        list(data["ch_names"].tolist()) if ch_names is None else list(ch_names)
    )
    sfreq = float(data["sfreq"])
    info = mne.create_info(ch_names=names, sfreq=sfreq, ch_types="eeg")
    try:
        montage = mne.channels.make_standard_montage("colin27_1005")
    except ValueError:
        montage = mne.channels.make_standard_montage("standard_1005")
    info.set_montage(montage, match_case=False, on_missing="warn")
    return info


def load_evoked_conditions() -> dict[str, mne.EvokedArray]:
    """Return grand-average real EEGBCI Evoked objects for Left MI, Right MI, and Rest."""
    d = load_eegbci_raw_dict()
    info = make_eegbci_info()
    tmin = float(d["erp_times"][0])
    return {
        "Left MI": mne.EvokedArray(
            d["ev_left"].mean(axis=0), info.copy(), tmin=tmin, comment="Left MI"
        ),
        "Right MI": mne.EvokedArray(
            d["ev_right"].mean(axis=0),
            info.copy(),
            tmin=tmin,
            comment="Right MI",
        ),
        "Rest": mne.EvokedArray(
            d["ev_rest"].mean(axis=0), info.copy(), tmin=tmin, comment="Rest"
        ),
    }


def load_subject_evokeds(condition: str = "left") -> list[mne.EvokedArray]:
    """Return per-subject real EEGBCI Evoked objects (N=4 subjects)."""
    d = load_eegbci_raw_dict()
    info = make_eegbci_info()
    tmin = float(d["erp_times"][0])
    arr = d[f"ev_{condition}"]
    return [
        mne.EvokedArray(
            arr[i],
            info.copy(),
            tmin=tmin,
            comment=f"{condition}_S{int(d['subjects'][i])}",
        )
        for i in range(arr.shape[0])
    ]


def load_single_trials_pz() -> tuple[np.ndarray, np.ndarray]:
    """Return real EEGBCI single-trial ERP matrix at Pz (45 trials x 161 samples) and times."""
    d = load_eegbci_raw_dict()
    return d["single_trials_pz"].astype(float), d["erp_times"].astype(float)


def load_tfr_objects() -> tuple[
    mne.time_frequency.AverageTFRArray, mne.time_frequency.AverageTFRArray
]:
    """Return real EEGBCI grand-average Left MI power (dB) and ITC as MNE AverageTFRArray."""
    d = load_eegbci_raw_dict()
    ch_names = tuple(d["tfr_ch_names"].tolist())
    info = make_eegbci_info(ch_names)
    freqs = d["tfr_freqs"].astype(float)
    times = d["tfr_times"].astype(float)
    power_data = d["tfr_left_db"].mean(axis=0).astype(float)
    itc_data = d["itc_left"].mean(axis=0).astype(float)
    tfr_power = mne.time_frequency.AverageTFRArray(
        info=info.copy(),
        data=power_data,
        times=times,
        freqs=freqs,
        comment="Left MI ERSP (dB)",
    )
    tfr_itc = mne.time_frequency.AverageTFRArray(
        info=info.copy(),
        data=itc_data,
        times=times,
        freqs=freqs,
        comment="Left MI ITC",
    )
    return tfr_power, tfr_itc


def load_psd_data() -> dict[str, Any]:
    """Return real EEGBCI Eyes-Closed and Eyes-Open 64-ch PSD arrays and MNE Info."""
    d = load_eegbci_raw_dict()
    return {
        "info": make_eegbci_info(),
        "freqs": d["psd_freqs"].astype(float),
        "psd_ec": d["psd_ec"].astype(float),
        "psd_eo": d["psd_eo"].astype(float),
        "alpha_diff_topo": d["alpha_diff_topo"].astype(float),
        "ch_names": list(d["ch_names"].tolist()),
    }


def load_microstate_data() -> dict[str, Any]:
    """Return real EEGBCI microstate EEG, templates, times, and backfitted state sequence."""
    import brainplot as bp

    d = load_eegbci_raw_dict()
    ms_ec = d["ms_ec"].astype(float)
    ms_times = d["ms_times"].astype(float)
    templates = d["ms_templates"].astype(float)
    sfreq = float(d["sfreq"])
    bf = bp.microstate.backfit(
        ms_ec,
        templates,
        sfreq=sfreq,
        min_ms=20.0,
        smooth_window=3,
        smooth_lambda=5.0,
        average_ref=True,
    )
    labels = np.array(
        [f"S{int(v) + 1}" if int(v) >= 0 else "S1" for v in bf["labels"]],
        dtype=object,
    )
    return {
        "info": make_eegbci_info(),
        "ms_ec": ms_ec,
        "ms_eo": d["ms_eo"].astype(float),
        "ms_times": ms_times,
        "templates": templates,
        "sfreq": sfreq,
        "labels": labels,
        "backfit": bf,
    }


def _scalp_region(ch_name: str) -> str:
    """Map a 10-05 EEG channel name to its anatomical scalp region."""
    u = ch_name.upper()
    if u.startswith(("FP", "AF", "F")):
        return "Frontal"
    if u.startswith(("C", "T", "FC")):
        return "Central"
    if u.startswith(("P", "CP")):
        return "Parietal"
    return "Occipital"


def load_channel_band_dataframe() -> pd.DataFrame:
    """Build a real 64-channel Eyes-Closed vs Eyes-Open band-power DataFrame from EEGBCI PSD."""
    d = load_eegbci_raw_dict()
    freqs = d["psd_freqs"].astype(float)
    ch_names = list(d["ch_names"].tolist())
    # Grand-average PSD across 4 subjects -> (64, 125)
    psd_ec = np.maximum(d["psd_ec"].mean(axis=0).astype(float), 1e-30)
    psd_eo = np.maximum(d["psd_eo"].mean(axis=0).astype(float), 1e-30)

    def _band_db(psd_2d: np.ndarray, fmin: float, fmax: float) -> np.ndarray:
        mask = (freqs >= fmin) & (freqs <= fmax)
        return 10.0 * np.log10(psd_2d[:, mask].mean(axis=1))

    rows: list[dict[str, Any]] = []
    alpha_ec = _band_db(psd_ec, 8.0, 12.0)
    alpha_eo = _band_db(psd_eo, 8.0, 12.0)
    beta_ec = _band_db(psd_ec, 13.0, 30.0)
    beta_eo = _band_db(psd_eo, 13.0, 30.0)
    theta_ec = _band_db(psd_ec, 4.0, 7.5)
    theta_eo = _band_db(psd_eo, 4.0, 7.5)

    for idx, ch in enumerate(ch_names):
        region = _scalp_region(ch)
        rows.append(
            {
                "channel": ch,
                "region": region,
                "condition": "Eyes Closed",
                "alpha_db": float(alpha_ec[idx]),
                "beta_db": float(beta_ec[idx]),
                "theta_db": float(theta_ec[idx]),
                "alpha_diff_db": float(alpha_ec[idx] - alpha_eo[idx]),
            }
        )
        rows.append(
            {
                "channel": ch,
                "region": region,
                "condition": "Eyes Open",
                "alpha_db": float(alpha_eo[idx]),
                "beta_db": float(beta_eo[idx]),
                "theta_db": float(theta_eo[idx]),
                "alpha_diff_db": float(alpha_ec[idx] - alpha_eo[idx]),
            }
        )
    return pd.DataFrame(rows)


def load_channel_paired_dataframe() -> pd.DataFrame:
    """Build a 64-row wide DataFrame (one row per real EEG channel) with EC vs EO alpha & beta dB."""
    d = load_eegbci_raw_dict()
    freqs = d["psd_freqs"].astype(float)
    ch_names = list(d["ch_names"].tolist())
    psd_ec = np.maximum(d["psd_ec"].mean(axis=0).astype(float), 1e-30)
    psd_eo = np.maximum(d["psd_eo"].mean(axis=0).astype(float), 1e-30)

    def _band_db(psd_2d: np.ndarray, fmin: float, fmax: float) -> np.ndarray:
        mask = (freqs >= fmin) & (freqs <= fmax)
        return 10.0 * np.log10(psd_2d[:, mask].mean(axis=1))

    alpha_ec = _band_db(psd_ec, 8.0, 12.0)
    alpha_eo = _band_db(psd_eo, 8.0, 12.0)
    beta_ec = _band_db(psd_ec, 13.0, 30.0)
    return pd.DataFrame(
        {
            "channel": ch_names,
            "region": [_scalp_region(ch) for ch in ch_names],
            "alpha_ec_db": alpha_ec,
            "alpha_eo_db": alpha_eo,
            "alpha_diff_db": alpha_ec - alpha_eo,
            "beta_ec_db": beta_ec,
        }
    )


def load_band_effect_sizes_df() -> pd.DataFrame:
    """Compute real EC minus EO dB effect sizes and 95% CIs across 64 channels per canonical band."""
    d = load_eegbci_raw_dict()
    freqs = d["psd_freqs"].astype(float)
    psd_ec = np.maximum(d["psd_ec"].mean(axis=0).astype(float), 1e-30)
    psd_eo = np.maximum(d["psd_eo"].mean(axis=0).astype(float), 1e-30)
    bands = [
        ("Delta (1–4 Hz)", 1.0, 4.0),
        ("Theta (4–8 Hz)", 4.0, 8.0),
        ("Alpha (8–12 Hz)", 8.0, 12.0),
        ("Low Beta (13–20 Hz)", 13.0, 20.0),
        ("High Beta (20–30 Hz)", 20.0, 30.0),
    ]
    rows = []
    for label, fmin, fmax in bands:
        mask = (freqs >= fmin) & (freqs <= fmax)
        diff = 10.0 * np.log10(psd_ec[:, mask].mean(axis=1)) - 10.0 * np.log10(
            psd_eo[:, mask].mean(axis=1)
        )
        mean = float(diff.mean())
        se = float(diff.std(ddof=1) / np.sqrt(diff.size))
        rows.append(
            {
                "label": label,
                "estimate": mean,
                "ci_low": mean - 1.96 * se,
                "ci_high": mean + 1.96 * se,
            }
        )
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def load_real_ica_and_epochs() -> tuple[mne.preprocessing.ICA, mne.EpochsArray]:
    """Fit deterministic MNE ICA on real EEGBCI 64-ch epochs (zero synthetic data)."""
    d = load_eegbci_raw_dict()
    info = make_eegbci_info()
    # Combine real subject evoked/epoch segments: Left (4), Right (4), Rest (4) -> 12 real epochs x 64 ch x 161 samples
    ep_data = np.concatenate(
        [d["ev_left"], d["ev_right"], d["ev_rest"]], axis=0
    ).astype(float)
    tmin = float(d["erp_times"][0])
    epochs = mne.EpochsArray(ep_data, info.copy(), tmin=tmin, verbose=False)
    ica = mne.preprocessing.ICA(
        n_components=8,
        method="fastica",
        random_state=42,
        max_iter=500,
        verbose=False,
    )
    ica.fit(epochs, verbose=False)
    return ica, epochs


@lru_cache(maxsize=1)
def load_nilearn_volumes() -> tuple[nib.Nifti1Image, nib.Nifti1Image]:
    """Load real Nilearn MNI152 2 mm template and human motor-activation Z-stat NIfTI image."""
    from nilearn import datasets

    mni_bg = datasets.load_mni152_template(resolution=2)
    motor_path = datasets.load_sample_motor_activation_image()
    motor_img = (
        nib.load(str(motor_path))
        if not hasattr(motor_path, "get_fdata")
        else motor_path
    )
    return mni_bg, motor_img
