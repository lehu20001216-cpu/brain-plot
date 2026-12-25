"""Unified data adapters and unit/shape validators for the v5.0 single-track API.

Heavy optional dependencies (``pyvista``, ``nilearn``, ``nibabel``) are never imported here.
All adapters operate non-destructively and never mutate caller inputs.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ._inputs import require_voltage, scale_eeg, seconds

__all__ = [
    "extract_epochs_matrix",
    "extract_source_data",
    "extract_spectrum",
    "normalize_2d_array",
    "normalize_dataframe",
    "validate_times",
    "validate_unit",
]


def validate_times(times: Any, *, size: int | None = None, name: str = "times") -> np.ndarray:
    """Validate and return a strictly increasing finite 1-D time vector in seconds."""
    return seconds(times, size=size, name=name)


def validate_unit(unit: Any) -> float:
    """Validate an EEG amplitude unit (``'V'``, ``'mV'``, ``'uV'``/``'µV'``) and return scale to µV."""
    return scale_eeg(unit)


def normalize_2d_array(
    data: Any,
    *,
    name: str = "data",
    allow_1d: bool = False,
    finite: bool = True,
) -> np.ndarray:
    """Validate and convert *data* into a real floating-point 2-D (or 1-D if allowed) NumPy array."""
    if np.iscomplexobj(data):
        raise ValueError(f"{name} must be real-valued, not complex.")
    try:
        arr = np.asarray(data, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be numeric array-like; got {type(data).__name__}.") from exc
    if arr.ndim == 1 and allow_1d:
        if arr.size == 0:
            raise ValueError(f"{name} must be non-empty.")
    elif arr.ndim != 2 or not all(arr.shape):
        expected = "1-D or 2-D" if allow_1d else "2-D"
        raise ValueError(f"{name} must be a non-empty {expected} numeric array; got shape {arr.shape}.")
    if finite and not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def normalize_dataframe(
    data: Any,
    *,
    required_cols: tuple[str, ...] | list[str] | None = None,
    name: str = "data",
):
    """Normalize a ``pandas.DataFrame`` or columnar mapping into a validated DataFrame copy."""
    import pandas as pd

    if isinstance(data, pd.DataFrame):
        df = data.copy(deep=False)
    elif isinstance(data, Mapping):
        try:
            df = pd.DataFrame(data)
        except Exception as exc:
            raise ValueError(f"{name} mapping could not be converted to a DataFrame: {exc}") from exc
    else:
        raise TypeError(f"{name} must be a pandas.DataFrame or columnar mapping; got {type(data).__name__}.")
    if df.empty:
        raise ValueError(f"{name} must not be empty.")
    if required_cols:
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"{name} is missing required column(s) {missing}; available: {list(df.columns)}.")
    return df


_SUPPORTED_SPECTRUM_TYPES = frozenset({"eeg", "grad", "mag", "seeg", "ecog", "dbs", "eog", "ecg", "emg", "bio"})


def spectrum_scaling(info: Any) -> tuple[float, str]:
    """Return ``(power_scale, linear_psd_unit)`` for an MNE Spectrum ``info`` using MNE defaults."""
    if info is None or not hasattr(info, "get_channel_types"):
        return 1.0, ""
    ch_types = set(info.get_channel_types())
    if not ch_types:
        return 1.0, ""
    if len(ch_types) > 1:
        raise ValueError(
            f"PSD plot requires channels of one type; got {sorted(ch_types)}. Pass picks= to select one type."
        )
    ch_type = next(iter(ch_types))
    if ch_type not in _SUPPORTED_SPECTRUM_TYPES:
        raise ValueError(
            f"Unsupported channel type {ch_type!r} for MNE Spectrum unit conversion; "
            f"supported: {sorted(_SUPPORTED_SPECTRUM_TYPES)}."
        )
    if ch_type == "eeg":
        amp_scale = scale_eeg("V")
        amp_unit = "µV"
    else:
        from mne.defaults import _handle_default

        amp_scale = float(_handle_default("scalings")[ch_type])
        amp_unit = str(_handle_default("units")[ch_type])
    lin_unit = f"({amp_unit})²/Hz" if "/" in amp_unit else f"{amp_unit}²/Hz"
    return amp_scale**2, lin_unit


def spectrum_unit(info: Any, *, db: bool = True) -> str | None:
    """Return the default PSD y-axis unit label for an MNE ``Spectrum``."""
    _power_scale, lin_unit = spectrum_scaling(info)
    if not lin_unit:
        return "dB" if db else None
    return f"dB re 1 {lin_unit}" if db else lin_unit


def extract_spectrum(
    obj: Any,
    *,
    picks: Any = None,
    average_channels: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, Any]:
    """Extract ``(freqs, psd, sem, info)`` from an MNE ``Spectrum`` or ``EpochsSpectrum`` in display units."""
    if not (hasattr(obj, "freqs") and hasattr(obj, "get_data")):
        raise TypeError(f"Expected an MNE Spectrum/EpochsSpectrum object; got {type(obj).__name__}.")
    inst = obj.copy().pick(picks) if picks is not None else obj
    data = np.asarray(inst.get_data(), dtype=float)
    freqs = np.asarray(inst.freqs, dtype=float)
    info = getattr(inst, "info", None)
    power_scale, _ = spectrum_scaling(info)
    if power_scale != 1.0:
        data = data * power_scale
    sem = None
    if data.ndim == 3:
        # EpochsSpectrum: (n_epochs, n_channels, n_freqs)
        if average_channels:
            ep_means = data.mean(axis=1)  # (n_epochs, n_freqs)
            psd = ep_means.mean(axis=0)
            if ep_means.shape[0] >= 2:
                sem = ep_means.std(axis=0, ddof=1) / np.sqrt(ep_means.shape[0])
        else:
            psd = data.mean(axis=0)
    elif data.ndim == 2:
        # Spectrum: (n_channels, n_freqs)
        psd = data.mean(axis=0) if average_channels else data
    elif data.ndim == 1:
        psd = data
    else:
        raise ValueError(f"Unsupported Spectrum data shape {data.shape}.")
    return freqs, psd, sem, info


def extract_epochs_matrix(
    data: Any,
    *,
    times: Any = None,
    picks: Any = None,
    unit: str | None = None,
    combine: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize ``mne.BaseEpochs`` or 2-D ``(n_trials, n_times)`` array into ``(trials_uV, times_s)``."""
    from ._masks import check_multi_channel_picks, validate_combine

    validate_combine(combine)
    mod = type(data).__module__ or ""
    if mod.startswith("mne.") and hasattr(data, "get_data") and hasattr(data, "times") and hasattr(data, "info"):
        import mne

        if not isinstance(data, mne.BaseEpochs):
            raise TypeError(f"Expected mne.BaseEpochs or 2-D trial×time array; got {type(data).__name__}.")
        if times is not None:
            raise ValueError("MNE Epochs already supply times in seconds; do not pass times=.")
        if unit not in (None, "V"):
            raise ValueError("MNE Epochs EEG data are in volts; omit unit or pass unit='V'.")
        check_multi_channel_picks(data, picks, combine, caller="bp.erp.erpimage")
        inst = data.copy().pick(picks if picks is not None else "eeg")
        if not inst.ch_names:
            raise ValueError("picks selected no channels from Epochs.")
        require_voltage(inst.info)
        arr = np.asarray(inst.get_data(), dtype=float)  # (n_epochs, n_ch, n_times)
        mat = arr.mean(axis=1) * scale_eeg("V")
        return mat, seconds(inst.times, size=mat.shape[1])

    from ._inputs import check_time_orientation

    mat = normalize_2d_array(data, name="data", allow_1d=False, finite=True)
    if times is None:
        raise ValueError("Array input for ERP image requires times in seconds.")
    check_time_orientation(mat, times, name="data")
    ts = seconds(times, size=mat.shape[1])
    if unit is None:
        raise ValueError("Array input for ERP image requires unit ('V', 'mV', 'uV', or 'a.u.').")
    if unit in ("a.u.", "au"):
        return mat, ts
    return mat * scale_eeg(unit), ts


def extract_source_data(
    data: Any,
    *,
    times: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize ``mne.SourceEstimate`` or 1-D/2-D array into ``(values_2d, times_s)`` without pyvista."""
    if hasattr(data, "data") and hasattr(data, "times") and hasattr(data, "vertices"):
        if times is not None:
            raise ValueError("SourceEstimate already supplies times in seconds; do not pass times=.")
        mat = normalize_2d_array(data.data, name="SourceEstimate.data", allow_1d=True, finite=True)
        if mat.ndim == 1:
            mat = mat[None, :]
        return mat, seconds(data.times, size=mat.shape[1])

    mat = normalize_2d_array(data, name="data", allow_1d=True, finite=True)
    if mat.ndim == 1:
        mat = mat[None, :]
    if times is None:
        raise ValueError("Array input for source plot requires times in seconds.")
    return mat, seconds(times, size=mat.shape[1])
