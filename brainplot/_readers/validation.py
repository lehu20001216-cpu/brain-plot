"""Strict zero-guess validation errors and checks for universal multi-software ingestion.

Every reader must validate shapes, channel counts/names, time axes, sampling rates,
binary companion sizes, and dimension orders explicitly. Silent truncation,
zero-padding, channel dropping, or fabrication of missing metadata is forbidden.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


class IngestionValidationError(ValueError):
    """Raised when an external analysis file or companion pair fails strict validation."""


def validate_finite(
    arr: np.ndarray,
    name: str,
    path: str | Path = "",
    *,
    allow_nan: bool = False,
) -> np.ndarray:
    """Validate that an array contains finite numeric values (optionally allowing NaNs)."""
    data = np.asarray(arr)
    if np.iscomplexobj(data):
        raise IngestionValidationError(f"{path}: {name} contains complex values; expected real numeric data.")
    if allow_nan:
        if np.isinf(data).any():
            raise IngestionValidationError(f"{path}: {name} contains infinite (+/-inf) values.")
        if data.size > 0 and not np.isfinite(data).any():
            raise IngestionValidationError(f"{path}: {name} contains no finite values (all NaN).")
    else:
        if not np.isfinite(data).all():
            bad = int(np.size(data) - np.count_nonzero(np.isfinite(data)))
            raise IngestionValidationError(
                f"{path}: {name} contains {bad} non-finite (NaN/Inf) value(s); refusing to guess or fill."
            )
    return data


def validate_sfreq(sfreq: float | int | None, path: str | Path = "") -> float:
    """Validate that sampling frequency is a finite positive float."""
    if sfreq is None:
        raise IngestionValidationError(f"{path}: sampling frequency (sfreq) is missing and cannot be guessed.")
    try:
        val = float(sfreq)
    except (TypeError, ValueError) as exc:
        raise IngestionValidationError(f"{path}: invalid sampling frequency {sfreq!r}.") from exc
    if not np.isfinite(val) or val <= 0.0:
        raise IngestionValidationError(f"{path}: sampling frequency must be finite and > 0 Hz, got {val!r}.")
    return val


def validate_channel_count(
    actual: int,
    expected: int,
    context: str,
    path: str | Path = "",
) -> None:
    """Validate that two channel counts agree exactly."""
    if int(actual) != int(expected):
        raise IngestionValidationError(
            f"{path}: channel count mismatch ({context}): got {actual}, expected {expected}. "
            "Refusing to truncate or zero-pad channels."
        )


def validate_channel_names(
    names: Sequence[Any],
    expected_count: int | None = None,
    *,
    context: str = "channel names",
    path: str | Path = "",
) -> list[str]:
    """Validate non-empty, unique channel names and optional expected count."""
    cleaned = [str(n).strip() for n in names]
    if not cleaned:
        raise IngestionValidationError(f"{path}: {context} is empty.")
    if any(not n for n in cleaned):
        raise IngestionValidationError(f"{path}: {context} contains empty/blank channel label(s).")
    if expected_count is not None and len(cleaned) != int(expected_count):
        raise IngestionValidationError(
            f"{path}: {context} has {len(cleaned)} label(s), expected {expected_count}. "
            "Refusing to truncate or fabricate labels."
        )
    seen: set[str] = set()
    dups: list[str] = []
    for n in cleaned:
        if n in seen and n not in dups:
            dups.append(n)
        seen.add(n)
    if dups:
        raise IngestionValidationError(
            f"{path}: duplicate channel name(s) in {context}: {dups}. Channel mapping is ambiguous."
        )
    return cleaned


def validate_channel_alignment(
    data_ch_names: Sequence[str],
    companion_ch_names: Sequence[str],
    data_path: str | Path = "",
    companion_path: str | Path = "",
) -> None:
    """Validate that data channels and companion file channels match in count and exact names/order."""
    left = validate_channel_names(data_ch_names, context="data channels", path=data_path)
    right = validate_channel_names(companion_ch_names, context="companion channels", path=companion_path)
    if len(left) != len(right):
        raise IngestionValidationError(
            f"{data_path} vs {companion_path}: channel count mismatch ({len(left)} vs {len(right)}). "
            "Refusing to drop or pad channels."
        )
    if left != right:
        missing_in_comp = [c for c in left if c not in right]
        extra_in_comp = [c for c in right if c not in left]
        if missing_in_comp or extra_in_comp:
            raise IngestionValidationError(
                f"{data_path} vs {companion_path}: channel name mismatch "
                f"(missing in companion: {missing_in_comp[:10]}, extra in companion: {extra_in_comp[:10]})."
            )
        raise IngestionValidationError(
            f"{data_path} vs {companion_path}: channel order disagrees between data and companion file "
            f"(first mismatch at index {next(i for i, (a, b) in enumerate(zip(left, right)) if a != b)})."
        )


def validate_time_axis(
    times_ms: np.ndarray | Sequence[float],
    expected_n_times: int,
    *,
    sfreq: float | None = None,
    path: str | Path = "",
    rtol: float = 1e-2,
) -> np.ndarray:
    """Validate a 1-D finite, strictly monotonic increasing time axis (in ms) and optional sfreq consistency."""
    t = np.asarray(times_ms, dtype=float)
    if t.ndim != 1:
        raise IngestionValidationError(f"{path}: time axis must be 1-D, got shape {t.shape}.")
    validate_finite(t, "times_ms", path)
    if t.size != int(expected_n_times):
        raise IngestionValidationError(
            f"{path}: time axis length ({t.size}) disagrees with data n_times ({expected_n_times})."
        )
    if t.size >= 2:
        diffs = np.diff(t)
        if not np.all(diffs > 0):
            raise IngestionValidationError(
                f"{path}: time axis must be strictly monotonic increasing (min step = {float(diffs.min()):g} ms)."
            )
        if sfreq is not None:
            sf = validate_sfreq(sfreq, path)
            expected_dt_ms = 1000.0 / sf
            median_dt_ms = float(np.median(diffs))
            if not np.isclose(median_dt_ms, expected_dt_ms, rtol=rtol, atol=1e-6):
                raise IngestionValidationError(
                    f"{path}: time axis step ({median_dt_ms:.6g} ms) disagrees with sfreq={sf:.6g} Hz "
                    f"(expected {expected_dt_ms:.6g} ms)."
                )
    return t


def validate_matrix_shape(
    arr: np.ndarray,
    expected_shape: tuple[int, ...],
    context: str,
    path: str | Path = "",
) -> np.ndarray:
    """Validate that an array matches an exact expected shape."""
    data = np.asarray(arr)
    if tuple(data.shape) != tuple(expected_shape):
        raise IngestionValidationError(
            f"{path}: {context} shape mismatch: got {tuple(data.shape)}, expected {tuple(expected_shape)}."
        )
    return data


def validate_dimord(arr: np.ndarray, dimord: str, path: str | Path = "") -> list[str]:
    """Validate that a FieldTrip dimord string matches the array's dimensionality."""
    if not isinstance(dimord, str) or not dimord.strip():
        raise IngestionValidationError(f"{path}: missing or empty FieldTrip dimord.")
    dims = [d.strip().lower() for d in dimord.strip().split("_") if d.strip()]
    if not dims:
        raise IngestionValidationError(f"{path}: invalid FieldTrip dimord {dimord!r}.")
    if arr.ndim != len(dims):
        raise IngestionValidationError(
            f"{path}: FieldTrip dimord {dimord!r} specifies {len(dims)} dimension(s) {dims}, "
            f"but array has ndim={arr.ndim} with shape {tuple(arr.shape)}."
        )
    return dims


def validate_fdt_size(
    fdt_path: str | Path,
    nbchan: int,
    pnts: int,
    trials: int = 1,
) -> int:
    """Validate that an EEGLAB companion .fdt binary exists and matches nbchan * pnts * trials * 4 bytes."""
    p = Path(fdt_path)
    if not p.exists() or not p.is_file():
        raise IngestionValidationError(
            f"{p}: referenced EEGLAB companion .fdt binary file does not exist. "
            "Provide fdt_path= explicitly or place the .fdt file alongside the .set file."
        )
    if nbchan <= 0 or pnts <= 0 or trials <= 0:
        raise IngestionValidationError(f"{p}: invalid EEGLAB dimensions nbchan={nbchan}, pnts={pnts}, trials={trials}.")
    expected_bytes = int(nbchan) * int(pnts) * int(trials) * 4
    actual_bytes = p.stat().st_size
    if actual_bytes != expected_bytes:
        raise IngestionValidationError(
            f"{p}: EEGLAB .fdt byte size mismatch: file is {actual_bytes} bytes, "
            f"expected {expected_bytes} bytes (nbchan={nbchan} * pnts={pnts} * trials={trials} * 4 float32 bytes)."
        )
    return expected_bytes


def parse_ascii_matrix(
    lines: Sequence[str],
    *,
    expected_rows: int | None = None,
    expected_cols: int | None = None,
    path: str | Path = "",
    context: str = "ASCII matrix",
) -> np.ndarray:
    """Strictly parse whitespace-delimited numeric ASCII lines, rejecting ragged/truncated rows."""
    rows: list[list[float]] = []
    n_cols: int | None = expected_cols
    for idx, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        tokens = stripped.split()
        if n_cols is None:
            n_cols = len(tokens)
        elif len(tokens) != n_cols:
            raise IngestionValidationError(
                f"{path}: {context} row {idx} has {len(tokens)} column(s), expected {n_cols} (corrupt or truncated row)."
            )
        try:
            vals = [float(tok) for tok in tokens]
        except ValueError as exc:
            raise IngestionValidationError(f"{path}: {context} row {idx} contains non-numeric token: {exc}") from exc
        rows.append(vals)

    if not rows:
        raise IngestionValidationError(f"{path}: {context} contains no numeric data rows.")
    if expected_rows is not None and len(rows) != int(expected_rows):
        raise IngestionValidationError(
            f"{path}: {context} has {len(rows)} row(s), expected {expected_rows} (truncated or extra rows)."
        )
    arr = np.asarray(rows, dtype=np.float64)
    validate_finite(arr, context, path)
    return arr
