"""Shared validation and normalization for masks, confidence intervals, windows, units, and channels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any

import numpy as np

from ._inputs import scale_eeg

__all__ = [
    "check_multi_channel_picks",
    "check_volts_array",
    "ci_caption_text",
    "ci_half_width",
    "normalize_windows",
    "orient_channel_time",
    "parse_ci_spec",
    "resolve_mask",
    "validate_combine",
]


def validate_combine(combine: Any, *, allow_false: bool = False) -> Any:
    """Validate ``combine=``; refuse ``combine='gfp'`` and point directly to ``bp.erp.gfp``."""
    if combine is None:
        return None
    if allow_false and combine is False:
        return False
    if isinstance(combine, str) and combine.strip().lower() == "gfp":
        raise ValueError("combine='gfp' is not used here; use bp.erp.gfp(...) for Global Field Power.")
    if combine == "mean":
        return "mean"
    allowed = "None, False, or 'mean'" if allow_false else "None or 'mean'"
    raise ValueError(f"combine must be {allowed}; got {combine!r}.")


def check_multi_channel_picks(inst: Any, picks: Any, combine: Any, *, caller: str) -> None:
    """Refuse silent all-electrode averaging when multi-channel MNE EEG data lack explicit channel picks."""
    if combine == "mean":
        return
    ch_names = list(inst.ch_names)
    bads = set(inst.info.get("bads", ()))
    if picks is None:
        eeg_good = [ch for ch, kind in zip(ch_names, inst.get_channel_types()) if kind == "eeg" and ch not in bads]
        selected = eeg_good
        is_explicit = False
    else:
        is_type = (isinstance(picks, str) and picks not in ch_names) or (
            isinstance(picks, Sequence)
            and not isinstance(picks, (str, bytes))
            and any(isinstance(p, str) and p not in ch_names for p in picks)
        )
        if not is_type:
            return
        picked = inst.copy().pick(picks, exclude="bads")
        selected = list(picked.ch_names)
        is_explicit = False
    if is_explicit or len(selected) <= 1:
        return
    n = len(selected)
    preview = ", ".join(selected[:3]) + (", ..." if n > 3 else "")
    if "PO7" in selected and "PO8" in selected:
        ex1, ex2 = "PO8", ["PO7", "PO8"]
    else:
        ex1, ex2 = selected[0], selected[:2]
    raise ValueError(
        f"{caller}() requires picks= for multi-channel EEG data (got {n} channels: {preview}). "
        f"Pass a channel or ROI such as picks={ex1!r} or picks={ex2!r}, "
        "or use bp.erp.gfp(...) for global field power, bp.erp.butterfly(...) for all channels, "
        'or bp.erp.waveform(..., by="electrode") for a scalp grid (or pass combine="mean" to average all channels).'
    )


def check_volts_array(data: Any, unit: str | None, *, caller: str) -> Any:
    """Scale raw EEG arrays when ``unit=`` is given; reject volt-scale arrays when ``unit=`` is omitted."""
    if unit is not None:
        factor = scale_eeg(unit)
        if isinstance(data, Mapping):
            return {k: np.asarray(v, dtype=float) * factor for k, v in data.items()}
        return np.asarray(data, dtype=float) * factor

    arrays = list(data.values()) if isinstance(data, Mapping) else [data]
    peak = 0.0
    for item in arrays:
        arr = np.asarray(item, dtype=float)
        finite = arr[np.isfinite(arr)]
        if finite.size:
            peak = max(peak, float(np.max(np.abs(finite))))
    if 0.0 < peak < 1e-3:
        raise ValueError(
            f"{caller}() received array values with max |amplitude| = {peak:.3g}, which look like volts rather than µV. "
            'Pass unit="V" to convert to µV (or pass an mne.Evoked directly).'
        )
    return data


def normalize_windows(windows: Any) -> list[tuple[Any, ...]] | None:
    """Accept a single ``(start, stop[, name])`` tuple or a sequence of windows, returning a list of tuples."""
    if windows is None:
        return None
    if isinstance(windows, (str, bytes)):
        raise ValueError("windows must be (start, stop[, label]) or a sequence of them, in seconds.")
    seq = list(windows)
    if not seq:
        return []
    if (
        len(seq) in (2, 3)
        and isinstance(seq[0], Real)
        and not isinstance(seq[0], bool)
        and isinstance(seq[1], Real)
        and not isinstance(seq[1], bool)
    ):
        return [tuple(seq)]
    out: list[tuple[Any, ...]] = []
    for item in seq:
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) not in (2, 3):
            raise ValueError("Each window must be (start, stop) or (start, stop, label), in seconds.")
        out.append(tuple(item))
    return out


# ---------------------------------------------------------------- confidence intervals


def parse_ci_spec(ci: Any, *, allow_spread: bool = False) -> tuple[str, Any]:
    """Normalize ``ci=`` into ``(kind, value)`` where kind is 'none', 'ci', 'se', 'sd', 'iqr', or 'precomputed'."""
    if ci is None or ci is False:
        return "none", None
    if ci is True:
        return "ci", 0.95
    if isinstance(ci, Real) and not isinstance(ci, (bool, np.bool_)):
        level = float(ci)
        if not np.isfinite(level) or not (0.0 < level < 1.0):
            raise ValueError(
                f"ci confidence level must be strictly between 0 and 1 (such as 0.95), 'se', True, False, "
                f"or precomputed values; got {ci!r}."
            )
        return "ci", level
    if isinstance(ci, str):
        low = ci.strip().lower()
        if low in ("se", "sem"):
            return "se", None
        if low == "ci95":
            return "ci", 0.95
        if allow_spread and low in ("sd", "iqr"):
            return low, None
        extra = ", 'sd', 'iqr'" if allow_spread else ""
        raise ValueError(
            f"ci must be False, None, True, a confidence level in (0, 1), 'se'{extra}, or precomputed values; "
            f"got {ci!r}."
        )
    return "precomputed", ci


def ci_half_width(observations: np.ndarray, ci: Any, *, what: str = "Need at least two observations") -> np.ndarray:
    """Compute pointwise half-width across axis 0 for ``ci`` ('se', True, or confidence level in (0, 1))."""
    kind, level = parse_ci_spec(ci)
    n = len(observations)
    if n < 2:
        raise ValueError(f"{what} for ci={ci!r}.")
    se = observations.std(axis=0, ddof=1) / np.sqrt(n)
    if kind == "se":
        return se
    if kind == "ci":
        from scipy.stats import t as student_t

        return se * float(student_t.ppf(0.5 + 0.5 * float(level), df=n - 1))
    raise ValueError(f"ci={ci!r} cannot be estimated from observations.")


def ci_caption_text(ci: Any, *, within: bool = False) -> str | None:
    """Human-readable caption phrase naming the uncertainty quantity and confidence level."""
    kind, level = parse_ci_spec(ci, allow_spread=True)
    suffix = " within subjects (Cousineau–Morey)" if within else ""
    if kind == "none":
        return None
    if kind == "ci":
        return f"{float(level) * 100:g}% confidence interval of the mean{suffix}, pointwise"
    if kind == "se":
        return f"standard error of the mean{suffix}"
    if kind == "sd":
        return "standard deviation"
    if kind == "iqr":
        return "interquartile range (25th to 75th percentile)"
    return None


# ---------------------------------------------------------------- channel x time orientation


def orient_channel_time(
    values: Any,
    *,
    times: Any,
    ch_names: Sequence[str] | None = None,
    info: Any = None,
    caller: str = "stats",
) -> tuple[np.ndarray, list[str] | None, bool]:
    """Return ``(matrix_ch_x_time, resolved_ch_names, transposed)``.

    When ``info=`` is provided and ``values`` is in MNE's ``(n_times, n_channels)`` layout (and ``n_times != n_channels``
    so the orientation is unambiguous), transposes to ``(n_channels, n_times)``. When both dimensions are equal the
    existing ``(n_channels, n_times)`` orientation is preserved.
    """
    names = list(ch_names) if ch_names is not None else (list(info["ch_names"]) if info is not None else None)
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2 or times is None or names is None:
        return arr, names, False
    t_arr = np.asarray(times, dtype=float)
    n_t, n_ch = t_arr.size, len(names)
    if info is not None and arr.shape == (n_t, n_ch) and n_t != n_ch:
        return arr.T, names, True
    return arr, names, False


# ---------------------------------------------------------------- significance masks & MNE clusters


def _is_scalar_real(v: Any) -> bool:
    return isinstance(v, Real) and not isinstance(v, (bool, np.bool_))


def _is_interval_pair(item: Any) -> bool:
    return (
        isinstance(item, (tuple, list, np.ndarray))
        and not isinstance(item, (str, bytes))
        and len(item) == 2
        and _is_scalar_real(item[0])
        and _is_scalar_real(item[1])
    )


def _looks_like_cluster_item(item: Any) -> bool:
    if isinstance(item, tuple):
        return bool(item) and all(
            isinstance(part, (slice, np.ndarray)) or (isinstance(part, (list, tuple)) and not _is_scalar_real(part))
            for part in item
        )
    if isinstance(item, np.ndarray):
        return item.dtype.kind == "b"
    return False


def _looks_like_clusters(obj: Any) -> bool:
    if isinstance(obj, np.ndarray):
        if obj.size == 0:
            return True
        if obj.dtype.kind == "b" and obj.ndim >= 2:
            return True
        if obj.dtype == object:
            return all(_looks_like_cluster_item(x) for x in obj)
        return False
    if isinstance(obj, (list, tuple)):
        if len(obj) == 0:
            return True
        return all(_looks_like_cluster_item(x) for x in obj)
    return False


def _looks_like_pvalues(obj: Any, expected_len: int) -> bool:
    if isinstance(obj, (str, bytes)) or not isinstance(obj, (list, tuple, np.ndarray)):
        return False
    if isinstance(obj, (list, tuple)) and any(isinstance(x, (bool, np.bool_)) for x in obj):
        return False
    try:
        arr = np.asarray(obj)
    except Exception:
        return False
    if arr.ndim != 1 or arr.size != expected_len:
        return False
    if expected_len == 0:
        return True
    return arr.dtype.kind in ("f", "i", "u")


def _detect_mne_cluster_tuple(mask: Any) -> tuple[Any | None, Any, np.ndarray] | None:
    """Return ``(t_obs_or_none, clusters, p_values)`` if ``mask`` is an MNE cluster result, else None."""
    if not isinstance(mask, tuple):
        return None
    if len(mask) == 2:
        clusters, pvals = mask
        if _is_interval_pair(clusters) and _is_interval_pair(pvals):
            return None
        if _looks_like_clusters(clusters) and _looks_like_pvalues(pvals, len(clusters)):
            return None, clusters, np.asarray(pvals, dtype=float)
    if len(mask) == 4:
        t_obs, clusters, pvals, _h0 = mask
        if all(_is_interval_pair(x) for x in mask):
            return None
        if (
            isinstance(t_obs, np.ndarray)
            and _looks_like_clusters(clusters)
            and _looks_like_pvalues(pvals, len(clusters))
        ):
            return t_obs, clusters, np.asarray(pvals, dtype=float)
    return None


def _cluster_fits(clu: Any, shape: tuple[int, ...]) -> bool:
    try:
        _apply_one_cluster(np.zeros(shape, dtype=bool), clu, shape)
    except ValueError:
        return False
    return True


def _apply_one_cluster(out: np.ndarray, clu: Any, expected_shape: tuple[int, ...]) -> None:
    """Set True cells of ``out`` for one MNE cluster (mask array, slice tuple, or index tuple)."""
    if isinstance(clu, np.ndarray) and clu.dtype.kind == "b":
        if clu.shape != out.shape:
            raise ValueError(f"mask cluster shape {clu.shape} does not match expected shape {expected_shape}.")
        out |= clu
        return
    if isinstance(clu, tuple):
        if len(clu) != out.ndim:
            raise ValueError(
                f"mask cluster has {len(clu)} axis selector(s), expected {out.ndim} for shape {expected_shape}."
            )
        for ax_len, sel in zip(out.shape, clu):
            if isinstance(sel, slice):
                if (sel.start is not None and sel.start < 0) or (sel.stop is not None and sel.stop > ax_len):
                    raise ValueError(f"mask cluster slice {sel} exceeds expected shape {expected_shape}.")
            else:
                idx = np.asarray(sel)
                if idx.dtype.kind == "b":
                    if idx.shape != (ax_len,):
                        raise ValueError(
                            f"mask cluster boolean selector shape {idx.shape} does not match expected axis {ax_len} "
                            f"in shape {expected_shape}."
                        )
                elif idx.size and (int(np.min(idx)) < 0 or int(np.max(idx)) >= ax_len):
                    raise ValueError(
                        f"mask cluster index range [{int(np.min(idx))}, {int(np.max(idx))}] exceeds "
                        f"expected shape {expected_shape}."
                    )
        out[clu] = True
        return
    raise ValueError(f"Unsupported MNE cluster element {type(clu).__name__!r} in mask.")


def _clusters_to_bool_mask(
    t_obs: np.ndarray | None,
    clusters: Any,
    pvals: np.ndarray,
    *,
    expected_shape: tuple[int, ...],
    alpha: float,
    allow_transpose: bool,
    transposed: bool,
) -> tuple[np.ndarray, str]:
    if not (isinstance(alpha, Real) and not isinstance(alpha, bool) and 0.0 < float(alpha) <= 1.0):
        raise ValueError(f"alpha must be between 0 and 1; got {alpha!r}.")
    alpha_f = float(alpha)

    grid_shape = expected_shape
    need_transpose = False
    if len(expected_shape) == 2 and expected_shape[0] != expected_shape[1]:
        rev = (expected_shape[1], expected_shape[0])
        if t_obs is not None:
            if t_obs.shape == expected_shape:
                grid_shape, need_transpose = expected_shape, False
            elif allow_transpose and t_obs.shape == rev:
                grid_shape, need_transpose = rev, True
            else:
                raise ValueError(
                    f"mask cluster grid shape {t_obs.shape} does not match expected shape {expected_shape}."
                )
        elif transposed:
            grid_shape, need_transpose = rev, True
        elif allow_transpose:
            fits, fits_rev = (all(_cluster_fits(clu, shape) for clu in clusters) for shape in (expected_shape, rev))
            if fits and fits_rev and len(clusters):
                raise ValueError(
                    f"the clusters fit both {expected_shape} and {rev}, so which axis is time is not known; pass the "
                    "whole MNE result, mask=(t_obs, clusters, p_values, h0)."
                )
            if fits_rev and not fits:
                grid_shape, need_transpose = rev, True
    elif t_obs is not None and t_obs.shape != expected_shape:
        raise ValueError(f"mask cluster grid shape {t_obs.shape} does not match expected shape {expected_shape}.")

    out = np.zeros(grid_shape, dtype=bool)
    n_sig = 0
    for clu, p in zip(clusters, pvals):
        if np.isfinite(p) and float(p) < alpha_f:
            _apply_one_cluster(out, clu, expected_shape)
            n_sig += 1
    if need_transpose:
        out = out.T
    caption = f"Significant clusters (p < {alpha_f:g})." if n_sig else f"No clusters with p < {alpha_f:g}."
    return out, caption


def resolve_mask(
    mask: Any,
    *,
    expected_shape: tuple[int, ...],
    times: Any = None,
    alpha: float = 0.05,
    allow_intervals: bool = False,
    allow_transpose: bool = False,
    transposed: bool = False,
) -> tuple[np.ndarray | list[tuple[float, float]] | None, str | None]:
    """Parse ``mask`` as an MNE cluster result, a boolean/binary array, or (for 1-D) ``(start, stop)`` intervals.

    Returns ``(resolved_mask, caption_note)``. For MNE cluster results ``resolved_mask`` is a boolean array of
    ``expected_shape`` (all-False when no cluster has ``p < alpha``) and ``caption_note`` names the threshold.
    """
    if mask is None:
        return None, None

    # 1. MNE cluster result: (clusters, p_values) or (t_obs, clusters, p_values, h0)
    detected = _detect_mne_cluster_tuple(mask)
    if detected is not None:
        t_obs, clusters, pvals = detected
        return _clusters_to_bool_mask(
            t_obs,
            clusters,
            pvals,
            expected_shape=expected_shape,
            alpha=alpha,
            allow_transpose=allow_transpose,
            transposed=transposed,
        )

    # 2. Sequence of (t_start, t_end) intervals (1-D time series only)
    if allow_intervals and len(expected_shape) == 1:
        if isinstance(mask, (list, tuple)) and len(mask) == 0:
            return [], None
        is_interval_seq = (isinstance(mask, (list, tuple)) and all(_is_interval_pair(item) for item in mask)) or (
            isinstance(mask, np.ndarray) and mask.ndim == 2 and mask.shape[1] == 2 and mask.dtype.kind != "b"
        )
        if is_interval_seq:
            ts = np.asarray(times, dtype=float) if times is not None else None
            t_lo = float(ts[0]) if ts is not None and ts.size > 0 else -np.inf
            t_hi = float(ts[-1]) if ts is not None and ts.size > 0 else np.inf
            intervals: list[tuple[float, float]] = []
            for item in mask:
                a, b = float(item[0]), float(item[1])
                if not (np.isfinite(a) and np.isfinite(b)) or a > b:
                    raise ValueError(f"mask interval ({a!r}, {b!r}) must be finite with start <= stop.")
                if ts is not None and ts.size > 0:
                    a_c, b_c = max(t_lo, a), min(t_hi, b)
                    if a_c <= b_c:
                        intervals.append((a_c, b_c))
                else:
                    intervals.append((a, b))
            return intervals, None

    # 3. Boolean or binary (0/1) array
    try:
        arr = np.asarray(mask)
    except ValueError as exc:
        raise ValueError(
            f"mask could not be interpreted as a boolean array of shape {expected_shape}"
            f"{', (start, stop) intervals' if allow_intervals else ''}, or an MNE (clusters, p_values) result."
        ) from exc

    if len(expected_shape) == 2 and allow_transpose and transposed and expected_shape[0] != expected_shape[1]:
        if arr.shape == (expected_shape[1], expected_shape[0]):
            arr = arr.T

    if arr.shape != expected_shape:
        raise ValueError(f"mask shape {arr.shape} does not match expected shape {expected_shape}.")
    if arr.dtype.kind == "b":
        return arr, None
    if np.issubdtype(arr.dtype, np.number) and np.isin(arr, [0, 1]).all():
        return arr.astype(bool), None
    raise ValueError(f"mask must contain boolean or binary (0/1) values; got dtype {arr.dtype}.")
