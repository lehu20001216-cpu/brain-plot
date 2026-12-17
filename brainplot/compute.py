"""Last-Mile Derived Compute engine for ``brainplot``.

``brainplot`` is a publication-ready visualization and last-mile derived
computation layer — it intentionally does **not** perform raw continuous EEG
preprocessing (no filtering, bad-channel/ICA artifact removal, or epoching)
and does **not** duplicate upstream software analyses (no from-scratch TFR
transforms, Welch PSD estimation, connectivity estimation, or microstate
template clustering).

Instead, this module provides deterministic, idempotent (``force=False``)
last-mile computations with provenance tracking:

* Reference / unit / polarity alignment (:func:`ensure_average_ref`, :func:`align_templates`)
* Global Field Power & peak localization (:func:`compute_gfp`, :func:`extract_gfp_peaks`)
* Cartool full-time-point microstate backfitting with Besag window smoothing
  and shortest-first segment merging (:func:`backfit_microstates`,
  :func:`order_subject_sequences`, :func:`compare_microstate_approaches`)
* Time-frequency baseline normalization (:func:`apply_tfr_baseline`)
* Pre-plot statistical testing & group summary stats
  (:func:`compute_paired_or_onesample_stats`, :func:`compute_summary_stats`)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._slide_helpers import _merge_short_runs
from ._slide_helpers import runs as _label_runs


def _is_mne_evoked(obj: Any) -> bool:
    mod = (type(obj).__module__ or "").split(".", 1)[0]
    return mod == "mne" and "Evoked" in type(obj).__name__


def _is_mne_epochs(obj: Any) -> bool:
    mod = (type(obj).__module__ or "").split(".", 1)[0]
    return mod == "mne" and "Epochs" in type(obj).__name__


def _unit_average_ref(maps: np.ndarray) -> np.ndarray:
    """Average-reference along the last axis and unit-normalize each map."""
    arr = np.asarray(maps, dtype=float)
    arr = arr - arr.mean(axis=-1, keepdims=True)
    norms = np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)
    return arr / norms


def _benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Apply Benjamini-Hochberg FDR correction to an arbitrary-shaped p-value array."""
    p = np.asarray(pvals, dtype=float)
    orig_shape = p.shape
    flat = p.ravel()
    m = flat.size
    if m == 0:
        return p.copy()
    valid = np.isfinite(flat)
    out = np.ones_like(flat, dtype=float)
    if not np.any(valid):
        return out.reshape(orig_shape)
    pv = flat[valid]
    n = pv.size
    order = np.argsort(pv)
    ranked = pv[order]
    ranks = np.arange(1, n + 1, dtype=float)
    q = ranked * (n / ranks)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    adj = np.empty_like(pv)
    adj[order] = q
    out[valid] = adj
    return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# 1. Post-Preprocessing Reference & Baseline Guards (with Provenance)
# ---------------------------------------------------------------------------


def _is_zero_mean_across_channels(arr: np.ndarray, *, tol: float = 1e-12) -> bool:
    """Return True if ``arr`` (..., n_ch, n_times) already has zero channel mean."""
    if arr.size == 0:
        return True
    finite_t = np.all(np.isfinite(arr), axis=-2)
    if not np.any(finite_t):
        return False
    valid_vals = np.broadcast_to(finite_t[..., None, :], arr.shape)
    scale = float(np.max(np.abs(arr[valid_vals])))
    if scale == 0.0:
        return True
    ch_mean = arr.mean(axis=-2)
    max_mean = float(np.max(np.abs(ch_mean[finite_t])))
    return max_mean <= tol * scale


def ensure_average_ref(
    data: Any,
    *,
    force: bool = False,
    guard_double_process: bool = True,
    return_provenance: bool = False,
) -> Any:
    """Ensure zero-mean average reference across channels with an anti-double-processing guard.

    Supports ``mne.Evoked``, ``mne.BaseEpochs``, and 2-D ``(n_ch, n_times)`` or
    3-D ``(n_subj, n_ch, n_times)`` NumPy arrays without mutating the input.
    For MNE objects, channels marked in ``info['bads']`` are excluded from both
    the zero-mean check and the average reference calculation, and single-electrode
    or other custom references (``info['custom_ref_applied']``) are not mistaken
    for an average reference.

    Parameters
    ----------
    data : mne.Evoked | mne.BaseEpochs | array-like
        Preprocessed EEG data. MNE objects are copied before modification.
    force : bool, default False
        If True, re-apply average referencing even when the input is already
        zero-mean across channels.
    guard_double_process : bool, default True
        If True (default), skip referencing when already applied (unless ``force=True``).
    return_provenance : bool, default False
        If True, return ``(aligned_data, provenance_dict)``.

    Returns
    -------
    mne.Evoked | mne.BaseEpochs | np.ndarray | tuple[Any, dict[str, Any]]
        Average-referenced copy of the input data (and provenance dict if requested).
    """
    steps: list[dict[str, Any]] = []

    if _is_mne_evoked(data) or _is_mne_epochs(data):
        import mne

        inst = data.copy()
        bads_list = list(inst.info.get("bads") or [])
        bads_set = set(bads_list)
        all_eeg_picks = mne.pick_types(inst.info, eeg=True, exclude=[])
        if len(all_eeg_picks) > 0:
            eeg_picks = mne.pick_types(inst.info, eeg=True, exclude="bads")
            if len(eeg_picks) == 0:
                raise ValueError("Cannot compute average reference: all EEG channels are marked in info['bads'].")
        else:
            eeg_picks = np.array([i for i, ch in enumerate(inst.ch_names) if ch not in bads_set], dtype=int)
            if len(eeg_picks) == 0:
                raise ValueError("Cannot compute average reference: all channels are marked in info['bads'].")

        if _is_mne_evoked(inst):
            eeg_view = inst.data[eeg_picks]
        else:
            inst.load_data()
            eeg_view = inst._data[:, eeg_picks, :]

        # Do NOT trust info['custom_ref_applied'] alone: single-electrode or mastoid
        # custom references (e.g. set_eeg_reference(['Cz'])) also set custom_ref_applied=1.
        already_ref = _is_zero_mean_across_channels(eeg_view)
        step_params: dict[str, Any] = {"force": bool(force)}
        if bads_list:
            step_params["excluded_bads"] = bads_list
        if guard_double_process and not force and already_ref:
            steps.append(
                {
                    "step": "average_ref",
                    "status": "skipped_already_applied",
                    "params": step_params,
                }
            )
        else:
            if _is_mne_evoked(inst):
                inst.data[eeg_picks] = inst.data[eeg_picks] - inst.data[eeg_picks].mean(axis=0, keepdims=True)
            else:
                inst._data[:, eeg_picks, :] = inst._data[:, eeg_picks, :] - inst._data[:, eeg_picks, :].mean(
                    axis=1, keepdims=True
                )
            try:
                with inst.info._unlock():
                    inst.info["custom_ref_applied"] = 1
            except Exception:
                try:
                    inst.info["custom_ref_applied"] = 1
                except Exception:
                    pass
            steps.append(
                {
                    "step": "average_ref",
                    "status": "applied",
                    "params": step_params,
                }
            )
        prov = {"steps": steps}
        return (inst, prov) if return_provenance else inst

    arr = np.asarray(data, dtype=float).copy()
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"ensure_average_ref expects 2-D (n_ch, n_times) or 3-D (n_subj, n_ch, n_times); got {arr.shape}."
        )

    if guard_double_process and not force and _is_zero_mean_across_channels(arr):
        steps.append(
            {
                "step": "average_ref",
                "status": "skipped_already_applied",
                "params": {"force": bool(force)},
            }
        )
    else:
        arr = arr - arr.mean(axis=-2, keepdims=True)
        steps.append(
            {
                "step": "average_ref",
                "status": "applied",
                "params": {"force": bool(force)},
            }
        )

    prov = {"steps": steps}
    return (arr, prov) if return_provenance else arr


# ---------------------------------------------------------------------------
# 2. Authentic Microstate Pipeline (Cartool / Koenig / MNE-microstates)
# ---------------------------------------------------------------------------


def compute_gfp(data: Any) -> np.ndarray:
    """Compute Global Field Power (GFP) as the standard deviation across channels.

    Parameters
    ----------
    data : mne.Evoked | array-like
        Channel-by-time array of shape ``(..., n_ch, n_times)`` or ``mne.Evoked``.

    Returns
    -------
    np.ndarray
        GFP array with shape ``(..., n_times)``.
    """
    arr = np.asarray(data.data, dtype=float) if _is_mne_evoked(data) else np.asarray(data, dtype=float)
    if arr.ndim < 2:
        raise ValueError(f"compute_gfp requires at least 2-D (..., n_ch, n_times) data; got shape {arr.shape}.")
    return np.std(arr, axis=-2)


def extract_gfp_peaks(
    data: Any,
    sfreq: float,
    *,
    min_peak_distance_ms: float = 10.0,
    gfp_percentile: float = 0.0,
) -> np.ndarray:
    """Extract local GFP peak sample indices using ``scipy.signal.find_peaks``.

    Parameters
    ----------
    data : mne.Evoked | array-like
        2-D ``(n_ch, n_times)`` EEG data, ``mne.Evoked``, or 1-D GFP curve.
    sfreq : float
        Sampling frequency in Hz.
    min_peak_distance_ms : float, default 10.0
        Minimum separation between consecutive GFP peaks in milliseconds.
    gfp_percentile : float, default 0.0
        Optional lower percentile threshold ``[0, 100)`` on GFP peak height.

    Returns
    -------
    np.ndarray
        1-D integer array of peak sample indices.
    """
    arr = np.asarray(data.data, dtype=float) if _is_mne_evoked(data) else np.asarray(data, dtype=float)
    gfp = arr if arr.ndim == 1 else compute_gfp(arr)
    if gfp.ndim != 1:
        raise ValueError(f"extract_gfp_peaks expects 1-D GFP or 2-D (n_ch, n_times) data; got shape {arr.shape}.")
    if float(sfreq) <= 0:
        raise ValueError("sfreq must be positive.")
    from scipy import signal

    distance = max(1, int(round(float(min_peak_distance_ms) * float(sfreq) / 1000.0)))
    height = float(np.percentile(gfp, float(gfp_percentile))) if float(gfp_percentile) > 0.0 else None
    peaks, _ = signal.find_peaks(gfp, distance=distance, height=height)
    return np.asarray(peaks, dtype=int)


def align_templates(
    templates: np.ndarray,
    ref_templates: np.ndarray,
    *,
    polarity_sensitive: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align template order (and polarity if insensitive) to reference templates via Hungarian assignment.

    Parameters
    ----------
    templates : array-like, shape (k, n_ch)
        Candidate microstate templates to reorder.
    ref_templates : array-like, shape (k, n_ch)
        Reference templates defining canonical state ordering.
    polarity_sensitive : bool, default False
        If False, maximize ``|r|`` and flip template sign when ``r < 0``.
        If True, maximize signed ``r`` without flipping template polarity.

    Returns
    -------
    aligned_templates : np.ndarray, shape (k, n_ch)
        Reordered (and optionally polarity-aligned) unit-normalized templates.
    correlations : np.ndarray, shape (k,)
        Spatial correlation ``r`` of each aligned template against its reference.
    perm_indices : np.ndarray, shape (k,)
        Source index in ``templates`` assigned to each reference slot ``0..k-1``.
    """
    T = _unit_average_ref(np.asarray(templates, dtype=float))
    R = _unit_average_ref(np.asarray(ref_templates, dtype=float))
    if T.ndim != 2 or R.ndim != 2 or T.shape != R.shape:
        raise ValueError(f"templates {T.shape} and ref_templates {R.shape} must be 2-D with identical shape.")

    from scipy.optimize import linear_sum_assignment

    corr_mat = R @ T.T
    cost = -corr_mat if polarity_sensitive else -np.abs(corr_mat)
    row_ind, col_ind = linear_sum_assignment(cost)

    k = T.shape[0]
    aligned = np.empty_like(T)
    corrs = np.empty(k, dtype=float)
    perm = np.empty(k, dtype=int)
    for r_i, c_i in zip(row_ind, col_ind):
        c_val = float(corr_mat[r_i, c_i])
        perm[r_i] = int(c_i)
        if not polarity_sensitive and c_val < 0.0:
            aligned[r_i] = -T[c_i]
            corrs[r_i] = -c_val
        else:
            aligned[r_i] = T[c_i]
            corrs[r_i] = c_val
    return aligned, corrs, perm


def _cartool_window_smooth(
    labels: np.ndarray,
    sim: np.ndarray,
    smooth_window: int,
    smooth_lambda: float,
    *,
    max_iter: int = 50,
) -> tuple[np.ndarray, int]:
    """Cartool / Besag (Pascual-Marqui 1995) iterative spatial-temporal smoothing.

    Maximizes ``fit_k(t) - smooth_lambda * (1 - n_neighbors_k(t) / n_window(t))``
    over the symmetric window ``[t - b, t + b] \\ {t}`` until convergence.
    """
    cur = np.asarray(labels, dtype=int).copy()
    b = int(smooth_window)
    lam = float(smooth_lambda)
    n_t, n_states = sim.shape
    if b <= 0 or lam <= 0.0 or n_t <= 1 or n_states <= 1:
        return cur, 0

    idx = np.arange(n_t)
    lo = np.maximum(0, idx - b)
    hi = np.minimum(n_t, idx + b + 1)
    n_win = np.maximum((hi - lo - 1), 1).astype(float)[:, None]

    prev: np.ndarray | None = None
    n_iters = 0
    for it in range(1, max(1, int(max_iter)) + 1):
        onehot = np.zeros((n_t, n_states), dtype=float)
        onehot[idx, cur] = 1.0
        cs = np.vstack([np.zeros((1, n_states), dtype=float), np.cumsum(onehot, axis=0)])
        win_counts = cs[hi] - cs[lo] - onehot
        scores = sim - lam * (1.0 - win_counts / n_win)
        nxt = scores.argmax(axis=1).astype(int)
        n_iters = it
        if np.array_equal(nxt, cur):
            break
        if prev is not None and np.array_equal(nxt, prev):
            break
        prev, cur = cur, nxt
    return cur, n_iters


def _eliminate_short_segments(
    labels: np.ndarray,
    sim: np.ndarray,
    min_samples: int,
) -> tuple[np.ndarray, int]:
    """Cartool shortest-segment elimination: reassign runs < ``min_samples`` to best neighbor."""
    return _merge_short_runs(labels, sim, min_samples)


def backfit_microstates(
    data: Any,
    templates: np.ndarray,
    sfreq: float,
    *,
    min_ms: float = 20.0,
    polarity_sensitive: bool = False,
    smooth_window: int = 3,
    smooth_lambda: float = 5.0,
    average_ref: bool = True,
    force_ref: bool = False,
) -> dict[str, Any]:
    """Back-fit microstate templates onto finite time points using Cartool smoothing.

    Implements full-time-point Cartool backfitting on all finite time points (with no
    unassigned ``-1`` gaps among finite samples), while explicitly masking non-finite
    (``NaN``/``Inf``) time points to ``-1`` (and running smoothing and short-segment
    elimination independently per contiguous finite span):

    1. Assign every finite time point ``t`` to the template with maximum spatial correlation
       (``|r|`` if polarity-insensitive, signed ``r`` if polarity-sensitive).
    2. Apply Besag / Pascual-Marqui (1995) iterative window smoothing with half-window
       ``smooth_window`` and smoothness factor ``smooth_lambda``.
    3. Iteratively eliminate segments shorter than ``min_ms`` by reassigning the
       shortest segment to the neighboring state with higher spatial correlation.

    Parameters
    ----------
    data : mne.Evoked | array-like, shape (n_ch, n_times)
        EEG sensor time-series.
    templates : array-like, shape (k, n_ch)
        Microstate template topographies.
    sfreq : float
        Sampling frequency in Hz.
    min_ms : float, default 20.0
        Minimum segment duration in milliseconds for short-segment elimination.
    polarity_sensitive : bool, default False
        Use signed correlation if True, else ``|corr|``.
    smooth_window : int, default 3
        Cartool/Besag smoothing half-window ``b`` in samples (``0`` skips window smoothing).
    smooth_lambda : float, default 5.0
        Besag spatial-temporal smoothness penalty factor ``lambda``.
    average_ref : bool, default True
        Average-reference ``data`` (with double-processing guard) before computing
        spatial correlations.
    force_ref : bool, default False
        Force re-referencing even when data is already average-referenced.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``labels`` (in ``0..K-1`` for finite time points,
        ``-1`` for non-finite ``NaN``/``Inf`` time points), ``correlations``,
        ``gfp``, ``gev``, ``gev_per_state``, ``coverage``, ``mean_duration_ms``,
        ``occurrence_per_s``, and ``provenance``.
    """
    eeg_raw = np.asarray(data.data, dtype=float) if _is_mne_evoked(data) else np.asarray(data, dtype=float)
    if eeg_raw.ndim != 2:
        raise ValueError(f"backfit_microstates expects 2-D (n_ch, n_times) data; got {eeg_raw.shape}.")
    tpls = np.asarray(templates, dtype=float)
    if tpls.ndim != 2 or tpls.shape[1] != eeg_raw.shape[0]:
        raise ValueError(f"templates shape {tpls.shape} incompatible with data channels {eeg_raw.shape[0]}.")
    if not np.all(np.isfinite(tpls)):
        raise ValueError("templates must contain only finite values (no NaN/Inf).")
    if float(sfreq) <= 0:
        raise ValueError("sfreq must be positive.")

    n_states = tpls.shape[0]
    n_t = eeg_raw.shape[1]
    prov_steps: list[dict[str, Any]] = []

    valid_t = np.all(np.isfinite(eeg_raw), axis=0)
    n_valid = int(np.count_nonzero(valid_t))
    n_invalid = int(n_t - n_valid)

    if n_valid == 0:
        prov_steps.append(
            {
                "step": "nan_masking",
                "status": "all_invalid",
                "params": {"n_nan_timepoints": n_invalid, "n_valid_timepoints": 0},
            }
        )
        return {
            "labels": np.full(n_t, -1, dtype=int),
            "correlations": np.full(n_t, np.nan, dtype=float),
            "gfp": np.full(n_t, np.nan, dtype=float),
            "gev": 0.0,
            "gev_per_state": np.zeros(n_states, dtype=float),
            "coverage": np.zeros(n_states, dtype=float),
            "mean_duration_ms": np.zeros(n_states, dtype=float),
            "occurrence_per_s": np.zeros(n_states, dtype=float),
            "provenance": {"steps": prov_steps},
        }

    x_ref = np.full_like(eeg_raw, np.nan, dtype=float)
    eeg_valid = eeg_raw[:, valid_t]
    if average_ref:
        x_valid_ref, ref_prov = ensure_average_ref(
            eeg_valid,
            force=force_ref,
            return_provenance=True,
        )
        x_ref[:, valid_t] = x_valid_ref
        prov_steps.extend(ref_prov["steps"])
    else:
        x_ref[:, valid_t] = eeg_valid
        prov_steps.append(
            {
                "step": "average_ref",
                "status": "skipped_disabled",
                "params": {"average_ref": False},
            }
        )

    if n_invalid > 0:
        prov_steps.append(
            {
                "step": "nan_masking",
                "status": "applied",
                "params": {"n_nan_timepoints": n_invalid, "n_valid_timepoints": n_valid},
            }
        )

    # Step 1: Spatial correlation assignment on finite timepoints (NaN timepoints stay -1)
    u_valid = x_ref[:, valid_t].T
    u_valid = u_valid / np.maximum(np.linalg.norm(u_valid, axis=1, keepdims=True), 1e-12)
    t_unit = _unit_average_ref(tpls)

    raw_sim_valid = u_valid @ t_unit.T
    sim_valid = raw_sim_valid if polarity_sensitive else np.abs(raw_sim_valid)

    sim = np.full((n_t, n_states), np.nan, dtype=float)
    sim[valid_t] = sim_valid

    raw_labels = np.full(n_t, -1, dtype=int)
    raw_labels[valid_t] = sim_valid.argmax(axis=1).astype(int)

    # Identify contiguous finite runs so smoothing & short-segment merging never bleed across NaN gaps
    valid_spans = [(a, b) for a, b, is_ok in _label_runs(valid_t.astype(int)) if is_ok == 1]

    # Step 2: Cartool / Besag iterative window smoothing (per contiguous finite span)
    smoothed_labels = np.full(n_t, -1, dtype=int)
    n_smooth_iters = 0
    for a, b in valid_spans:
        seg_smooth, seg_iters = _cartool_window_smooth(
            raw_labels[a:b],
            sim[a:b],
            smooth_window=smooth_window,
            smooth_lambda=smooth_lambda,
        )
        smoothed_labels[a:b] = seg_smooth
        n_smooth_iters = max(n_smooth_iters, seg_iters)
    prov_steps.append(
        {
            "step": "cartool_window_smoothing",
            "status": "applied" if (int(smooth_window) > 0 and float(smooth_lambda) > 0.0) else "skipped_disabled",
            "params": {
                "smooth_window": int(smooth_window),
                "smooth_lambda": float(smooth_lambda),
                "iterations": n_smooth_iters,
            },
        }
    )

    # Step 3: Short-segment elimination (< min_ms) per contiguous finite span
    min_samples = max(1, int(round(float(min_ms) * float(sfreq) / 1000.0)))
    labels = np.full(n_t, -1, dtype=int)
    n_merged = 0
    for a, b in valid_spans:
        seg_labels, seg_merged = _eliminate_short_segments(smoothed_labels[a:b], sim[a:b], min_samples)
        labels[a:b] = seg_labels
        n_merged += int(seg_merged)
    prov_steps.append(
        {
            "step": "short_segment_elimination",
            "status": "applied" if min_samples > 1 else "skipped_disabled",
            "params": {
                "min_ms": float(min_ms),
                "min_samples": int(min_samples),
                "segments_merged": int(n_merged),
            },
        }
    )

    assigned_corr = np.full(n_t, np.nan, dtype=float)
    valid_idx = np.flatnonzero(valid_t)
    assigned_corr[valid_idx] = sim[valid_idx, labels[valid_idx]]

    gfp = np.full(n_t, np.nan, dtype=float)
    gfp[valid_t] = np.std(x_ref[:, valid_t], axis=0)
    gfp2_valid = gfp[valid_t] ** 2
    denom = float(np.sum(gfp2_valid))
    gev_per_state = np.zeros(n_states, dtype=float)
    if denom > 1e-18:
        for k_i in range(n_states):
            m = valid_t & (labels == k_i)
            if np.any(m):
                gev_per_state[k_i] = float(np.sum((gfp[m] ** 2) * (assigned_corr[m] ** 2)) / denom)
    gev = float(np.clip(np.sum(gev_per_state), 0.0, 1.0))

    coverage = np.array([float(np.sum(labels[valid_t] == k_i) / n_valid) for k_i in range(n_states)], dtype=float)

    valid_sec = max(n_valid / float(sfreq), 1e-12)
    mean_duration_ms = np.zeros(n_states, dtype=float)
    occurrence_per_s = np.zeros(n_states, dtype=float)
    all_runs = _label_runs(labels)
    for k_i in range(n_states):
        k_runs = [b - a for a, b, s in all_runs if s == k_i]
        if k_runs:
            mean_duration_ms[k_i] = float(np.mean(k_runs) * 1000.0 / float(sfreq))
            occurrence_per_s[k_i] = float(len(k_runs) / valid_sec)

    return {
        "labels": labels,
        "correlations": assigned_corr,
        "gfp": gfp,
        "gev": gev,
        "gev_per_state": gev_per_state,
        "coverage": coverage,
        "mean_duration_ms": mean_duration_ms,
        "occurrence_per_s": occurrence_per_s,
        "provenance": {"steps": prov_steps},
    }


def order_subject_sequences(
    seq_rows: np.ndarray,
    subject_order: str = "original",
) -> tuple[np.ndarray, np.ndarray]:
    """Order subject microstate sequence rows for Slide 15 ribbon visualization.

    Parameters
    ----------
    seq_rows : array-like, shape (n_subj, n_times)
        Integer microstate label sequences per subject.
    subject_order : {'original', 'dominant_state', 'cluster'}, default 'original'
        - ``'original'``: preserve input subject ordering.
        - ``'dominant_state'``: sort subjects by their dominant/modal state and onset time.
        - ``'cluster'``: sort subjects by sequence similarity via hierarchical
          average-linkage clustering with optimal leaf ordering (Hamming distance).

    Returns
    -------
    ordered_rows : np.ndarray, shape (n_subj, n_times)
        Reordered subject sequence matrix.
    row_indices : np.ndarray, shape (n_subj,)
        Permutation indices applied to axis 0.
    """
    mat = np.asarray(seq_rows, dtype=int)
    if mat.ndim != 2:
        raise ValueError(f"seq_rows must be 2-D (n_subj, n_times); got {mat.shape}.")
    n_subj, n_t = mat.shape
    mode = str(subject_order).strip().lower()
    if mode not in ("original", "dominant_state", "cluster"):
        raise ValueError(
            f"Unsupported subject_order {subject_order!r}; expected 'original', 'dominant_state', or 'cluster'."
        )

    if mode == "original" or n_subj <= 1:
        idx = np.arange(n_subj, dtype=int)
        return mat.copy(), idx

    if mode == "dominant_state":
        keys: list[tuple[int, int, float, int]] = []
        for s in range(n_subj):
            row = mat[s]
            valid_row = row[row >= 0]
            vals, counts = np.unique(valid_row if valid_row.size else row, return_counts=True)
            dom_state = int(vals[int(np.argmax(counts))])
            hits = np.flatnonzero(row == dom_state)
            onset = int(hits[0]) if hits.size else n_t
            mean_pos = float(np.mean(hits)) if hits.size else float(n_t)
            keys.append((dom_state, onset, mean_pos, s))
        keys.sort()
        idx = np.array([k[3] for k in keys], dtype=int)
        return mat[idx], idx

    # mode == "cluster"
    if n_subj <= 2:
        idx = np.arange(n_subj, dtype=int)
        return mat.copy(), idx
    from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
    from scipy.spatial.distance import pdist

    dists = pdist(mat, metric="hamming")
    if float(np.max(dists)) <= 1e-12:
        idx = np.arange(n_subj, dtype=int)
        return mat.copy(), idx
    Z = linkage(dists, method="average")
    Z_opt = optimal_leaf_ordering(Z, dists)
    idx = np.asarray(leaves_list(Z_opt), dtype=int)
    return mat[idx], idx


def compare_microstate_approaches(
    subjects_data: Any,
    times_ms: np.ndarray | Sequence[float],
    info: Any,
    approaches: Sequence[Mapping[str, Any]] | None = None,
    *,
    sfreq: float | None = None,
    k_states: int = 4,
    min_ms: float = 20.0,
    smooth_window: int = 3,
    smooth_lambda: float = 5.0,
    subject_order: str = "original",
    seed: int = 42,
    mode: str = "gfp",
    state_names: Sequence[str] | None = None,
    n_init: int = 6,
    max_iter: int = 40,
) -> dict[str, Any]:
    """Run an authentic multi-approach microstate comparison on the exact same dataset.

    Each approach supplies pre-fitted microstate ``templates`` (from Cartool,
    EEGLAB, MNE/Pycrostates, etc.), which are aligned and back-fitted onto ALL
    time points of the **same** grand-average GFP curve and the **same**
    multi-subject recordings using Cartool window smoothing + short-segment
    elimination (zero unassigned ``-1`` gaps).

    Parameters
    ----------
    subjects_data : array-like | Sequence[mne.Evoked]
        3-D array of shape ``(n_subj, n_ch, n_times)`` or list of ``mne.Evoked``.
    times_ms : array-like, shape (n_times,)
        Real time axis in milliseconds corresponding to ``subjects_data``.
    info : mne.Info
        Sensor montage / channel metadata.
    approaches : sequence of dict
        Non-empty list of approach specifications, each supplying pre-fitted
        ``templates`` of shape ``(k_states, n_ch)``.
    sfreq : float | None, optional
        Sampling frequency in Hz (inferred from ``info`` or ``times_ms`` if None).
    k_states : int, default 4
        Deprecated/unused (kept only for signature compatibility; inferred from
        the pre-fitted ``templates`` shape).
    min_ms : float, default 20.0
        Minimum microstate segment duration in ms for Cartool short-segment elimination.
    smooth_window : int, default 3
        Cartool/Besag smoothing half-window ``b`` in samples (``0`` to skip).
    smooth_lambda : float, default 5.0
        Cartool/Besag spatial-temporal smoothness factor ``lambda``.
    subject_order : {'original', 'dominant_state', 'cluster'}, default 'original'
        Row ordering for subject sequence ribbons in ``mode='share'``.
    seed : int, default 42
        Deprecated/unused (kept only for signature compatibility; clustering is
        performed upstream).
    mode : {'gfp', 'share'}, default 'gfp'
        Output mode (``'gfp'`` for Slide 14 or ``'share'`` for Slide 15).
    state_names : sequence of str | None, optional
        Optional canonical state labels of length ``k_states``.
    n_init : int, default 6
        Deprecated/unused (kept only for signature compatibility).
    max_iter : int, default 40
        Deprecated/unused (kept only for signature compatibility).

    Returns
    -------
    dict[str, Any]
        Structured dataset ready for ``microstate_approach_gfp`` or
        ``microstate_approach_share``, including ``provenance``.
    """
    order_key = str(subject_order).strip().lower()
    if order_key not in ("original", "dominant_state", "cluster"):
        raise ValueError(
            f"Unsupported subject_order {subject_order!r}; expected 'original', 'dominant_state', or 'cluster'."
        )

    if isinstance(subjects_data, (list, tuple)):
        subj_arr = np.stack(
            [
                np.asarray(s.data, dtype=float) if _is_mne_evoked(s) else np.asarray(s, dtype=float)
                for s in subjects_data
            ],
            axis=0,
        )
        if sfreq is None and subjects_data and _is_mne_evoked(subjects_data[0]):
            sfreq = float(subjects_data[0].info["sfreq"])
    else:
        subj_arr = np.asarray(subjects_data, dtype=float)

    if subj_arr.ndim != 3:
        raise ValueError(f"subjects_data must be 3-D (n_subj, n_ch, n_times); got {subj_arr.shape}.")

    t_ms = np.asarray(times_ms, dtype=float)
    if t_ms.ndim != 1 or t_ms.size != subj_arr.shape[-1]:
        raise ValueError(f"times_ms length ({t_ms.size}) must match subjects_data time axis ({subj_arr.shape[-1]}).")

    if sfreq is None:
        if info is not None and "sfreq" in info:
            sfreq = float(info["sfreq"])
        elif t_ms.size >= 2:
            dt_s = float(np.median(np.diff(t_ms))) / 1000.0
            sfreq = 1.0 / max(dt_s, 1e-6)
        else:
            sfreq = 160.0

    # Average-reference once with double-processing guard & provenance
    subj_ref, ref_prov = ensure_average_ref(subj_arr, force=False, return_provenance=True)
    grand_avg = subj_ref.mean(axis=0)  # (n_ch, n_times)
    n_subj, n_ch, n_t = subj_ref.shape

    if not approaches:
        raise ValueError(
            "compare_microstate_approaches() requires a non-empty list of approach dicts, "
            "each supplying pre-fitted 'templates' of shape (k_states, n_ch)."
        )
    specs = list(approaches)

    first_tpls = np.asarray(specs[0].get("templates"), dtype=float)
    if first_tpls.ndim != 2 or first_tpls.shape[1] != n_ch:
        raise ValueError(
            f"Each approach must supply 2-D 'templates' of shape (k_states, {n_ch}); "
            f"got {first_tpls.shape} for approach 0."
        )
    k = int(first_tpls.shape[0])

    ref_templates: np.ndarray | None = None
    results: list[dict[str, Any]] = []

    for idx, spec in enumerate(specs):
        pol_sens = bool(spec.get("polarity_sensitive", False))
        if "templates" not in spec or spec["templates"] is None:
            raise ValueError(
                f"Approach {idx} ({spec.get('title', '')!r}) is missing pre-fitted 'templates'. "
                "Fit templates in your upstream software (Cartool, EEGLAB, MNE/Pycrostates) and pass them here."
            )
        raw_tpls = _unit_average_ref(np.asarray(spec["templates"], dtype=float))
        if raw_tpls.shape != (k, n_ch):
            raise ValueError(f"Approach {idx} templates shape {raw_tpls.shape} does not match expected {(k, n_ch)}.")

        if ref_templates is None:
            ref_templates = raw_tpls.copy()
            aligned_tpls = raw_tpls.copy()
            corrs = np.ones(k, dtype=float)
        else:
            aligned_tpls, corrs, _ = align_templates(raw_tpls, ref_templates, polarity_sensitive=pol_sens)

        # Cartool full-time-point backfit onto the EXACT SAME grand-average signal
        bf_ga = backfit_microstates(
            grand_avg,
            aligned_tpls,
            sfreq=sfreq,
            min_ms=min_ms,
            polarity_sensitive=pol_sens,
            smooth_window=smooth_window,
            smooth_lambda=smooth_lambda,
            average_ref=True,
            force_ref=False,
        )

        entry: dict[str, Any] = {
            "title": str(spec.get("title", f"Approach {idx + 1}")),
            "subtitle": str(spec.get("subtitle", "")),
            "templates": aligned_tpls,
            "correlations": corrs,
            "gfp": bf_ga["gfp"],
            "segmentation": bf_ga["labels"],
            "gev": bf_ga["gev"],
            "gev_per_state": bf_ga["gev_per_state"],
            "coverage": bf_ga["coverage"],
            "provenance": bf_ga["provenance"],
        }

        if mode == "share":
            seq_rows = np.vstack(
                [
                    backfit_microstates(
                        subj_ref[s],
                        aligned_tpls,
                        sfreq=sfreq,
                        min_ms=min_ms,
                        polarity_sensitive=pol_sens,
                        smooth_window=smooth_window,
                        smooth_lambda=smooth_lambda,
                        average_ref=True,
                        force_ref=False,
                    )["labels"]
                    for s in range(n_subj)
                ]
            )
            ordered_seq, row_idx = order_subject_sequences(seq_rows, subject_order=order_key)
            if np.any(ordered_seq < 0):
                share_mat = np.zeros((k + 1, n_t), dtype=float)
                for k_i in range(k):
                    share_mat[k_i] = np.mean(ordered_seq == k_i, axis=0)
                share_mat[k] = np.mean(ordered_seq < 0, axis=0)
            else:
                share_mat = np.zeros((k, n_t), dtype=float)
                for k_i in range(k):
                    share_mat[k_i] = np.mean(ordered_seq == k_i, axis=0)
                col_sum = np.maximum(share_mat.sum(axis=0, keepdims=True), 1e-12)
                share_mat = share_mat / col_sum
            entry["subject_sequences"] = ordered_seq
            entry["subject_order_indices"] = row_idx
            entry["share"] = share_mat

        results.append(entry)

    resolved_names = [str(s) for s in state_names] if state_names is not None else [f"S{i + 1}" for i in range(k)]
    ch_names = [str(c) for c in info["ch_names"]] if info is not None and "ch_names" in info else None
    provenance = {
        "steps": [
            *ref_prov["steps"],
            {
                "step": "compare_microstate_approaches",
                "status": "applied",
                "params": {
                    "n_approaches": len(results),
                    "k_states": k,
                    "min_ms": float(min_ms),
                    "smooth_window": int(smooth_window),
                    "smooth_lambda": float(smooth_lambda),
                    "subject_order": order_key,
                    "mode": str(mode),
                    "backfit_algorithm": "cartool_full_timepoint",
                },
            },
        ]
    }
    return {
        "approaches": results,
        "times_ms": t_ms,
        "state_names": resolved_names,
        "info": info,
        "ch_names": ch_names,
        "sfreq": float(sfreq),
        "subject_order": order_key,
        "provenance": provenance,
    }


# ---------------------------------------------------------------------------
# 3. Cross-Module Scientific Compute Helpers
# ---------------------------------------------------------------------------


def compute_paired_or_onesample_stats(
    cond_a: Any,
    cond_b: Any = None,
    *,
    chance: float = 0.0,
    method: str = "fdr",
    alpha: float = 0.05,
) -> dict[str, np.ndarray]:
    """Run vectorized 1-sample (vs ``chance``) or paired t-test across axis 0.

    Parameters
    ----------
    cond_a : array-like, shape (n_subj, ...)
        First condition or subject-level scores/ERP/TFR tensor.
    cond_b : array-like | None, optional
        Optional second condition of identical shape for a paired t-test.
    chance : float, default 0.0
        Null hypothesis value for 1-sample t-test when ``cond_b is None``.
    method : {'fdr', 'bonferroni', 'none'}, default 'fdr'
        Multiple-comparison correction method.
    alpha : float, default 0.05
        Significance level for ``sig_mask``.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary with keys ``'tvals'``, ``'pvals'``, ``'pvals_corr'``, and ``'sig_mask'``.
    """
    a = np.asarray(cond_a, dtype=float)
    if a.ndim < 1 or a.shape[0] < 2:
        raise ValueError(f"cond_a must have at least 2 observations along axis 0; got shape {a.shape}.")

    from scipy import stats

    if cond_b is not None:
        b = np.asarray(cond_b, dtype=float)
        if b.shape != a.shape:
            raise ValueError(f"cond_a shape {a.shape} and cond_b shape {b.shape} must match for paired t-test.")
        res = stats.ttest_rel(a, b, axis=0, nan_policy="omit")
    else:
        res = stats.ttest_1samp(a, popmean=float(chance), axis=0, nan_policy="omit")

    tvals = np.nan_to_num(np.asarray(res.statistic, dtype=float), nan=0.0)
    pvals = np.nan_to_num(np.asarray(res.pvalue, dtype=float), nan=1.0)
    pvals = np.clip(pvals, 0.0, 1.0)

    method_key = str(method).strip().lower()
    if method_key == "fdr":
        pvals_corr = _benjamini_hochberg(pvals)
    elif method_key == "bonferroni":
        pvals_corr = np.clip(pvals * max(1, pvals.size), 0.0, 1.0)
    elif method_key in ("none", "uncorrected", "ttest"):
        pvals_corr = pvals.copy()
    else:
        raise ValueError(f"Unsupported correction method {method!r}; expected 'fdr', 'bonferroni', or 'none'.")

    sig_mask = pvals_corr < float(alpha)
    return {
        "tvals": tvals,
        "pvals": pvals,
        "pvals_corr": pvals_corr,
        "sig_mask": sig_mask,
    }


def apply_tfr_baseline(
    power: Any,
    times: np.ndarray | Sequence[float] | None = None,
    baseline: tuple[float | None, float | None] = (None, 0.0),
    *,
    mode: str = "logratio",
    force: bool = False,
    guard_double_process: bool = True,
    return_provenance: bool = False,
) -> Any:
    """Apply baseline correction to an ``AverageTFR`` or 2-D ``(n_freqs, n_times)`` array.

    Includes a double-baseline guard: if ``power`` is an MNE TFR object whose
    ``.baseline`` attribute is already set (or an array whose baseline window
    is already normalized), skips re-applying baseline unless ``force=True``.

    Parameters
    ----------
    power : mne.time_frequency.AverageTFR | array-like
        Input time-frequency power object or 2-D array.
    times : array-like | None, optional
        Time vector in seconds (required for NumPy arrays).
    baseline : tuple[float | None, float | None], default (None, 0.0)
        Baseline interval ``(tmin, tmax)`` in seconds.
    mode : {'mean', 'ratio', 'logratio', 'percent', 'zscore'}, default 'logratio'
        Baseline normalization mode.
    force : bool, default False
        Force baseline correction even when already applied.
    guard_double_process : bool, default True
        Skip re-applying baseline when already applied (unless ``force=True``).
    return_provenance : bool, default False
        If True, return ``(result, provenance_dict)``.

    Returns
    -------
    mne.time_frequency.AverageTFR | np.ndarray | tuple[Any, dict[str, Any]]
        Baseline-corrected copy (and provenance dict if requested).
    """
    mode_key = str(mode).strip().lower()
    if mode_key not in ("mean", "ratio", "logratio", "percent", "zscore"):
        raise ValueError(f"Unsupported baseline mode {mode!r}; expected mean, ratio, logratio, percent, or zscore.")

    mod = (type(power).__module__ or "").split(".", 1)[0]
    if mod == "mne" and hasattr(power, "apply_baseline"):
        out = power.copy()
        existing_bl = getattr(out, "baseline", None)
        if guard_double_process and not force and existing_bl is not None:
            prov = {
                "steps": [
                    {
                        "step": "tfr_baseline",
                        "status": "skipped_already_applied",
                        "params": {
                            "baseline": tuple(baseline),
                            "mode": mode_key,
                            "existing_baseline": tuple(existing_bl)
                            if isinstance(existing_bl, (tuple, list))
                            else existing_bl,
                            "force": bool(force),
                        },
                    }
                ]
            }
            return (out, prov) if return_provenance else out

        out.apply_baseline(baseline=baseline, mode=mode_key, verbose=False)
        prov = {
            "steps": [
                {
                    "step": "tfr_baseline",
                    "status": "applied",
                    "params": {"baseline": tuple(baseline), "mode": mode_key, "force": bool(force)},
                }
            ]
        }
        return (out, prov) if return_provenance else out

    arr = np.asarray(power, dtype=float).copy()
    if arr.ndim < 2:
        raise ValueError(f"apply_tfr_baseline expects at least 2-D (..., n_freqs, n_times) data; got {arr.shape}.")
    if times is None:
        raise ValueError("times is required when applying baseline correction to an array.")
    t_arr = np.asarray(times, dtype=float)
    if t_arr.ndim != 1 or t_arr.size != arr.shape[-1]:
        raise ValueError(f"times length ({t_arr.size}) must match power time axis ({arr.shape[-1]}).")

    tmin, tmax = baseline
    lo = float(t_arr[0]) if tmin is None else float(tmin)
    hi = float(t_arr[-1]) if tmax is None else float(tmax)
    mask = (t_arr >= lo - 1e-12) & (t_arr <= hi + 1e-12)
    if not np.any(mask):
        raise ValueError(f"baseline window ({lo}, {hi}) contains no samples.")

    b_mean = arr[..., mask].mean(axis=-1, keepdims=True)
    finite_vals = arr[np.isfinite(arr)]
    scale = float(np.max(np.abs(finite_vals))) if finite_vals.size else 0.0
    b_mean_max = float(np.max(np.abs(b_mean[np.isfinite(b_mean)]))) if np.any(np.isfinite(b_mean)) else 0.0
    already_bl = False
    if guard_double_process and not force:
        if mode_key in ("mean", "percent", "zscore"):
            already_bl = scale == 0.0 or b_mean_max <= 1e-12 * scale
        elif mode_key == "ratio":
            already_bl = float(np.max(np.abs(b_mean - 1.0))) <= 1e-12
        elif mode_key == "logratio":
            # Raw power is strictly positive (and can be ~1e-13..1e-12 V^2 for EEG);
            # compare baseline mean relative to array scale rather than an absolute 1e-12 floor.
            already_bl = scale == 0.0 or bool(np.any(arr <= 0.0)) or b_mean_max <= 1e-12 * scale

    if already_bl:
        prov = {
            "steps": [
                {
                    "step": "tfr_baseline",
                    "status": "skipped_already_applied",
                    "params": {"baseline": (tmin, tmax), "mode": mode_key, "force": bool(force)},
                }
            ]
        }
        return (arr, prov) if return_provenance else arr

    eps = float(np.finfo(float).tiny)
    if mode_key == "mean":
        out_arr = arr - b_mean
    elif mode_key == "ratio":
        out_arr = arr / np.maximum(b_mean, eps)
    elif mode_key == "logratio":
        out_arr = np.log10(np.maximum(arr, eps)) - np.log10(np.maximum(b_mean, eps))
    elif mode_key == "percent":
        out_arr = (arr - b_mean) / np.maximum(b_mean, eps)
    else:  # zscore
        b_std = np.maximum(arr[..., mask].std(axis=-1, keepdims=True), eps)
        out_arr = (arr - b_mean) / b_std

    prov = {
        "steps": [
            {
                "step": "tfr_baseline",
                "status": "applied",
                "params": {"baseline": (tmin, tmax), "mode": mode_key, "force": bool(force)},
            }
        ]
    }
    return (out_arr, prov) if return_provenance else out_arr


def compute_summary_stats(
    x: Any,
    y: Any = None,
    *,
    kind: str = "paired",
    nonparametric: bool = False,
) -> dict[str, Any]:
    """Compute paired-comparison or correlation summary statistics.

    Parameters
    ----------
    x : array-like
        First sample vector (for ``kind='paired'`` or ``kind='scatter'``).
    y : array-like | None, optional
        Second sample vector of equal length.
    kind : {'paired', 'scatter'}, default 'paired'
        - ``'paired'``: paired t-test (or Wilcoxon signed-rank if ``nonparametric=True``).
        - ``'scatter'``: Pearson ``r, p`` (or Spearman ``rho, p`` if ``nonparametric=True``).
    nonparametric : bool, default False
        Use Wilcoxon (paired) or Spearman (scatter) instead of parametric tests.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``'test'``, ``'stat'``, ``'pvalue'``, ``'n'``, and
        a formatted ``'label'`` string ready for axes annotation.
    """
    xv = np.asarray(x, dtype=float).ravel()
    if y is None:
        raise ValueError("compute_summary_stats requires both x and y arrays.")
    yv = np.asarray(y, dtype=float).ravel()
    if xv.size != yv.size:
        raise ValueError(f"x ({xv.size}) and y ({yv.size}) must have equal length.")
    ok = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[ok], yv[ok]
    n = int(xv.size)
    if n < 2:
        raise ValueError("At least 2 finite paired observations are required.")

    from scipy import stats

    kind_key = str(kind).strip().lower()
    if kind_key == "paired":
        if nonparametric:
            diff = xv - yv
            if np.allclose(diff, 0.0):
                stat, pval = 0.0, 1.0
            else:
                res = stats.wilcoxon(xv, yv)
                stat, pval = float(res.statistic), float(res.pvalue)
            test_name = "wilcoxon"
            p_str = "p < 0.001" if pval < 0.001 else f"p = {pval:.3f}"
            label = f"W = {stat:.1f}, {p_str}"
        else:
            res = stats.ttest_rel(xv, yv)
            stat = float(np.nan_to_num(res.statistic, nan=0.0))
            pval = float(np.nan_to_num(res.pvalue, nan=1.0))
            test_name = "ttest_rel"
            p_str = "p < 0.001" if pval < 0.001 else f"p = {pval:.3f}"
            label = f"t({n - 1}) = {stat:.2f}, {p_str}"
        return {"test": test_name, "stat": stat, "pvalue": pval, "n": n, "label": label}

    if kind_key in ("scatter", "correlation"):
        if nonparametric:
            res = stats.spearmanr(xv, yv)
            r_val = float(np.nan_to_num(res.statistic, nan=0.0))
            pval = float(np.nan_to_num(res.pvalue, nan=1.0))
            test_name = "spearman"
            p_str = "p < 0.001" if pval < 0.001 else f"p = {pval:.3f}"
            label = f"ρ = {r_val:.2f}, {p_str}"
        else:
            res = stats.pearsonr(xv, yv)
            r_val = float(np.nan_to_num(res.statistic, nan=0.0))
            pval = float(np.nan_to_num(res.pvalue, nan=1.0))
            test_name = "pearson"
            p_str = "p < 0.001" if pval < 0.001 else f"p = {pval:.3f}"
            label = f"r = {r_val:.2f}, {p_str}"
        return {"test": test_name, "r": r_val, "stat": r_val, "pvalue": pval, "n": n, "label": label}

    raise ValueError(f"Unsupported summary stats kind {kind!r}; expected 'paired' or 'scatter'.")


__all__ = [
    "align_templates",
    "apply_tfr_baseline",
    "backfit_microstates",
    "compare_microstate_approaches",
    "compute_gfp",
    "compute_paired_or_onesample_stats",
    "compute_summary_stats",
    "ensure_average_ref",
    "extract_gfp_peaks",
    "order_subject_sequences",
]
