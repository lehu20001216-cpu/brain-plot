"""Post-preprocessing scientific computation engine for ``brainplot``.

Inputs to ``brain-plot`` are assumed to be already preprocessed clean data —
this module intentionally does **not** perform raw continuous EEG preprocessing
(no band-pass filtering, bad-channel/ICA artifact removal, or epoching).
Instead, it focuses strictly on deterministic, NumPy/SciPy/MNE-based
post-preprocessing calculations required before plotting: guarded
average-reference/baseline checks with provenance, Cartool/Koenig/MNE-style
microstate clustering, template alignment, Cartool full-time-point backfitting
(Besag temporal smoothing & short-segment elimination, GEV/share/coverage/
duration/occurrence), cross-subject aggregation, TFR/PSD, connectivity, and
statistical testing helpers that connect directly to ``brainplot`` renderers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy import signal, stats
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist

from ._slide_helpers import runs as _label_runs


def _is_mne_evoked(obj: Any) -> bool:
    mod = (type(obj).__module__ or "").split(".", 1)[0]
    return mod == "mne" and "Evoked" in type(obj).__name__


def _is_mne_epochs(obj: Any) -> bool:
    mod = (type(obj).__module__ or "").split(".", 1)[0]
    return mod == "mne" and "Epochs" in type(obj).__name__


def _is_mne_raw(obj: Any) -> bool:
    mod = (type(obj).__module__ or "").split(".", 1)[0]
    return mod == "mne" and "Raw" in type(obj).__name__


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
    scale = float(np.max(np.abs(arr))) if arr.size else 0.0
    if scale == 0.0:
        return True
    max_mean = float(np.max(np.abs(arr.mean(axis=-2))))
    return max_mean <= tol * scale


def preprocess_eeg(
    data: Any,
    sfreq: float | None = None,
    *,
    average_ref: bool = True,
    baseline: tuple[float | None, float | None] | None = None,
    times: np.ndarray | Sequence[float] | None = None,
    force: bool = False,
    guard_double_process: bool = True,
    return_provenance: bool = False,
) -> Any:
    """Apply average referencing and/or baseline subtraction with double-processing guards.

    Supports ``mne.Evoked``, ``mne.BaseEpochs``, and 2-D ``(n_ch, n_times)`` or
    3-D ``(n_subj, n_ch, n_times)`` NumPy arrays without mutating the input.

    Parameters
    ----------
    data : mne.Evoked | mne.BaseEpochs | array-like
        Input EEG data. MNE objects are copied before modification.
    sfreq : float | None, optional
        Sampling frequency in Hz (used to infer a 0-based time grid if ``baseline``
        is requested on an array without explicit ``times``).
    average_ref : bool, default True
        Subtract the instantaneous mean across channels (zero-mean reference).
    baseline : tuple[float | None, float | None] | None, optional
        Baseline interval ``(tmin, tmax)`` in seconds to subtract from each channel.
    times : array-like | None, optional
        Time vector in seconds for array inputs when ``baseline`` is specified.
    force : bool, default False
        If True, apply requested steps even when double-processing guards detect
        that they were already applied.
    guard_double_process : bool, default True
        If True (default), skip average referencing or baseline correction when
        already applied to the input data (unless ``force=True``).
    return_provenance : bool, default False
        If True, return ``(preprocessed_data, provenance_dict)``.

    Returns
    -------
    mne.Evoked | mne.BaseEpochs | np.ndarray | tuple[Any, dict[str, Any]]
        Preprocessed copy of the input data (and provenance dict if requested).
    """
    steps: list[dict[str, Any]] = []

    if _is_mne_evoked(data) or _is_mne_epochs(data):
        import mne

        inst = data.copy()
        if average_ref:
            eeg_picks = mne.pick_types(inst.info, eeg=True, exclude=[])
            if len(eeg_picks) == 0:
                eeg_picks = np.arange(len(inst.ch_names))
            if _is_mne_evoked(inst):
                eeg_view = inst.data[eeg_picks]
            else:
                inst.load_data()
                eeg_view = inst._data[:, eeg_picks, :]

            has_custom_ref = bool(inst.info.get("custom_ref_applied"))
            already_ref = has_custom_ref or _is_zero_mean_across_channels(eeg_view)
            if guard_double_process and not force and already_ref:
                steps.append(
                    {
                        "step": "average_ref",
                        "status": "skipped_already_applied",
                        "params": {"force": bool(force)},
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
                        "params": {"force": bool(force)},
                    }
                )

        if baseline is not None:
            existing_bl = getattr(inst, "baseline", None)
            if guard_double_process and not force and existing_bl is not None:
                steps.append(
                    {
                        "step": "baseline",
                        "status": "skipped_already_applied",
                        "params": {
                            "baseline": tuple(baseline),
                            "existing_baseline": tuple(existing_bl)
                            if isinstance(existing_bl, (tuple, list))
                            else existing_bl,
                            "force": bool(force),
                        },
                    }
                )
            else:
                inst.apply_baseline(baseline, verbose=False)
                steps.append(
                    {
                        "step": "baseline",
                        "status": "applied",
                        "params": {"baseline": tuple(baseline), "force": bool(force)},
                    }
                )

        prov = {"steps": steps}
        return (inst, prov) if return_provenance else inst

    arr = np.asarray(data, dtype=float).copy()
    if arr.ndim not in (2, 3):
        raise ValueError(f"preprocess_eeg expects 2-D (n_ch, n_times) or 3-D (n_subj, n_ch, n_times); got {arr.shape}.")

    if average_ref:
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

    if baseline is not None:
        if len(baseline) != 2:
            raise ValueError("baseline must be a (tmin, tmax) tuple in seconds.")
        tmin, tmax = baseline
        n_t = arr.shape[-1]
        if times is not None:
            t_arr = np.asarray(times, dtype=float)
            if t_arr.ndim != 1 or t_arr.size != n_t:
                raise ValueError(f"times length ({t_arr.size}) must match data time dimension ({n_t}).")
        elif sfreq is not None and float(sfreq) > 0:
            t_arr = np.arange(n_t, dtype=float) / float(sfreq)
        else:
            raise ValueError("baseline subtraction on array inputs requires times= (or sfreq=).")
        lo = float(t_arr[0]) if tmin is None else float(tmin)
        hi = float(t_arr[-1]) if tmax is None else float(tmax)
        mask = (t_arr >= lo - 1e-12) & (t_arr <= hi + 1e-12)
        if not np.any(mask):
            raise ValueError(f"baseline window ({lo}, {hi}) contains no samples in times [{t_arr[0]}, {t_arr[-1]}].")
        b_mean = arr[..., mask].mean(axis=-1, keepdims=True)
        scale = float(np.max(np.abs(arr))) if arr.size else 0.0
        already_bl = scale == 0.0 or float(np.max(np.abs(b_mean))) <= 1e-12 * scale
        if guard_double_process and not force and already_bl:
            steps.append(
                {
                    "step": "baseline",
                    "status": "skipped_already_applied",
                    "params": {"baseline": (tmin, tmax), "force": bool(force)},
                }
            )
        else:
            arr = arr - b_mean
            steps.append(
                {
                    "step": "baseline",
                    "status": "applied",
                    "params": {"baseline": (tmin, tmax), "force": bool(force)},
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
    distance = max(1, int(round(float(min_peak_distance_ms) * float(sfreq) / 1000.0)))
    height = float(np.percentile(gfp, float(gfp_percentile))) if float(gfp_percentile) > 0.0 else None
    peaks, _ = signal.find_peaks(gfp, distance=distance, height=height)
    return np.asarray(peaks, dtype=int)


def _collect_clustering_samples(
    data: Any,
    *,
    use_gfp_peaks: bool,
    sfreq: float | None,
    min_peak_distance_ms: float,
    gfp_weighted: bool,
    subject_equal_weight: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(X_unit_avg_ref, sample_weights, gfp_values)`` from 2-D, 3-D, or MNE input."""
    if _is_mne_evoked(data):
        if sfreq is None:
            sfreq = float(data.info["sfreq"])
        arr = np.asarray(data.data, dtype=float)
    else:
        arr = np.asarray(data, dtype=float)

    if arr.ndim == 2:
        recordings = [arr]
    elif arr.ndim == 3:
        recordings = [arr[i] for i in range(arr.shape[0])]
    else:
        raise ValueError(f"Expected 2-D (n_ch, n_times) or 3-D (n_subj, n_ch, n_times) data; got {arr.shape}.")

    x_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    gfp_parts: list[np.ndarray] = []
    eff_sfreq = float(sfreq) if sfreq is not None and float(sfreq) > 0 else 1000.0

    for rec in recordings:
        gfp = compute_gfp(rec)
        if use_gfp_peaks:
            dist_ms = min_peak_distance_ms if sfreq is not None else 1.0
            peaks = extract_gfp_peaks(gfp, eff_sfreq, min_peak_distance_ms=dist_ms)
            idx = peaks if peaks.size >= 2 else np.arange(rec.shape[-1], dtype=int)
        else:
            idx = np.arange(rec.shape[-1], dtype=int)

        maps = rec[:, idx].T  # (n_sel, n_ch)
        gfp_sel = gfp[idx]
        w_sel = (gfp_sel**2) if gfp_weighted else np.ones(idx.size, dtype=float)
        w_sel = np.maximum(w_sel, 1e-12)
        if subject_equal_weight:
            w_sel = w_sel / float(np.sum(w_sel))
        x_parts.append(_unit_average_ref(maps))
        w_parts.append(w_sel)
        gfp_parts.append(np.maximum(gfp_sel, 1e-12))

    X = np.vstack(x_parts)
    w = np.concatenate(w_parts)
    gfp_all = np.concatenate(gfp_parts)
    return X, w, gfp_all


def _run_modified_kmeans(
    X: np.ndarray,
    k: int,
    w: np.ndarray,
    gfp_vals: np.ndarray,
    *,
    polarity_sensitive: bool,
    n_init: int,
    max_iter: int,
    seed: int,
) -> np.ndarray:
    n_samples, n_ch = X.shape
    if n_samples < k:
        raise ValueError(f"Cannot fit k={k} microstate templates from only {n_samples} samples.")
    w_norm = np.maximum(w, 1e-12)
    probs = w_norm / float(np.sum(w_norm))
    gfp2 = np.maximum(gfp_vals, 1e-12) ** 2
    gfp2_sum = float(np.sum(gfp2))

    best_centers: np.ndarray | None = None
    best_gev = -1.0

    for r in range(max(1, int(n_init))):
        rng = np.random.default_rng(int(seed) + r * 997)
        init_idx = rng.choice(n_samples, size=k, replace=False, p=probs)
        centers = X[init_idx].copy()

        for _ in range(max(1, int(max_iter))):
            sim = X @ centers.T
            score = sim if polarity_sensitive else np.abs(sim)
            labels = score.argmax(axis=1)
            new_centers = centers.copy()
            for c in range(k):
                mask = labels == c
                if not np.any(mask):
                    # Re-seed empty cluster to the worst-explained sample
                    best_s = score[np.arange(n_samples), labels]
                    worst = int(np.argmin(best_s))
                    new_centers[c] = X[worst]
                    continue
                Xc = X[mask]
                wc = w_norm[mask]
                if polarity_sensitive:
                    vec = np.sum(Xc * wc[:, None], axis=0)
                    if float(np.linalg.norm(vec)) < 1e-12:
                        vec = centers[c]
                else:
                    Xw = Xc * np.sqrt(wc)[:, None]
                    _, _, vt = np.linalg.svd(Xw, full_matrices=False)
                    vec = vt[0]
                    if float(vec @ centers[c]) < 0:
                        vec = -vec
                new_centers[c] = _unit_average_ref(vec)
            if np.allclose(new_centers, centers, atol=1e-5):
                centers = new_centers
                break
            centers = new_centers

        sim = X @ centers.T
        score = sim if polarity_sensitive else np.abs(sim)
        best_corr = score.max(axis=1)
        gev = float(np.sum(gfp2 * (best_corr**2)) / max(gfp2_sum, 1e-18))
        if gev > best_gev or best_centers is None:
            best_gev = gev
            best_centers = centers.copy()

    assert best_centers is not None
    return _unit_average_ref(best_centers)


def _run_aahc(
    X: np.ndarray,
    k: int,
    w: np.ndarray,
    gfp_vals: np.ndarray,
    *,
    polarity_sensitive: bool,
) -> np.ndarray:
    """Bottom-up Atomize and Agglomerate Hierarchical Clustering (AAHC)."""
    n_samples = X.shape[0]
    if n_samples < k:
        raise ValueError(f"Cannot fit k={k} AAHC templates from only {n_samples} samples.")

    # Cap initial atoms for computational tractability while keeping highest-GFP peaks
    max_atoms = 180
    if n_samples > max_atoms:
        top_idx = np.argsort(gfp_vals)[-max_atoms:]
        top_idx.sort()
        X = X[top_idx]
        w = w[top_idx]
        gfp_vals = gfp_vals[top_idx]
        n_samples = X.shape[0]

    gfp2 = np.maximum(gfp_vals, 1e-12) ** 2
    gfp2_sum = max(float(np.sum(gfp2)), 1e-18)

    # Start with one cluster per sample
    clusters: list[list[int]] = [[i] for i in range(n_samples)]
    centroids = X.copy()  # (n_clusters, n_ch)

    def _recompute_centroid(member_indices: list[int], prev: np.ndarray) -> np.ndarray:
        Xc = X[member_indices]
        wc = w[member_indices]
        if len(member_indices) == 1:
            return Xc[0]
        if polarity_sensitive:
            vec = np.sum(Xc * wc[:, None], axis=0)
            return _unit_average_ref(vec if np.linalg.norm(vec) > 1e-12 else prev)
        Xw = Xc * np.sqrt(wc)[:, None]
        _, _, vt = np.linalg.svd(Xw, full_matrices=False)
        vec = vt[0]
        if float(vec @ prev) < 0:
            vec = -vec
        return _unit_average_ref(vec)

    while len(clusters) > k:
        # Compute GEV of each cluster
        gevs = np.empty(len(clusters), dtype=float)
        for ci, members in enumerate(clusters):
            corr = X[members] @ centroids[ci]
            if not polarity_sensitive:
                corr = np.abs(corr)
            gevs[ci] = float(np.sum(gfp2[members] * (corr**2)) / gfp2_sum)

        # Drop lowest-GEV cluster and atomize its members to best remaining clusters
        drop_idx = int(np.argmin(gevs))
        dropped_members = clusters.pop(drop_idx)
        centroids = np.delete(centroids, drop_idx, axis=0)

        touched: set[int] = set()
        for m_idx in dropped_members:
            sim = centroids @ X[m_idx]
            score = sim if polarity_sensitive else np.abs(sim)
            target = int(np.argmax(score))
            clusters[target].append(m_idx)
            touched.add(target)

        for ci in touched:
            centroids[ci] = _recompute_centroid(clusters[ci], centroids[ci])

    return _unit_average_ref(centroids)


def fit_microstate_templates(
    data: Any,
    k: int,
    *,
    method: str = "modified_kmeans",
    use_gfp_peaks: bool = True,
    sfreq: float | None = None,
    min_peak_distance_ms: float = 10.0,
    gfp_weighted: bool = False,
    polarity_sensitive: bool = False,
    n_init: int = 10,
    max_iter: int = 60,
    seed: int = 0,
    subject_equal_weight: bool = False,
) -> np.ndarray:
    """Fit ``k`` unit-normalized, average-referenced microstate template topographies.

    Parameters
    ----------
    data : mne.Evoked | array-like
        2-D ``(n_ch, n_times)`` or 3-D ``(n_subj, n_ch, n_times)`` EEG array,
        or an ``mne.Evoked`` object.
    k : int
        Number of microstate templates to extract.
    method : {'modified_kmeans', 'aahc', 'pca'}, default 'modified_kmeans'
        Clustering / decomposition algorithm.
    use_gfp_peaks : bool, default True
        Cluster only local GFP peaks (Cartool/Koenig standard) rather than all samples.
    sfreq : float | None, optional
        Sampling frequency in Hz (auto-inferred from ``mne.Evoked`` when available).
    min_peak_distance_ms : float, default 10.0
        Minimum separation between GFP peaks in milliseconds.
    gfp_weighted : bool, default False
        Weight samples by ``GFP²`` when updating centroids and drawing initial seeds.
    polarity_sensitive : bool, default False
        If False (default), treat opposite polarities as identical (``|corr|`` + SVD).
        If True, preserve map polarity (signed ``corr`` + signed weighted mean).
    n_init : int, default 10
        Number of random restarts for ``modified_kmeans`` (selecting highest GEV).
    max_iter : int, default 60
        Maximum iterations per restart for ``modified_kmeans``.
    seed : int, default 0
        Random seed for deterministic reproducibility.
    subject_equal_weight : bool, default False
        When ``data`` is 3-D ``(n_subj, n_ch, n_times)``, normalize sample weights
        within each subject so every subject contributes equally.

    Returns
    -------
    np.ndarray
        Template topographies of shape ``(k, n_ch)``, average-referenced and unit-norm.
    """
    k_int = int(k)
    if k_int < 1:
        raise ValueError("k must be >= 1.")
    method_key = str(method).strip().lower()
    if method_key not in ("modified_kmeans", "aahc", "pca"):
        raise ValueError(f"Unsupported method {method!r}; expected 'modified_kmeans', 'aahc', or 'pca'.")

    X, w, gfp_vals = _collect_clustering_samples(
        data,
        use_gfp_peaks=use_gfp_peaks,
        sfreq=sfreq,
        min_peak_distance_ms=min_peak_distance_ms,
        gfp_weighted=gfp_weighted,
        subject_equal_weight=subject_equal_weight,
    )
    if X.shape[0] < k_int:
        # Fall back to all samples if peak extraction yielded fewer than k peaks
        X, w, gfp_vals = _collect_clustering_samples(
            data,
            use_gfp_peaks=False,
            sfreq=sfreq,
            min_peak_distance_ms=min_peak_distance_ms,
            gfp_weighted=gfp_weighted,
            subject_equal_weight=subject_equal_weight,
        )

    if method_key == "pca":
        Xw = X * np.sqrt(np.maximum(w, 1e-12))[:, None]
        _, _, vt = np.linalg.svd(Xw, full_matrices=False)
        if vt.shape[0] < k_int:
            raise ValueError(f"PCA rank ({vt.shape[0]}) is smaller than k={k_int}.")
        return _unit_average_ref(vt[:k_int])

    if method_key == "aahc":
        return _run_aahc(X, k_int, w, gfp_vals, polarity_sensitive=polarity_sensitive)

    return _run_modified_kmeans(
        X,
        k_int,
        w,
        gfp_vals,
        polarity_sensitive=polarity_sensitive,
        n_init=n_init,
        max_iter=max_iter,
        seed=seed,
    )


def fit_microstate_templates_2level(
    subjects_data: Any,
    k: int,
    *,
    subject_equal_weight: bool = True,
    **fit_kwargs: Any,
) -> np.ndarray:
    """Two-level group microstate clustering (subject templates → group templates).

    Fits ``k`` templates per subject in Stage 1, pools all ``n_subj * k`` subject
    templates, and clusters the pooled templates into ``k`` group templates in
    Stage 2.

    Parameters
    ----------
    subjects_data : array-like | Sequence[mne.Evoked]
        3-D array of shape ``(n_subj, n_ch, n_times)`` or sequence of
        ``(n_ch, n_times)`` arrays / ``mne.Evoked`` objects.
    k : int
        Number of microstate templates per subject and at the group level.
    subject_equal_weight : bool, default True
        If True, weight each subject's templates equally in Stage 2; if False,
        weight each subject's templates by that subject's mean ``GFP²``.
    **fit_kwargs
        Forwarded to :func:`fit_microstate_templates` (e.g., ``method``,
        ``use_gfp_peaks``, ``sfreq``, ``gfp_weighted``, ``polarity_sensitive``,
        ``n_init``, ``max_iter``, ``seed``).

    Returns
    -------
    np.ndarray
        Group microstate templates of shape ``(k, n_ch)``, average-referenced and unit-norm.
    """
    if isinstance(subjects_data, (list, tuple)):
        subj_list = [
            np.asarray(s.data, dtype=float) if _is_mne_evoked(s) else np.asarray(s, dtype=float) for s in subjects_data
        ]
        if "sfreq" not in fit_kwargs and subjects_data and _is_mne_evoked(subjects_data[0]):
            fit_kwargs = dict(fit_kwargs)
            fit_kwargs["sfreq"] = float(subjects_data[0].info["sfreq"])
    else:
        arr = np.asarray(subjects_data, dtype=float)
        if arr.ndim != 3:
            raise ValueError(f"subjects_data must be 3-D (n_subj, n_ch, n_times); got {arr.shape}.")
        subj_list = [arr[i] for i in range(arr.shape[0])]

    if not subj_list:
        raise ValueError("subjects_data must be non-empty.")

    base_seed = int(fit_kwargs.get("seed", 0))
    stage1_kw = dict(fit_kwargs)
    stage1_kw.pop("subject_equal_weight", None)

    stage1_maps: list[np.ndarray] = []
    stage2_weights: list[np.ndarray] = []
    for s_idx, rec in enumerate(subj_list):
        stage1_kw["seed"] = base_seed + s_idx * 31
        tpl_s = fit_microstate_templates(rec, k, **stage1_kw)
        stage1_maps.append(tpl_s)
        if subject_equal_weight:
            stage2_weights.append(np.ones(k, dtype=float))
        else:
            mean_gfp2 = float(np.mean(compute_gfp(rec) ** 2))
            stage2_weights.append(np.full(k, max(mean_gfp2, 1e-12), dtype=float))

    pooled = _unit_average_ref(np.vstack(stage1_maps))  # (n_subj * k, n_ch)
    w2 = np.concatenate(stage2_weights)
    gfp2_proxy = np.sqrt(w2)

    method_key = str(fit_kwargs.get("method", "modified_kmeans")).strip().lower()
    polarity_sensitive = bool(fit_kwargs.get("polarity_sensitive", False))
    n_init = int(fit_kwargs.get("n_init", 10))
    max_iter = int(fit_kwargs.get("max_iter", 60))

    if method_key == "pca":
        Xw = pooled * np.sqrt(w2)[:, None]
        _, _, vt = np.linalg.svd(Xw, full_matrices=False)
        return _unit_average_ref(vt[: int(k)])
    if method_key == "aahc":
        return _run_aahc(pooled, int(k), w2, gfp2_proxy, polarity_sensitive=polarity_sensitive)
    return _run_modified_kmeans(
        pooled,
        int(k),
        w2,
        gfp2_proxy,
        polarity_sensitive=polarity_sensitive,
        n_init=n_init,
        max_iter=max_iter,
        seed=base_seed + 10007,
    )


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
    lab = np.asarray(labels, dtype=int).copy()
    if min_samples <= 1 or lab.size <= 1:
        return lab, 0

    n_merged = 0
    while True:
        rs = _label_runs(lab)
        if len(rs) <= 1:
            break
        short = [(b - a, i, a, b) for i, (a, b, _) in enumerate(rs) if (b - a) < min_samples]
        if not short:
            break
        short.sort(key=lambda item: (item[0], item[2]))
        _, i, a, b = short[0]
        neighbors = [rs[j][2] for j in (i - 1, i + 1) if 0 <= j < len(rs)]
        if not neighbors:
            break
        best_nb = max(neighbors, key=lambda t: float(sim[a:b, t].mean()))
        lab[a:b] = best_nb
        n_merged += 1
    return lab, n_merged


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
    """Back-fit microstate templates onto ALL time points using Cartool smoothing.

    Implements full-time-point Cartool backfitting with **no unassigned ``-1`` gaps**:
    1. Assign every time point ``t`` to the template with maximum spatial correlation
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
        Dictionary containing ``labels`` (all in ``0..K-1``), ``correlations``,
        ``gfp``, ``gev``, ``gev_per_state``, ``coverage``, ``mean_duration_ms``,
        ``occurrence_per_s``, and ``provenance``.
    """
    eeg_raw = np.asarray(data.data, dtype=float) if _is_mne_evoked(data) else np.asarray(data, dtype=float)
    if eeg_raw.ndim != 2:
        raise ValueError(f"backfit_microstates expects 2-D (n_ch, n_times) data; got {eeg_raw.shape}.")
    tpls = np.asarray(templates, dtype=float)
    if tpls.ndim != 2 or tpls.shape[1] != eeg_raw.shape[0]:
        raise ValueError(f"templates shape {tpls.shape} incompatible with data channels {eeg_raw.shape[0]}.")
    if float(sfreq) <= 0:
        raise ValueError("sfreq must be positive.")

    n_states = tpls.shape[0]
    n_t = eeg_raw.shape[1]
    prov_steps: list[dict[str, Any]] = []

    if average_ref:
        x_ref, ref_prov = preprocess_eeg(
            eeg_raw,
            sfreq=sfreq,
            average_ref=True,
            force=force_ref,
            return_provenance=True,
        )
        prov_steps.extend(ref_prov["steps"])
    else:
        x_ref = eeg_raw
        prov_steps.append(
            {
                "step": "average_ref",
                "status": "skipped_disabled",
                "params": {"average_ref": False},
            }
        )

    # Step 1: Full-time-point spatial correlation assignment
    u = x_ref.T
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    t_unit = _unit_average_ref(tpls)

    raw_sim = u @ t_unit.T
    sim = raw_sim if polarity_sensitive else np.abs(raw_sim)
    raw_labels = sim.argmax(axis=1).astype(int)

    # Step 2: Cartool / Besag iterative window smoothing
    smoothed_labels, n_smooth_iters = _cartool_window_smooth(
        raw_labels,
        sim,
        smooth_window=smooth_window,
        smooth_lambda=smooth_lambda,
    )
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

    # Step 3: Short-segment elimination (< min_ms)
    min_samples = max(1, int(round(float(min_ms) * float(sfreq) / 1000.0)))
    labels, n_merged = _eliminate_short_segments(smoothed_labels, sim, min_samples)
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

    assigned_corr = sim[np.arange(n_t), labels]

    gfp = np.std(x_ref, axis=0)
    gfp2 = gfp**2
    denom = float(np.sum(gfp2))
    gev_per_state = np.zeros(n_states, dtype=float)
    if denom > 1e-18:
        for k_i in range(n_states):
            m = labels == k_i
            if np.any(m):
                gev_per_state[k_i] = float(np.sum(gfp2[m] * (assigned_corr[m] ** 2)) / denom)
    gev = float(np.clip(np.sum(gev_per_state), 0.0, 1.0))

    coverage = np.array([float(np.mean(labels == k_i)) for k_i in range(n_states)], dtype=float)

    total_sec = max(n_t / float(sfreq), 1e-12)
    mean_duration_ms = np.zeros(n_states, dtype=float)
    occurrence_per_s = np.zeros(n_states, dtype=float)
    all_runs = _label_runs(labels)
    for k_i in range(n_states):
        k_runs = [b - a for a, b, s in all_runs if s == k_i]
        if k_runs:
            mean_duration_ms[k_i] = float(np.mean(k_runs) * 1000.0 / float(sfreq))
            occurrence_per_s[k_i] = float(len(k_runs) / total_sec)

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
            vals, counts = np.unique(row, return_counts=True)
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
    dists = pdist(mat, metric="hamming")
    if float(np.max(dists)) <= 1e-12:
        idx = np.arange(n_subj, dtype=int)
        return mat.copy(), idx
    Z = linkage(dists, method="average")
    Z_opt = optimal_leaf_ordering(Z, dists)
    idx = np.asarray(leaves_list(Z_opt), dtype=int)
    return mat[idx], idx


def _default_microstate_approaches() -> list[dict[str, Any]]:
    """Return the 8 canonical scientific microstate clustering approaches."""
    return [
        {
            "title": "Group GAs · pooled",
            "subtitle": "equal weight · GFP peaks",
            "level": "1level_ga",
            "method": "modified_kmeans",
            "use_gfp_peaks": True,
            "gfp_weighted": False,
            "polarity_sensitive": False,
            "subject_equal_weight": True,
        },
        {
            "title": "Group GAs · GFP-weighted",
            "subtitle": "GFP² weight · GFP peaks",
            "level": "1level_ga",
            "method": "modified_kmeans",
            "use_gfp_peaks": True,
            "gfp_weighted": True,
            "polarity_sensitive": False,
            "subject_equal_weight": True,
        },
        {
            "title": "Subject GAs · 2-level · equal",
            "subtitle": "subject-first · equal weight",
            "level": "2level",
            "method": "modified_kmeans",
            "use_gfp_peaks": True,
            "gfp_weighted": False,
            "polarity_sensitive": False,
            "subject_equal_weight": True,
        },
        {
            "title": "Subject GAs · 2-level · GFP²",
            "subtitle": "subject-first · GFP² weight",
            "level": "2level",
            "method": "modified_kmeans",
            "use_gfp_peaks": True,
            "gfp_weighted": True,
            "polarity_sensitive": False,
            "subject_equal_weight": False,
        },
        {
            "title": "ERP · 1-level · all samples",
            "subtitle": "equal weight · all samples",
            "level": "1level_ga",
            "method": "modified_kmeans",
            "use_gfp_peaks": False,
            "gfp_weighted": False,
            "polarity_sensitive": False,
            "subject_equal_weight": True,
        },
        {
            "title": "ERP · 1-level · GFP², children equal",
            "subtitle": "pooled subjects · GFP² weight",
            "level": "1level_pooled",
            "method": "modified_kmeans",
            "use_gfp_peaks": True,
            "gfp_weighted": True,
            "polarity_sensitive": False,
            "subject_equal_weight": True,
        },
        {
            "title": "ERP · 2-level · polarity-sensitive",
            "subtitle": "signed corr · 2-stage",
            "level": "2level",
            "method": "modified_kmeans",
            "use_gfp_peaks": True,
            "gfp_weighted": False,
            "polarity_sensitive": True,
            "subject_equal_weight": True,
        },
        {
            "title": "AAHC · bottom-up · GFP peaks",
            "subtitle": "agglomerative · GFP peaks",
            "level": "1level_ga",
            "method": "aahc",
            "use_gfp_peaks": True,
            "gfp_weighted": False,
            "polarity_sensitive": False,
            "subject_equal_weight": True,
        },
    ]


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

    All approaches are fitted from ``subjects_data`` / ``grand_avg`` and
    back-fitted onto ALL time points of the **same** grand-average GFP curve and
    the **same** multi-subject recordings using Cartool window smoothing +
    short-segment elimination (zero unassigned ``-1`` gaps).

    Parameters
    ----------
    subjects_data : array-like | Sequence[mne.Evoked]
        3-D array of shape ``(n_subj, n_ch, n_times)`` or list of ``mne.Evoked``.
    times_ms : array-like, shape (n_times,)
        Real time axis in milliseconds corresponding to ``subjects_data``.
    info : mne.Info
        Sensor montage / channel metadata.
    approaches : sequence of dict | None, optional
        Custom list of approach specifications; defaults to the 8 canonical
        scientific variants.
    sfreq : float | None, optional
        Sampling frequency in Hz (inferred from ``info`` or ``times_ms`` if None).
    k_states : int, default 4
        Number of microstate templates per approach.
    min_ms : float, default 20.0
        Minimum microstate segment duration in ms for Cartool short-segment elimination.
    smooth_window : int, default 3
        Cartool/Besag smoothing half-window ``b`` in samples (``0`` to skip).
    smooth_lambda : float, default 5.0
        Cartool/Besag spatial-temporal smoothness factor ``lambda``.
    subject_order : {'original', 'dominant_state', 'cluster'}, default 'original'
        Row ordering for subject sequence ribbons in ``mode='share'``.
    seed : int, default 42
        Base random seed for deterministic clustering.
    mode : {'gfp', 'share'}, default 'gfp'
        Output mode (``'gfp'`` for Slide 14 or ``'share'`` for Slide 15).
    state_names : sequence of str | None, optional
        Optional canonical state labels of length ``k_states``.
    n_init : int, default 6
        Random restarts per modified k-means call.
    max_iter : int, default 40
        Maximum iterations per restart.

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
    subj_ref, ref_prov = preprocess_eeg(subj_arr, sfreq=sfreq, average_ref=True, return_provenance=True)
    grand_avg = subj_ref.mean(axis=0)  # (n_ch, n_times)
    n_subj, _, n_t = subj_ref.shape
    k = int(k_states)

    specs = list(approaches) if approaches is not None else _default_microstate_approaches()
    if not specs:
        raise ValueError("approaches must be non-empty.")

    ref_templates: np.ndarray | None = None
    results: list[dict[str, Any]] = []

    for idx, spec in enumerate(specs):
        level = str(spec.get("level", "1level_ga"))
        method = str(spec.get("method", "modified_kmeans"))
        use_peaks = bool(spec.get("use_gfp_peaks", True))
        gfp_w = bool(spec.get("gfp_weighted", False))
        pol_sens = bool(spec.get("polarity_sensitive", False))
        subj_eq = bool(spec.get("subject_equal_weight", True))
        app_seed = int(seed) + idx * 101

        if level == "2level":
            raw_tpls = fit_microstate_templates_2level(
                subj_ref,
                k,
                subject_equal_weight=subj_eq,
                method=method,
                use_gfp_peaks=use_peaks,
                sfreq=sfreq,
                gfp_weighted=gfp_w,
                polarity_sensitive=pol_sens,
                n_init=n_init,
                max_iter=max_iter,
                seed=app_seed,
            )
        elif level == "1level_pooled":
            raw_tpls = fit_microstate_templates(
                subj_ref,
                k,
                method=method,
                use_gfp_peaks=use_peaks,
                sfreq=sfreq,
                gfp_weighted=gfp_w,
                polarity_sensitive=pol_sens,
                n_init=n_init,
                max_iter=max_iter,
                seed=app_seed,
                subject_equal_weight=subj_eq,
            )
        else:  # 1level_ga
            raw_tpls = fit_microstate_templates(
                grand_avg,
                k,
                method=method,
                use_gfp_peaks=use_peaks,
                sfreq=sfreq,
                gfp_weighted=gfp_w,
                polarity_sensitive=pol_sens,
                n_init=n_init,
                max_iter=max_iter,
                seed=app_seed,
            )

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
    scale = float(np.max(np.abs(arr))) if arr.size else 0.0
    already_bl = False
    if guard_double_process and not force:
        if mode_key in ("mean", "percent", "zscore"):
            already_bl = scale == 0.0 or float(np.max(np.abs(b_mean))) <= 1e-12 * max(scale, 1.0)
        elif mode_key == "ratio":
            already_bl = float(np.max(np.abs(b_mean - 1.0))) <= 1e-12
        elif mode_key == "logratio":
            # Raw power is strictly positive; negative values or near-zero baseline mean indicate prior logratio
            already_bl = bool(np.any(arr <= 0.0)) or float(np.max(np.abs(b_mean))) <= 1e-12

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

    if mode_key == "mean":
        out_arr = arr - b_mean
    elif mode_key == "ratio":
        out_arr = arr / np.maximum(b_mean, 1e-30)
    elif mode_key == "logratio":
        out_arr = np.log10(np.maximum(arr, 1e-30) / np.maximum(b_mean, 1e-30))
    elif mode_key == "percent":
        out_arr = (arr - b_mean) / np.maximum(b_mean, 1e-30)
    else:  # zscore
        b_std = np.maximum(arr[..., mask].std(axis=-1, keepdims=True), 1e-30)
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


def compute_tfr_from_epochs(
    epochs: Any,
    freqs: np.ndarray | Sequence[float],
    *,
    n_cycles: float | np.ndarray | Sequence[float] | None = None,
    method: str = "morlet",
    baseline: tuple[float | None, float | None] | None = None,
    baseline_mode: str = "logratio",
    picks: Any = None,
    return_itc: bool = False,
) -> Any:
    """Compute Morlet or multitaper time-frequency representation from ``mne.BaseEpochs``.

    Parameters
    ----------
    epochs : mne.BaseEpochs
        Epoched MNE EEG/MEG data.
    freqs : array-like
        Frequencies of interest in Hz.
    n_cycles : float | array-like | None, optional
        Number of cycles per frequency (defaults to ``freqs / 2.0``, clamped >= 2.0).
    method : {'morlet', 'multitaper'}, default 'morlet'
        Time-frequency decomposition method.
    baseline : tuple[float | None, float | None] | None, optional
        Optional baseline interval ``(tmin, tmax)`` in seconds.
    baseline_mode : str, default 'logratio'
        Baseline correction mode applied to power when ``baseline`` is given.
    picks : str | sequence | None, optional
        Optional MNE channel selection.
    return_itc : bool, default False
        If True, return ``(power, itc)`` tuple; otherwise return ``power``.

    Returns
    -------
    AverageTFR | tuple[AverageTFR, AverageTFR]
        Computed average power (and optionally ITC) TFR object(s).
    """
    freqs_arr = np.asarray(freqs, dtype=float)
    cycles = np.maximum(freqs_arr / 2.0, 2.0) if n_cycles is None else n_cycles
    method_key = str(method).strip().lower()
    if method_key not in ("morlet", "multitaper"):
        raise ValueError(f"Unsupported TFR method {method!r}; expected 'morlet' or 'multitaper'.")

    ep = epochs.copy().pick(picks) if picks is not None else epochs
    if hasattr(ep, "compute_tfr"):
        res = ep.compute_tfr(
            method=method_key,
            freqs=freqs_arr,
            n_cycles=cycles,
            average=True,
            return_itc=return_itc,
            verbose=False,
        )
    else:
        from mne.time_frequency import tfr_morlet, tfr_multitaper

        fn = tfr_morlet if method_key == "morlet" else tfr_multitaper
        res = fn(ep, freqs=freqs_arr, n_cycles=cycles, return_itc=return_itc, average=True, verbose=False)

    if return_itc:
        power, itc = res
        if baseline is not None:
            power = apply_tfr_baseline(power, baseline=baseline, mode=baseline_mode)
        return power, itc
    power = res
    if baseline is not None:
        power = apply_tfr_baseline(power, baseline=baseline, mode=baseline_mode)
    return power


def compute_psd_welch(
    data: Any,
    *,
    sfreq: float | None = None,
    fmin: float = 1.0,
    fmax: float = 40.0,
    n_fft: int | None = None,
    picks: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Welch power spectral density (PSD) from MNE objects or NumPy arrays.

    Parameters
    ----------
    data : mne.BaseEpochs | mne.io.BaseRaw | array-like
        MNE ``Raw``/``Epochs`` object, or array of shape ``(n_times,)``,
        ``(n_ch, n_times)``, or ``(n_epochs, n_ch, n_times)``.
    sfreq : float | None, optional
        Sampling frequency in Hz (required for NumPy arrays; inferred for MNE objects).
    fmin, fmax : float, default 1.0, 40.0
        Frequency bounds in Hz.
    n_fft : int | None, optional
        FFT window length in samples (defaults to ``min(n_times, int(2 * sfreq))``).
    picks : str | sequence | None, optional
        Optional channel selection for MNE objects.

    Returns
    -------
    freqs : np.ndarray, shape (n_freqs,)
        Frequency bin centers in Hz within ``[fmin, fmax]``.
    psd : np.ndarray
        Welch PSD values with shape ``(n_freqs,)`` for 1-D input,
        ``(n_ch, n_freqs)`` for 2-D/Raw input, or ``(n_epochs, n_ch, n_freqs)``
        for 3-D/Epochs input.
    """
    if _is_mne_raw(data) or _is_mne_epochs(data):
        inst = data.copy().pick(picks) if picks is not None else data
        sf = float(inst.info["sfreq"])
        n_t = inst.times.size
        n_per_seg = min(n_t, int(n_fft) if n_fft is not None else max(32, int(round(2.0 * sf))))
        if hasattr(inst, "compute_psd"):
            spec = inst.compute_psd(
                method="welch",
                fmin=float(fmin),
                fmax=min(float(fmax), 0.5 * sf),
                n_fft=n_per_seg,
                n_per_seg=n_per_seg,
                verbose=False,
            )
            return np.asarray(spec.freqs, dtype=float), np.asarray(spec.get_data(), dtype=float)
        arr = np.asarray(inst.get_data(), dtype=float)
        sfreq = sf
    else:
        arr = np.asarray(data, dtype=float)
        if sfreq is None or float(sfreq) <= 0:
            raise ValueError("sfreq (positive Hz) is required for array inputs in compute_psd_welch().")

    sf = float(sfreq)
    n_t = arr.shape[-1]
    nperseg = min(n_t, int(n_fft) if n_fft is not None else max(16, int(round(2.0 * sf))))
    freqs, pxx = signal.welch(arr, fs=sf, nperseg=nperseg, axis=-1)
    keep = (freqs >= float(fmin) - 1e-12) & (freqs <= float(fmax) + 1e-12)
    if np.sum(keep) < 2:
        keep = freqs > 0
    return np.asarray(freqs[keep], dtype=float), np.asarray(pxx[..., keep], dtype=float)


def compute_connectivity(
    data: Any,
    *,
    method: str = "corr",
    sfreq: float | None = None,
    fmin: float = 8.0,
    fmax: float = 12.0,
) -> np.ndarray:
    """Compute an ``(n_nodes, n_nodes)`` connectivity matrix from time-series data.

    Parameters
    ----------
    data : array-like
        Time-series of shape ``(n_nodes, n_times)`` or ``(n_epochs, n_nodes, n_times)``.
    method : {'corr', 'coh'}, default 'corr'
        ``'corr'`` for Pearson correlation; ``'coh'`` for band-averaged
        magnitude-squared coherence across ``[fmin, fmax]``.
    sfreq : float | None, optional
        Sampling frequency in Hz (required when ``method='coh'``).
    fmin, fmax : float, default 8.0, 12.0
        Frequency band in Hz for coherence averaging.

    Returns
    -------
    np.ndarray
        Symmetric ``(n_nodes, n_nodes)`` connectivity matrix.
    """
    arr = np.asarray(data, dtype=float)
    if arr.ndim == 2:
        epochs = arr[None, :, :]
    elif arr.ndim == 3:
        epochs = arr
    else:
        raise ValueError(
            f"compute_connectivity expects 2-D (n_nodes, n_times) or 3-D (n_epochs, n_nodes, n_times); got {arr.shape}."
        )

    n_ep, n_nodes, n_t = epochs.shape
    if n_nodes < 2:
        raise ValueError("Connectivity requires at least 2 nodes.")

    method_key = str(method).strip().lower()
    if method_key == "corr":
        mats = []
        for ep in epochs:
            c = np.corrcoef(ep)
            c = np.nan_to_num(c, nan=0.0)
            np.fill_diagonal(c, 1.0)
            mats.append(c)
        return np.mean(mats, axis=0)

    if method_key == "coh":
        if sfreq is None or float(sfreq) <= 0:
            raise ValueError("sfreq (positive Hz) is required when method='coh'.")
        sf = float(sfreq)
        nperseg = min(n_t, max(16, int(round(sf))))
        mat = np.eye(n_nodes, dtype=float)
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                vals = []
                for ep in epochs:
                    f, cxy = signal.coherence(ep[i], ep[j], fs=sf, nperseg=nperseg)
                    band = (f >= float(fmin) - 1e-12) & (f <= float(fmax) + 1e-12)
                    if not np.any(band):
                        band = np.ones_like(f, dtype=bool)
                    vals.append(float(np.nanmean(cxy[band])))
                val = float(np.clip(np.mean(vals), 0.0, 1.0))
                mat[i, j] = mat[j, i] = val
        return mat

    raise ValueError(f"Unsupported connectivity method {method!r}; expected 'corr' or 'coh'.")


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
    "compute_connectivity",
    "compute_gfp",
    "compute_paired_or_onesample_stats",
    "compute_psd_welch",
    "compute_summary_stats",
    "compute_tfr_from_epochs",
    "extract_gfp_peaks",
    "fit_microstate_templates",
    "fit_microstate_templates_2level",
    "order_subject_sequences",
    "preprocess_eeg",
]
