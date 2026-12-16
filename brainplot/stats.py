"""Statistical visualization domain namespace (``brainplot.stats`` / ``bp.stats``).

Covers cluster-permutation rasters, paired/scatter/forest statistical summaries,
distribution diagnostics, connectivity matrices, and candidate window helpers::

    import brainplot as bp

    disp = bp.stats.plot(tvals, kind="cluster", times=times, channels=ch_names, sig_mask=mask)
    disp = bp.stats.plot(df, x="rt", y="acc", kind="scatter")
    disp = bp.stats.plot(corr_mat, labels=roi_names, kind="conn")
    windows = bp.stats.find_windows("spec.json")
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ._adapters import is_spec_input
from ._display import Display
from ._namespace import make_callable_namespace, validate_kind

__all__ = ["plot", "cluster", "find_windows"]

_STATS_KINDS = (
    "paired",
    "scatter",
    "forest",
    "cluster",
    "conn",
    "matrix",
    "circle",
    "distribution",
    "ecdf",
    "hist",
    "qq",
)


def plot(
    data: Any,
    *,
    kind: str = "paired",
    show: bool | int = True,
    **kwargs: Any,
) -> Display | list[Path]:
    """Plot statistical summaries, cluster-permutation rasters, connectivity, or distributions.

    Parameters
    ----------
    data : pandas.DataFrame | Mapping | array-like | str | Path | dict
        Input statistical table, statistic matrix, connectivity matrix, or declarative spec.
    kind : {'paired', 'scatter', 'forest', 'cluster', 'conn', 'matrix', 'circle', 'distribution', 'ecdf', 'hist', 'qq'}, default 'paired'
        Plot type within the statistics domain.
    show : bool | int, default True
        Display PNGs inline in notebooks (declarative spec mode).
    **kwargs
        Forwarded to the underlying renderer.

    Returns
    -------
    Display | list[Path]
        :class:`brainplot.Display` in direct in-process mode; ``list[Path]`` in spec mode.
    """
    import brainplot as _bp

    validate_kind(kind, _STATS_KINDS, "stats")

    if kind == "cluster":
        if is_spec_input(data):
            return _bp._plot("cluster", data, show)
        import numpy as np

        from ._render.spectral import plot_cluster_raster
        from .compute import compute_paired_or_onesample_stats

        if "ch_names" in kwargs and "channels" not in kwargs:
            kwargs["channels"] = kwargs.pop("ch_names")
        stat_method = kwargs.pop("stat_method", "fdr")
        alpha = float(kwargs.pop("alpha", 0.05))

        def _as_3d_subject_tensor(obj: Any) -> tuple[np.ndarray, Any, Any]:
            if (
                isinstance(obj, list)
                and obj
                and (type(obj[0]).__module__ or "").startswith("mne")
                and "Evoked" in type(obj[0]).__name__
            ):
                tensor = np.stack([np.asarray(ev.data, dtype=float) for ev in obj], axis=0)
                return tensor, np.asarray(obj[0].times, dtype=float), list(obj[0].ch_names)
            return np.asarray(obj, dtype=float), None, None

        plot_vals = data
        stat_res = None
        if isinstance(data, tuple) and len(data) == 2:
            a_arr, t_a, ch_a = _as_3d_subject_tensor(data[0])
            b_arr, _, _ = _as_3d_subject_tensor(data[1])
            if a_arr.ndim == 3 and b_arr.ndim == 3:
                stat_res = compute_paired_or_onesample_stats(a_arr, b_arr, method=stat_method, alpha=alpha)
                plot_vals = stat_res["tvals"]
                kwargs.setdefault("sig_mask", stat_res["sig_mask"])
                if t_a is not None and "times" not in kwargs:
                    kwargs["times"] = t_a
                if ch_a is not None and "channels" not in kwargs:
                    kwargs["channels"] = ch_a
        else:
            arr_3d, t_a, ch_a = _as_3d_subject_tensor(data)
            if arr_3d.ndim == 3:
                stat_res = compute_paired_or_onesample_stats(arr_3d, method=stat_method, alpha=alpha)
                plot_vals = stat_res["tvals"]
                kwargs.setdefault("sig_mask", stat_res["sig_mask"])
                if t_a is not None and "times" not in kwargs:
                    kwargs["times"] = t_a
                if ch_a is not None and "channels" not in kwargs:
                    kwargs["channels"] = ch_a

        ax = plot_cluster_raster(plot_vals, **kwargs)
        if stat_res is not None:
            ax._brainplot_stats = stat_res
            ax.figure._brainplot_provenance = {
                "steps": [
                    {
                        "step": "cluster_stat_test",
                        "status": "applied",
                        "params": {"method": stat_method, "alpha": alpha},
                    }
                ]
            }
        return _bp._wrap_display(ax, kind="cluster")

    if kind in ("conn", "matrix", "circle"):
        if is_spec_input(data):
            return _bp._plot("conn", data, show)
        from ._render.modalities import plot_conn
        from .compute import compute_connectivity

        compute_method = kwargs.pop("compute", None)
        sfreq = kwargs.pop("sfreq", None)
        fmin = float(kwargs.pop("fmin", 8.0))
        fmax = float(kwargs.pop("fmax", 12.0))
        plot_mat = (
            compute_connectivity(data, method=compute_method, sfreq=sfreq, fmin=fmin, fmax=fmax)
            if compute_method is not None
            else data
        )

        conn_kind = "matrix" if kind == "conn" else kind
        ax = plot_conn(plot_mat, kind=conn_kind, **kwargs)
        if compute_method is not None:
            ax.figure._brainplot_provenance = {
                "steps": [
                    {
                        "step": "compute_connectivity",
                        "status": "applied",
                        "params": {"method": compute_method, "fmin": fmin, "fmax": fmax},
                    }
                ]
            }
        return _bp._wrap_display(ax, kind="conn")

    if kind in ("distribution", "ecdf", "hist", "qq"):
        if is_spec_input(data):
            return _bp._plot("distribution", data, show)
        from ._render.modalities import plot_distribution

        dist_kind = "ecdf" if kind == "distribution" else kind
        ax = plot_distribution(data, kind=dist_kind, **kwargs)
        return _bp._wrap_display(ax, kind="distribution")

    if is_spec_input(data):
        return _bp._plot("stats", data, show)
    from ._render.modalities import plot_stats

    annotate_stats = bool(kwargs.pop("annotate_stats", False))
    nonparametric = bool(kwargs.pop("nonparametric", False))
    ax = plot_stats(data, kind=kind, **kwargs)

    if annotate_stats and kind in ("paired", "scatter"):
        from collections.abc import Mapping

        import numpy as np

        from ._render._axes import house_font
        from .compute import compute_summary_stats

        xv = yv = None
        if kind == "scatter":
            x_col = kwargs.get("x")
            y_col = kwargs.get("y")
            if hasattr(data, "columns"):
                num_cols = list(data.select_dtypes(include=[np.number]).columns)
                xc = x_col or (num_cols[0] if len(num_cols) >= 2 else None)
                yc = y_col or (num_cols[1] if len(num_cols) >= 2 else None)
                if xc is not None and yc is not None:
                    xv = np.asarray(data[xc], dtype=float)
                    yv = np.asarray(data[yc], dtype=float)
            elif isinstance(data, Mapping):
                keys = list(data.keys())
                xc = x_col or (keys[0] if len(keys) >= 2 else None)
                yc = y_col or (keys[1] if len(keys) >= 2 else None)
                if xc is not None and yc is not None:
                    xv = np.asarray(data[xc], dtype=float)
                    yv = np.asarray(data[yc], dtype=float)
        else:  # paired
            if isinstance(data, Mapping):
                vals = list(data.values())
                if len(vals) >= 2:
                    xv = np.asarray(vals[0], dtype=float)
                    yv = np.asarray(vals[1], dtype=float)
            elif hasattr(data, "columns"):
                g_col = kwargs.get("x")
                v_col = kwargs.get("y")
                if g_col and v_col:
                    groups = list(dict.fromkeys(data[g_col]))
                    if len(groups) >= 2:
                        xv = np.asarray(data.loc[data[g_col] == groups[0], v_col], dtype=float)
                        yv = np.asarray(data.loc[data[g_col] == groups[1], v_col], dtype=float)
            else:
                arr = np.asarray(data, dtype=float)
                if arr.ndim == 2 and arr.shape[0] >= 2:
                    xv, yv = arr[0], arr[1]

        if xv is not None and yv is not None and xv.size == yv.size and xv.size >= 2:
            stat_res = compute_summary_stats(xv, yv, kind=kind, nonparametric=nonparametric)
            ax.text(
                0.04,
                0.96,
                stat_res["label"],
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontproperties=house_font(6.5),
                color="#1E293B",
            )
            ax._brainplot_stats = stat_res
            ax.figure._brainplot_provenance = {
                "steps": [
                    {
                        "step": "compute_summary_stats",
                        "status": "applied",
                        "params": {"kind": kind, "test": stat_res["test"], "nonparametric": nonparametric},
                    }
                ]
            }

    return _bp._wrap_display(ax, kind="stats")


def cluster(data: Any, *, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    """Convenience alias for ``bp.stats.plot(data, kind='cluster', ...)``."""
    return plot(data, kind="cluster", show=show, **kwargs)


def find_windows(spec: str | os.PathLike[str] | dict[str, Any]) -> list[dict[str, Any]]:
    """Suggest heuristic candidate ERP component windows from a declarative spec."""
    import brainplot as _bp

    return _bp._run_erp_windows(spec)


def _legacy_call(spec_or_data: Any, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    kind = kwargs.pop("kind", "paired")
    return plot(spec_or_data, kind=kind, show=show, **kwargs)


make_callable_namespace(
    __name__,
    _legacy_call,
    old_name="brainplot.stats(...)",
    new_target="brainplot.stats.plot(...)",
)
