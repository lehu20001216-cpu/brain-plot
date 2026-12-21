"""Statistical visualization domain namespace (``brainplot.stats`` / ``bp.stats``).

Covers cluster-permutation rasters, paired/scatter/forest statistical summaries,
distribution diagnostics, and connectivity matrices::

    import brainplot as bp

    disp = bp.stats.plot(tvals, kind="cluster", times=times, channels=ch_names, sig_mask=mask)
    disp = bp.stats.plot(df, x="rt", y="acc", kind="scatter")
    disp = bp.stats.plot(corr_mat, labels=roi_names, kind="conn")
"""

from __future__ import annotations

from typing import Any

from ._display import Display
from ._namespace import validate_kind
from ._pipeline import (
    apply_post_plot_options,
    collect_post_plot_options,
    extract_style_overrides,
    prepare_axes_and_cax,
    root_figure,
    scoped_style,
)

__all__ = ["plot", "cluster"]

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
    ax: Any = None,
    subfig: Any = None,
    cax: Any = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Plot statistical summaries, cluster-permutation rasters, connectivity, or distributions.

    Parameters
    ----------
    data : pandas.DataFrame | Mapping | array-like
        Input statistical table, statistic matrix, or connectivity matrix.
    kind : {'paired', 'scatter', 'forest', 'cluster', 'conn', 'matrix', 'circle', 'distribution', 'ecdf', 'hist', 'qq'}, default 'paired'
        Plot type within the statistics domain.
    ax, subfig, cax : matplotlib Axes / SubFigure, optional
        Optional target containers for composition inside ``bp.mosaic``.
    style : str | Style | None, optional
        Optional style preset override.
    **kwargs
        Forwarded to the underlying renderer plus post-plot options
        (``title``, ``xlabel``, ``ylabel``, ``xlim``, ``ylim``, ``caption``, ``save``).

    Returns
    -------
    Display
        :class:`brainplot.Display` handle wrapping the rendered figure.
    """
    validate_kind(kind, _STATS_KINDS, "stats")

    if ax is not None:
        kwargs["ax"] = ax
    if subfig is not None:
        kwargs["subfig"] = subfig
    if cax is not None:
        kwargs["cax"] = cax
    if style is not None:
        kwargs["style"] = style

    post_opts = collect_post_plot_options(kwargs)
    style_ov = extract_style_overrides(kwargs, keep=frozenset({"cmap"}))

    with scoped_style(style_ov) as active:
        if kind == "cluster":
            import numpy as np

            from ._render._axes import style_colorbar
            from ._render.spectral import plot_cluster_raster
            from .compute import compute_paired_or_onesample_stats

            external_cax, own_fig = prepare_axes_and_cax(kwargs, with_cax=True)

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

            ax_out = plot_cluster_raster(plot_vals, **kwargs)
            stat_lbl = str(kwargs.get("statistic", "t"))
            if external_cax is not None and ax_out.images:
                cb = root_figure(ax_out).colorbar(ax_out.images[0], cax=external_cax)
                style_colorbar(cb, vlim=ax_out.images[0].get_clim(), label=stat_lbl)
            elif own_fig and ax_out.images:
                cb = ax_out.figure.colorbar(ax_out.images[0], ax=ax_out, fraction=0.055, pad=0.04)
                style_colorbar(cb, vlim=ax_out.images[0].get_clim(), label=stat_lbl)

            if stat_res is not None:
                ax_out._brainplot_stats = stat_res
                root_figure(ax_out)._brainplot_provenance = {
                    "steps": [
                        {
                            "step": "cluster_stat_test",
                            "status": "applied",
                            "params": {"method": stat_method, "alpha": alpha},
                        }
                    ]
                }
            disp = Display(root_figure(ax_out), ax_out, kind="cluster")
            return apply_post_plot_options(disp, post_opts, active=active)

        if kind in ("conn", "matrix", "circle"):
            from ._render._axes import style_colorbar
            from ._render.modalities import plot_conn

            if kwargs.pop("compute", None) is not None:
                raise ValueError(
                    "brainplot does not estimate connectivity from raw time-series; "
                    "pass a precomputed (n_nodes, n_nodes) connectivity matrix."
                )
            conn_kind = "matrix" if kind == "conn" else kind
            external_cax, own_fig = prepare_axes_and_cax(kwargs, with_cax=True)
            ax_out = plot_conn(data, kind=conn_kind, **kwargs)
            mappable = ax_out.images[0] if ax_out.images else getattr(ax_out, "_brainplot_conn_mappable", None)
            if mappable is not None:
                if external_cax is not None:
                    cb = root_figure(ax_out).colorbar(mappable, cax=external_cax)
                    style_colorbar(cb, vlim=mappable.get_clim(), label="Connectivity")
                elif own_fig and active.name != "legacy":
                    if conn_kind == "circle":
                        ax_out.figure.subplots_adjust(left=0.04, right=0.80, top=0.90, bottom=0.05)
                        cb = ax_out.figure.colorbar(mappable, ax=ax_out, shrink=0.72, fraction=0.042, pad=0.04)
                    else:
                        ax_out.figure.set_layout_engine("constrained")
                        cb = ax_out.figure.colorbar(mappable, ax=ax_out, fraction=0.046, pad=0.04)
                    style_colorbar(cb, vlim=mappable.get_clim(), label="Connectivity")
            disp = Display(root_figure(ax_out), ax_out, kind="conn")
            return apply_post_plot_options(disp, post_opts, active=active)

        if kind in ("distribution", "ecdf", "hist", "qq"):
            from ._render.modalities import plot_distribution

            prepare_axes_and_cax(kwargs, with_cax=False)
            dist_kind = "ecdf" if kind == "distribution" else kind
            ax_out = plot_distribution(data, kind=dist_kind, **kwargs)
            disp = Display(root_figure(ax_out), ax_out, kind="distribution")
            return apply_post_plot_options(disp, post_opts, active=active)

        from ._render.modalities import plot_stats

        prepare_axes_and_cax(kwargs, with_cax=False)
        annotate_stats = bool(kwargs.pop("annotate_stats", False))
        nonparametric = bool(kwargs.pop("nonparametric", False))
        ax_out = plot_stats(data, kind=kind, **kwargs)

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
                ax_out.text(
                    0.04,
                    0.96,
                    stat_res["label"],
                    transform=ax_out.transAxes,
                    ha="left",
                    va="top",
                    fontproperties=house_font(6.5),
                    color=active.ink,
                )
                ax_out._brainplot_stats = stat_res
                root_figure(ax_out)._brainplot_provenance = {
                    "steps": [
                        {
                            "step": "compute_summary_stats",
                            "status": "applied",
                            "params": {"kind": kind, "test": stat_res["test"], "nonparametric": nonparametric},
                        }
                    ]
                }

        disp = Display(root_figure(ax_out), ax_out, kind="stats")
        return apply_post_plot_options(disp, post_opts, active=active)


def cluster(data: Any, **kwargs: Any) -> Display:
    """Convenience alias for ``bp.stats.plot(data, kind='cluster', ...)``."""
    return plot(data, kind="cluster", **kwargs)
