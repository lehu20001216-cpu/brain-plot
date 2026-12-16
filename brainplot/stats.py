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
        from ._render.spectral import plot_cluster_raster

        ax = plot_cluster_raster(data, **kwargs)
        return _bp._wrap_display(ax, kind="cluster")

    if kind in ("conn", "matrix", "circle"):
        if is_spec_input(data):
            return _bp._plot("conn", data, show)
        from ._render.modalities import plot_conn

        conn_kind = "matrix" if kind == "conn" else kind
        ax = plot_conn(data, kind=conn_kind, **kwargs)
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

    ax = plot_stats(data, kind=kind, **kwargs)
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
