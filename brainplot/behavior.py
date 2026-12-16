"""Behavioral & psychometric domain namespace (``brainplot.behavior`` / ``bp.behavior``).

Covers raincloud/box/violin/bar behavioral plots, distribution diagnostics
(ECDF, histogram, Q-Q, paired), correlation/scatter plots, and grammar-of-graphics
layered plots::

    import brainplot as bp

    disp = bp.behavior.plot(df, x="condition", y="rt_ms", kind="raincloud")
    disp = bp.behavior.plot(df, value="rt_ms", group="condition", kind="ecdf")
    disp = bp.behavior.plot(df, x="alpha_db", y="accuracy", hue="condition", kind="grammar", geom="point")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ._adapters import is_spec_input
from ._display import Display
from ._namespace import make_callable_namespace, validate_kind

__all__ = ["plot"]

_BEHAVIOR_KINDS = (
    "raincloud",
    "box",
    "violin",
    "bar",
    "distribution",
    "ecdf",
    "hist",
    "qq",
    "paired",
    "grammar",
    "scatter",
    "correlation",
    "forest",
)


def plot(
    data: Any,
    *,
    kind: str = "raincloud",
    show: bool | int = True,
    **kwargs: Any,
) -> Display | list[Path]:
    """Plot behavioral, psychometric, distribution, correlation, or grammar-of-graphics figures.

    Parameters
    ----------
    data : pandas.DataFrame | Mapping | array-like | str | Path | dict
        Tabular behavioral dataset, array, or declarative spec path/dict.
    kind : {'raincloud', 'box', 'violin', 'bar', 'distribution', 'ecdf', 'hist', 'qq', 'paired', 'grammar', 'scatter', 'correlation', 'forest'}, default 'raincloud'
        Plot type within the behavioral domain.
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

    validate_kind(kind, _BEHAVIOR_KINDS, "behavior")

    if kind == "grammar":
        if is_spec_input(data):
            return _bp._plot("grammar", data, show)
        from ._render.modalities import plot_grammar

        ax = plot_grammar(data, **kwargs)
        return _bp._wrap_display(ax, kind="grammar")

    if kind in ("distribution", "ecdf", "hist", "qq", "paired"):
        if is_spec_input(data):
            return _bp._plot("distribution", data, show)
        from ._render.modalities import plot_distribution

        dist_kind = "ecdf" if kind == "distribution" else kind
        ax = plot_distribution(data, kind=dist_kind, **kwargs)
        return _bp._wrap_display(ax, kind="distribution")

    if kind in ("scatter", "correlation", "forest"):
        if is_spec_input(data):
            return _bp._plot("stats", data, show)
        from ._render.modalities import plot_stats

        stats_kind = "scatter" if kind == "correlation" else kind
        ax = plot_stats(data, kind=stats_kind, **kwargs)
        return _bp._wrap_display(ax, kind="stats")

    if is_spec_input(data):
        return _bp._plot("behavior", data, show)
    from ._render.modalities import plot_behavior

    ax = plot_behavior(data, kind=kind, **kwargs)
    return _bp._wrap_display(ax, kind="behavior")


def _legacy_call(spec_or_data: Any, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    kind = kwargs.pop("kind", "raincloud")
    return plot(spec_or_data, kind=kind, show=show, **kwargs)


make_callable_namespace(
    __name__,
    _legacy_call,
    old_name="brainplot.behavior(...)",
    new_target="brainplot.behavior.plot(...)",
)
