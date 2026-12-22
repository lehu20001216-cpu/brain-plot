"""Behavioral & psychometric domain namespace (``brainplot.behavior`` / ``bp.behavior``).

Covers raincloud/box/violin/bar behavioral plots, distribution diagnostics
(ECDF, histogram, Q-Q, paired), and grammar-of-graphics layered plots.
Correlation/scatter/forest plots route to :mod:`brainplot.stats`::

    import brainplot as bp

    disp = bp.behavior.plot(df, x="condition", y="rt_ms", kind="raincloud")
    disp = bp.behavior.plot(df, value="rt_ms", group="condition", kind="ecdf")
    disp = bp.behavior.plot(df, x="alpha_db", y="accuracy", hue="condition", kind="grammar", geom="point")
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

__all__ = ["plot"]

_BEHAVIOR_KINDS = (
    "paired_points",
    "point_ci",
    "interaction",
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
    kind: str = "point_ci",
    ax: Any = None,
    subfig: Any = None,
    cax: Any = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Plot behavioral, psychometric, distribution, correlation, or grammar-of-graphics figures.

    Parameters
    ----------
    data : pandas.DataFrame | Mapping | array-like
        Tabular behavioral dataset or array.
    kind : {'raincloud', 'box', 'violin', 'bar', 'distribution', 'ecdf', 'hist', 'qq', 'paired', 'grammar', 'scatter', 'correlation', 'forest'}, default 'raincloud'
        Plot type within the behavioral domain.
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
    validate_kind(kind, _BEHAVIOR_KINDS, "behavior")

    if ax is not None:
        kwargs["ax"] = ax
    if subfig is not None:
        kwargs["subfig"] = subfig
    if cax is not None:
        kwargs["cax"] = cax
    if style is not None:
        kwargs["style"] = style

    compose = bool(kwargs.pop("compose", False))
    if kind in ("scatter", "correlation", "forest"):
        from . import stats

        stats_kind = "scatter" if kind == "correlation" else kind
        return stats.plot(data, kind=stats_kind, **kwargs)

    post_opts = collect_post_plot_options(kwargs)
    style_ov = extract_style_overrides(kwargs)

    with scoped_style(style_ov) as active:
        prepare_axes_and_cax(kwargs, with_cax=False)

        if kind == "grammar":
            from ._render.modalities import plot_grammar

            ax_out = plot_grammar(data, **kwargs)
            disp = Display(root_figure(ax_out), ax_out, kind="grammar")
            return apply_post_plot_options(disp, post_opts, active=active)

        if kind in ("distribution", "ecdf", "hist", "qq", "paired"):
            from ._render.modalities import plot_distribution

            dist_kind = "ecdf" if kind == "distribution" else kind
            ax_out = plot_distribution(data, kind=dist_kind, **kwargs)
            disp = Display(root_figure(ax_out), ax_out, kind="distribution")
            return apply_post_plot_options(disp, post_opts, active=active)

        from ._render.modalities import plot_behavior

        ax_out = plot_behavior(data, kind=kind, **kwargs)
        guides = []
        if compose and ax_out.get_legend() is not None:  # the composed figure draws one shared legend
            from ._compose import extract_legend_guide

            guides = [extract_legend_guide(ax_out)]
            ax_out.get_legend().remove()
        disp = Display(root_figure(ax_out), ax_out, kind="behavior", guides=guides)
        return apply_post_plot_options(disp, post_opts, active=active)
