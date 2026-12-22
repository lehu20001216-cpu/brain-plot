"""Behavioral & psychometric domain namespace (``brainplot.behavior`` / ``bp.behavior``).

Covers raincloud/box/violin/bar behavioral plots, distribution diagnostics
(ECDF, histogram, Q-Q, paired), and grammar-of-graphics layered plots.
Correlation/scatter/forest plots route to :mod:`brainplot.stats`::

    import brainplot as bp

    disp = bp.behavior.raincloud(df, x="condition", y="rt_ms")
    disp = bp.behavior.ecdf(df, value="rt_ms", group="condition")
    disp = bp.behavior.plot(df, x="alpha_db", y="accuracy", hue="condition", kind="grammar", geom="point")
"""

from __future__ import annotations

from typing import Any

from ._display import Display
from ._namespace import FIGURES, figure_getattr, validate_kind
from ._parts import LOOKS
from ._pipeline import (
    apply_post_plot_options,
    collect_post_plot_options,
    extract_style_overrides,
    prepare_axes_and_cax,
    root_figure,
    scoped_style,
)
from ._signature import takes

__all__ = ["plot"]

_BEHAVIOR_KINDS = (
    *FIGURES["behavior"],
    "grammar",
    "scatter",
    "forest",
)


def plot(
    data: Any,
    *,
    kind: str = "points",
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
    kind : str, default 'points'
        ``'points'`` (each value, mean and 95% CI), ``'paired'`` (each subject joined across any number of
        conditions, with mean and 95% CI unless ``ci=False``), ``'interaction'``, ``'raincloud'``, ``'box'``,
        ``'violin'``, ``'bar'``, ``'histogram'``, ``'ecdf'``, ``'qq'``, ``'quantiles'`` (difference at each percentile,
        ``{name: (n_subjects, n_percentiles)}`` with ``times`` the percentiles), ``'scatter'``, ``'forest'`` or ``'grammar'``.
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
    kind = validate_kind(kind, _BEHAVIOR_KINDS, "behavior", kwargs)
    if ax is not None:
        kwargs["ax"] = ax
    if subfig is not None:
        kwargs["subfig"] = subfig
    if cax is not None:
        kwargs["cax"] = cax
    if style is not None:
        kwargs["style"] = style

    compose = bool(kwargs.pop("compose", False))
    if kind in ("scatter", "forest"):
        from . import stats

        return stats.plot(data, kind=kind, **kwargs)
    if kind == "paired":
        for new, old in (("x", "group"), ("y", "value")):
            if old in kwargs:
                kwargs[new] = kwargs.pop(old)
        if kwargs.get("annotate_stats"):
            from . import stats

            return stats.plot(data, kind="paired", **kwargs)
        kwargs = {k: v for k, v in kwargs.items() if k not in ("annotate_stats", "nonparametric")}
    if kind == "quantiles":
        from . import stats

        labels = {"time_unit": None, "xlabel": "Percentile", "ylabel": "Difference"}
        return stats.plot(data, kind="timecourse", **{**labels, **kwargs})

    post_opts = collect_post_plot_options(kwargs)
    strict = takes(kind) if kind in ("points", "interaction") else ()
    style_ov = extract_style_overrides(kwargs, figure=kind if kind in LOOKS else None, takes=strict)

    with scoped_style(style_ov) as active:
        prepare_axes_and_cax(kwargs, with_cax=False)

        if kind == "grammar":
            from ._render.modalities import plot_grammar

            ax_out = plot_grammar(data, **kwargs)
            disp = Display(root_figure(ax_out), ax_out, kind="grammar")
            return apply_post_plot_options(disp, post_opts, active=active)

        if kind in ("ecdf", "histogram", "qq"):
            from ._render.modalities import plot_distribution

            dist_kind = "hist" if kind == "histogram" else kind
            ax_out = plot_distribution(data, kind=dist_kind, **kwargs)
            disp = Display(root_figure(ax_out), ax_out, kind="distribution")
            return apply_post_plot_options(disp, post_opts, active=active)

        from ._render.modalities import plot_behavior

        ax_out = plot_behavior(data, kind={"points": "point_ci", "paired": "paired_points"}.get(kind, kind), **kwargs)
        guides = []
        if compose and ax_out.get_legend() is not None:  # the composed figure draws one shared legend
            from ._compose import extract_legend_guide

            guides = [extract_legend_guide(ax_out)]
            ax_out.get_legend().remove()
        disp = Display(root_figure(ax_out), ax_out, kind="behavior", guides=guides)
        return apply_post_plot_options(disp, post_opts, active=active)


__getattr__ = figure_getattr(__name__)
