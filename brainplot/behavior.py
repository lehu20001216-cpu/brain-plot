"""Behavioral & psychometric domain namespace (``brainplot.behavior`` / ``bp.behavior``).

Covers raincloud/box/violin/bar behavioral plots, distribution diagnostics
(ECDF, histogram, Q-Q, paired), and grammar-of-graphics layered plots.
Correlation/scatter/forest plots route to :mod:`brainplot.stats`::

    import brainplot as bp

    disp = bp.behavior.raincloud(df, x="condition", y="rt_ms")
    disp = bp.behavior.ecdf(df, x="rt_ms", hue="condition")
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

        _check_percentiles(kwargs.get("times"))
        from_table = hasattr(data, "columns") and hasattr(data, "groupby")
        if from_table:
            data, kwargs = _quantiles_from_table(data, kwargs)
        labels = {"time_unit": None, "xlabel": "Percentile", "ylabel": "Difference" if from_table else "Value"}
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
            from ._render.modalities import plot_distribution, refuse_distribution_y

            refuse_distribution_y(kind, kwargs)
            dist_kind = "hist" if kind == "histogram" else kind
            ax_out = plot_distribution(data, kind=dist_kind, **kwargs)
            disp = Display(root_figure(ax_out), ax_out, kind="distribution")
            return apply_post_plot_options(disp, post_opts, active=active)

        from ._render.modalities import plot_behavior

        ax_out = plot_behavior(data, kind={"points": "point_ci", "paired": "paired_points"}.get(kind, kind), **kwargs)
        guides = []
        if compose and ax_out.get_legend() is not None:  # the composed figure draws one shared legend
            from ._guides import extract_legend_guide

            guides = [extract_legend_guide(ax_out)]
            ax_out.get_legend().remove()
        disp = Display(root_figure(ax_out), ax_out, kind="behavior", guides=guides)
        return apply_post_plot_options(disp, post_opts, active=active)


def _check_percentiles(times: Any) -> None:
    """Refuse seconds, milliseconds and proportions, which would stand on an axis named Percentile."""
    import numpy as np

    if times is None or not np.size(times):
        return
    lo, hi = float(np.min(times)), float(np.max(times))
    if lo >= 0 and 5 <= hi <= 100:
        return
    fix = " Multiply proportions by 100." if 0 <= lo and hi <= 1 else ""
    raise ValueError(
        f"times= of quantiles are percentiles from 0 to 100; got {lo:g} to {hi:g}.{fix} "
        "For a curve over time use stats.timecourse."
    )


def _quantiles_from_table(data: Any, kwargs: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Compute per-subject percentile differences from a long trial table."""
    import numpy as np

    from ._people import one_name_each
    from ._render.modalities import all_levels, subject_column

    x, y, hue, order = (kwargs.pop(k, None) for k in ("x", "y", "hue", "order"))
    if x is None or y is None:
        raise ValueError("quantiles of a table requires x= (condition column) and y= (value column).")
    for col in (x, y, *([hue] if hue is not None else [])):
        if col not in data.columns:
            raise ValueError(f"Column {col!r} not found; available: {list(data.columns)}.")
    curves = all_levels(data, ())  # before the table is changed
    data = one_name_each(data, kwargs)
    who = subject_column(data, kwargs.pop("subject", None))
    if who is None:
        raise ValueError(
            f"quantiles needs a column that names the people; say which with subject=. Columns: {list(data.columns)}."
        )
    pcts = np.asarray(kwargs.get("times") if kwargs.get("times") is not None else np.arange(10.0, 100.0, 10.0), float)
    kwargs["times"] = pcts
    data = data.dropna(subset=[x, y])
    names = data[x].astype(str)
    levels = list(dict.fromkeys(names)) if order is None else [str(v) for v in order]
    if len(levels) != 2:
        raise ValueError(
            f"quantiles compares two levels of {x!r} (got {levels}); choose two with order=[first, second]."
        )
    first, second = levels
    curve = "" if hue is None else data[hue].astype(str)
    diffs: dict[str, list[np.ndarray]] = {}
    most = 0
    for (name, person), rows in data.assign(_curve=curve, _level=names).groupby(["_curve", who], sort=False):
        a, b = (rows.loc[rows["_level"] == v, y].to_numpy(dtype=float) for v in levels)
        if a.size == 0 or b.size == 0:
            raise ValueError(f"{person} has no values for {second if a.size else first!r} in {x!r}.")
        most = max(most, a.size, b.size)
        diffs.setdefault(name, []).append(np.percentile(a, pcts) - np.percentile(b, pcts))
    if most < 2:  # a percentile of one value is that value: flat lines
        raise ValueError(f"quantiles needs the single trials; the table has one value of {y!r} per person and level.")
    kwargs.setdefault("ylabel", f"{first} − {second}")
    if curves:  # one panel of several: the looks go by the levels of all of them
        from ._parts import with_colors_and_dashes
        from ._render._axes import resolve_active_style

        active = resolve_active_style(kwargs.get("style"))
        active, dashes = with_colors_and_dashes(active, kwargs.get("colors"), curves, kwargs.get("linestyles"))
        shown = [k for k in curves if k in diffs]
        at = [curves.index(k) for k in shown]
        kwargs["colors"] = [active.colors[i % len(active.colors)] for i in at]
        kwargs["linestyles"] = [dashes[i] for i in at]
        diffs = {k: diffs[k] for k in shown}
    return {k: np.stack(v, axis=0) for k, v in diffs.items()}, kwargs


__getattr__ = figure_getattr(__name__)
