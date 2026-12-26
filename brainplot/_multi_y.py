"""Multi-measure ``y=[...]`` composition through ``bp.compose``.

When a caller passes a list/tuple of measure columns such as ``y=["RT", "ACC"]``
to any figure that accepts ``y=``, this module builds one panel per measure
(with its own y axis and label, and one shared key) via ``bp.compose``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ._auto import AUTO, OF_VALUES, is_off, say, table_roles
from ._design import _panels, _positions, _with_all_levels, shown
from ._panels import panel_maker
from ._parts import trial
from ._pipeline import apply_post_plot_options, collect_post_plot_options

__all__ = ["draw_multi_y", "is_multi_y"]


def is_multi_y(figure: str | None, kwargs: Mapping[str, Any]) -> bool:
    """Return True when ``y=`` is a non-string sequence of column names for a figure taking ``y``."""
    if figure is None:
        return False
    y = kwargs.get("y")
    if not isinstance(y, (list, tuple)):
        return False
    from ._signature import takes

    return "y" in takes(figure) or "y" in AUTO.get(figure, ())


def _validate_measures(y: Sequence[Any], data: Any, caller: str, kwargs: Mapping[str, Any]) -> list[str]:
    if not y:
        raise ValueError(f"{caller}: y= list must contain at least one column name.")
    if any(not isinstance(col, str) for col in y):
        raise TypeError(f"{caller}: y= sequence must contain column names (str); got {list(y)!r}.")
    if kwargs.get("ax") is not None or kwargs.get("subfig") is not None:
        raise ValueError(
            f"{caller}: y={list(y)!r} draws one panel per measure and cannot be drawn into a single ax/subfig."
        )
    measures = list(y)
    if hasattr(data, "columns"):
        missing = [c for c in measures if c not in data.columns]
        if missing:
            raise ValueError(f"{caller}: column {missing[0]!r} not found; available: {list(data.columns)}.")
    return measures


def _resolve_split_for_multi_y(
    data: Any,
    figure: str,
    measures: list[str],
    split: Any,
    factors: Any,
    kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any], list[Any]]:
    """Resolve auto roles (x, hue, split) once across all measures, excluding all y columns from factors."""
    table = hasattr(data, "columns") and hasattr(data, "groupby")
    places = _positions(data, split, factors, table)
    chosen: dict[str, Any] = {}
    unseen: list[Any] = []
    if table and figure in OF_VALUES:
        from ._render.modalities import subject_column

        who = kwargs.get("subject") if kwargs.get("subject") is not None else subject_column(data)
        probe = data.drop(columns=[c for c in measures[1:] if c in data.columns])
        roles, unseen = table_roles(probe, {**kwargs, "y": measures[0], "split": split}, who, figure)
        roles.pop("y", None)
        chosen.update(roles)
        if "hue" in kwargs and is_off(kwargs["hue"]):
            kwargs["hue"] = None
        if "split" in roles:
            places = roles["split"] if isinstance(roles["split"], tuple) else (roles["split"],)
        kwargs.update({k: v for k, v in roles.items() if k != "split"})
    return places, chosen, unseen


def _per_measure_opt(value: Any, measures: list[str], name: str, caller: str) -> list[Any]:
    if value is None:
        return [None] * len(measures)
    if isinstance(value, Mapping) and set(value) <= set(measures):
        return [value.get(m) for m in measures]
    if isinstance(value, (list, tuple)) and not isinstance(value, str):
        if len(value) != len(measures):
            raise ValueError(f"{caller}: {name}= length ({len(value)}) must match y= length ({len(measures)}).")
        return list(value)
    return [value] * len(measures)


def _per_measure_ylim(ylim: Any, measures: list[str], caller: str) -> list[Any]:
    if ylim is None:
        return [None] * len(measures)
    if isinstance(ylim, Mapping):
        unknown = [k for k in ylim if k not in measures]
        if unknown:
            raise ValueError(f"{caller}: unknown measure {unknown[0]!r} in ylim=; expected keys in {measures}.")
        return [ylim.get(m) for m in measures]
    if isinstance(ylim, (list, tuple)) and len(ylim) == len(measures):
        if all(v is None or (isinstance(v, (list, tuple)) and len(v) == 2) for v in ylim):
            return list(ylim)
    raise ValueError(
        f"{caller}: ylim= with y={measures!r} needs one (lo, hi) per measure, "
        f"e.g. ylim={{{measures[0]!r}: (lo, hi), {measures[1]!r}: (lo, hi)}} or ylim=[(lo1, hi1), (lo2, hi2)]."
    )


def draw_multi_y(
    draw: Callable[..., Any],
    domain: str,
    short: str,
    figure: str,
    data: Any,
    rest: list[Any],
    split: Any,
    factors: Any,
    within: Any,
    kwargs: dict[str, Any],
) -> Any:
    """Render one panel per measure in ``y=[...]`` via ``bp.compose``."""
    from ._assemble import compose
    from ._signature import takes

    caller = f"bp.{domain}.{short}"
    measures = _validate_measures(kwargs.pop("y"), data, caller, kwargs)
    if len(measures) == 1:
        return draw(data, *rest, y=measures[0], split=split, factors=factors, within=within, **kwargs)

    post_opts = collect_post_plot_options(kwargs)
    style = kwargs.pop("style", None)
    size_mm = kwargs.pop("size_mm", None)
    ylabels = _per_measure_opt(post_opts.pop("ylabel", None), measures, "ylabel", caller)
    ylims = _per_measure_ylim(post_opts.pop("ylim", None), measures, caller)
    p_by_m = _per_measure_opt(kwargs.pop("p_values", None), measures, "p_values", caller)

    places, chosen, unseen = _resolve_split_for_multi_y(data, figure, measures, split, factors, kwargs)
    say(chosen, unseen)

    table = hasattr(data, "columns") and hasattr(data, "groupby")
    make_panel = panel_maker(f"{domain}.{short}", draw)
    if table:
        data = _with_all_levels(data, takes(figure), kwargs)
    base_kw = {k: v for k, v in kwargs.items() if v is not None}
    if within is not None:
        base_kw["within"] = within

    if not places:
        row = []
        for m, ylab, ylim_m, pv in zip(measures, ylabels, ylims, p_by_m):
            kw = {**base_kw, "y": m, "split": False}
            if ylab is not None:
                kw["ylabel"] = ylab
            if ylim_m is not None:
                kw["ylim"] = ylim_m
            if pv is not None:
                kw["p_values"] = pv
            row.append(make_panel(data, *rest, **kw))
        disp = compose(row, style=style, size_mm=size_mm)
        return apply_post_plot_options(disp, post_opts)

    levels, cells = _panels(data, places, table, base_kw)
    order = list(cells)
    names = dict(zip(order, shown(map("/".join, order))))
    rows = []
    for r_i, (m, ylab, ylim_m, pv) in enumerate(zip(measures, ylabels, ylims, p_by_m)):
        row = []
        for cell in order:
            cell_data, only = cells[cell]
            kw = {**base_kw, **only, "y": m, "split": False}
            if ylab is not None:
                kw["ylabel"] = ylab
            if pv is not None:
                kw["p_values"] = pv
            row.append((cell_data, kw))
        if ylim_m is None:  # one scale for the panels of a measure
            with trial():
                seen = [draw(cell_data, *rest, style=style, **kw).ax.get_ylim() for cell_data, kw in row]
            ylim_m = (min(map(min, seen)), max(map(max, seen)))
        titles = [names[cell] if r_i == 0 else None for cell in order]
        rows.append([make_panel(d, *rest, title=t, ylim=ylim_m, **kw) for t, (d, kw) in zip(titles, row)])
    disp = compose(*rows, style=style, size_mm=size_mm)
    return apply_post_plot_options(disp, post_opts)
