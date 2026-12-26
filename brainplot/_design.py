"""Factorial designs: what condition names say, one panel per level of a factor, and error bars within subjects.

A name such as ``"Face/Intact"`` holds one level per factor. The first factor sets the colour, the second a lighter
tint of it and, with no third factor, dashes; a third the line style. ``split=`` moves a factor out of the panel: one panel per level instead.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from functools import wraps
import inspect
from itertools import product
import math
import re
from typing import Any

import numpy as np

from ._auto import AUTO, OF_VALUES, UNSET, is_off
from ._inputs import averaged
from ._people import NOTE, check_averages

__all__ = ["ARGS", "design_colors", "design_dashes", "designed", "factors_of", "key_columns", "shown", "splits"]

DASHES = ("-", (0, (4.5, 1.6)), (0, (1.2, 1.3)), (0, (6, 1.5, 1.2, 1.5)))
LEVELS = "_brainplot_levels"  # in the attrs of one panel's table: the levels of hue in the whole table
ERRORS = "_brainplot_within"  # column of the values that carry the error bars once subject differences are taken out
_PAGE_MM = 170.0  # what the panels of one row may take, axis labels of the first included

# One dataset, one panel: given several datasets, they draw one panel each
_ONE = {
    *("butterfly", "erpimage", "topomap", "tfr", "generalization", "confusion", "raster", "heatmap", "connectivity"),
    *("network", "connectogram", "ribbon", "coverage", "transitions", "share", "slice", "null", "fixations"),
    *("scanpath", "position", "envelope", "traces", "microstate.gfp"),
}
_ONE_COMBINED = {
    "butterfly_topomap",
    "tfr_topomap",
    "erpimage_waveform",
    "topomap_erpimage_psd_variance",
}
_CURVES = {"waveform", "difference", "gfp", "timecourse", "quantiles", "pupil", "tanova", "decoding", "psd"}
_MEANS = {"points", "interaction", "bar", "paired"}
_MAPS = {"topomap", "butterfly", "waveform_topomap", "butterfly_topomap"}  # show the mean over people only
_HUE = {
    "waveform",
    "difference",
    "gfp",
    "waveform_topomap",
    "waveform_topomap_bar",
}  # take a table of averages with a column for the colour
_SEVERAL_PANELS = {"cortex", "ortho", "glassbrain", "templates"}

ARGS = {
    "hue": "With a table of averages (``bp.load``): the column, or two, whose values are curves of their own "
    "colour. Left out, it is what varies within people. Any other column chooses rows by its name: ``condition='Target'``, ``group=['HC', 'AD']``.",
    "split": "The factor whose levels get a panel each, all on the same scale; two factors give rows and columns. "
    "In a table, left out, it is the ``group`` of people. A "
    "column of the DataFrame or, for ``{'Face/Intact': ...}``, a name in ``factors`` or its place in the name (0, 1).",
    "factors": "Names of the factors in ``{'Face/Intact': ...}``, such as ``('Object', 'Image')``.",
    "within": "Error bars within subjects (Cousineau–Morey). ``True`` when every factor varies within subjects, else "
    "the factors that do; row i of those conditions is then the same subject. For a DataFrame pass ``True`` "
    "(the subject column says who was in which condition); for a table of averages name the column.",
    "order": "Order of conditions or factor levels, such as ``['rep', 'met', 'lit']``.",
}


def splits(figure: str) -> bool:
    """Whether the figure fits one panel, so that ``split=`` can repeat it."""
    return figure in ("waveform_topomap", "waveform_topomap_bar") or not (figure in _SEVERAL_PANELS or "_" in figure)


def design_args(figure: str) -> list[str]:
    """Those of :data:`ARGS` that the figure takes."""
    return [
        a
        for a, there in (
            ("hue", figure in _HUE),
            ("split", splits(figure)),
            ("factors", splits(figure)),
            ("within", figure in _MEANS | _CURVES),
            ("order", figure in _HUE | _CURVES | {"topomap"}),
        )
        if there
    ]


def factors_of(names: Iterable[Any]) -> list[tuple[str, ...]] | None:
    """``["Face/Intact", ...]`` as ``[("Face", "Intact"), ...]``; None unless the names cross two factors or more."""
    parts = [_levels(n) for n in names]
    if len({len(p) for p in parts}) != 1 or len(parts[0]) < 2 or len(set(parts)) < len(parts):
        return None
    levels = [len(set(f)) for f in zip(*parts)]
    return parts if min(levels) > 1 and len(parts) > max(levels) else None  # "w/o cue", "w/o tone" is not a design


def _levels(name: Any) -> tuple[str, ...]:
    return tuple(p.strip() for p in str(name).split("/"))


def shown(names: Iterable[Any]) -> list[str]:
    """The names as the figure writes them: ``Face, Intact``; a level that all of them share is left out."""
    names = list(names)
    parts = factors_of(names)
    if parts is None and len(set(names)) > 1 and len({len(p) for p in map(_levels, names)}) == 1:
        levels = list(zip(*map(_levels, names)))
        common = [f[0] for f in levels if len(set(f)) == 1]
        if common and min(map(len, common)) > 2:  # "w/o cue", "w/o tone" do not share a level
            parts = list(zip(*(f for f in levels if len(set(f)) > 1)))
    return [", ".join(p) for p in parts or [(str(n),) for n in names]]


def _places(levels: Sequence[Any]) -> list[int]:
    order = list(dict.fromkeys(levels))
    return [order.index(v) for v in levels]


def design_colors(names: Iterable[Any], colors: Sequence[Any]) -> list[Any]:
    """One colour per name: the first factor picks the colour, the second how light it is."""
    from ._color import tint

    names = list(names)
    parts = factors_of(names)
    if parts is None:
        return [colors[i % len(colors)] for i in range(len(names))]
    first, second = (_places(f) for f in list(zip(*parts))[:2])
    lightest = 0.5 if max(second) == 1 else 0.72
    return [tint(colors[i % len(colors)], lightest * j / max(second)) for i, j in zip(first, second)]


def design_dashes(names: Iterable[Any], colors: Iterable[Any]) -> list[Any]:
    """One line style per name: the last factor from the second on, or a second round through the colours."""
    names, n_colors = list(names), len(set(colors))
    parts = factors_of(names)
    if parts is None:
        rounds = [i // n_colors for i in range(len(names))]
    elif len(parts[0]) > 2:
        rounds = _places([p[2:] for p in parts])
    else:
        first, second = (_places(f) for f in zip(*parts))
        again = 1 + max(second)
        rounds = [again * (i // n_colors) + j for i, j in zip(first, second)]
    return [DASHES[r % len(DASHES)] for r in rounds]


def key_columns(names: Iterable[Any]) -> list[int]:
    """Column counts for a key, best first. Rows stay full; with crossed factors one row holds one colour."""
    names = list(names)
    n, parts = len(names), factors_of(names)
    full = [c for c in range(n, 1, -1) if n % c == 0]
    short = [c for c in (math.ceil(n / 2), math.ceil(n / 3)) if c > 1] if len(full) == 1 and n > 3 else []
    if parts is not None:
        first = [p[0] for p in parts]
        run = next((i for i, v in enumerate(first) if v != first[0]), n)
        block = run if run > 1 else len(set(first))
        full = [c for c in full if block % c == 0] or full
    return [*full, *short, 1]


# ---------------------------------------------------------------- the call


def _call_with_caller(
    fn: Callable[..., Any], figure_key: str, short: str, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Any:
    """Invoke *fn* with ``current_caller`` bound, rewriting internal renderer TypeErrors to name *short*."""
    from ._aliases import current_caller, current_user_kwargs, rewrite_type_error
    from ._parts import flat_names
    from ._signature import entry, takes

    outer = current_caller.get()
    eff_key = outer or figure_key
    eff_short = eff_key.split(".")[-1]
    token = current_caller.set(eff_key) if outer is None else None
    kw_token = current_user_kwargs.set(frozenset(kwargs)) if outer is None else None
    try:
        return fn(*args, **kwargs)
    except TypeError as exc:
        domain, _, kind = eff_key.partition(".")
        fig_entry = entry(domain, kind) if kind else None
        allowed = [*takes(fig_entry), *flat_names(fig_entry)] if fig_entry else []
        rewritten = rewrite_type_error(exc, eff_short, figure_key=eff_key, kwargs=kwargs, allowed=allowed)
        if rewritten is not None:
            raise rewritten from exc
        raise
    finally:
        if token is not None:
            current_caller.reset(token)
        if kw_token is not None:
            current_user_kwargs.reset(kw_token)


def _prepare_drawn_data(
    data: Any,
    domain: str,
    figure: str,
    fig_key: str,
    kwargs: dict[str, Any],
    table: bool,
) -> Any:
    """Validate, average map inputs, order and rename conditions before panel splitting."""
    if figure in _HUE and kwargs.get("hue") is not None:
        raise TypeError("hue= names a column of a table of averages; conditions given by name have their colours.")
    _check_data(data, f"bp.{fig_key}")
    check_averages(data, kwargs)
    if domain in ("erp", "topo") and figure in _MAPS and not {"error", "method", "uncertainty"} & set(kwargs):
        data = averaged(data)
    if not table:
        data = _in_order(data, kwargs, f"bp.{fig_key}")
    return _renamed(data, kwargs, f"bp.{fig_key}")


def _evoked_table_options(split: Any, within: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Build option dict for ``drawn_from``, preserving explicit ``split=None`` and ``hue=None``."""
    given = {k: v for k, v in kwargs.items() if v is not None or k in ("split", "hue")}
    if split is not UNSET:
        given["split"] = split
    if within is not None:
        given["within"] = within
    return given


def _normalize_split(split: Any) -> tuple[Any, Any]:
    """Normalize ``'auto'`` to ``UNSET`` and return ``(raw_split, active_split)``."""
    raw = UNSET if (isinstance(split, str) and split == "auto") else split
    active = None if (raw is UNSET or is_off(raw)) else raw
    return raw, active


def designed(plot: Callable[..., Any], domain: str, name: str | None = None) -> Callable[..., Any]:
    """``plot`` with ``split=``, ``factors=`` and ``within=``; ``name`` is the figure unless ``kind=`` says it."""
    from ._aliases import canonical_figure, figure_aliases, resolve_aliases
    from ._auto import eeg_defaults, say, without_auto
    from ._people import drawn_from, holds_evokeds
    from ._signature import entry

    default = name or inspect.signature(plot).parameters["kind"].default

    @wraps(plot)
    def draw(*args: Any, split: Any = UNSET, factors: Any = None, within: Any = None, **kwargs: Any) -> Any:
        kind = name or kwargs.get("kind", default)
        fig_key = canonical_figure(domain, kind) if isinstance(kind, str) else f"{domain}.{default}"
        short = fig_key.split(".")[-1]
        if domain in ("erp", "topo"):
            from ._handoff import loaded_for_figure

            args, kwargs = loaded_for_figure(args, kwargs, domain, short)
        if not args and "data" in kwargs and "data" not in figure_aliases(fig_key):
            args = (kwargs.pop("data"),)
        if not args:
            resolve_aliases(fig_key, kwargs, caller=short)
            return _call_with_caller(plot, fig_key, short, (), kwargs)
        resolve_aliases(fig_key, kwargs, caller=short)
        figure = entry(domain, kind) if isinstance(kind, str) else None
        if figure is None:
            if (split is not UNSET and split is not None) or (factors, within) != (None, None):
                raise TypeError(f"{short} does not take split=, factors= or within=.")
            return _call_with_caller(plot, fig_key, short, args, kwargs)
        without_auto(figure, kwargs)
        split, split_active = _normalize_split(split)
        data, *rest = args
        from ._multi_y import draw_multi_y, is_multi_y

        if is_multi_y(figure, kwargs):
            return draw_multi_y(draw, domain, short, figure, data, rest, split, factors, within, kwargs)
        if fig_key == "topo.topomap" and _shows_windows(data, rest, kwargs):
            if split is not UNSET and holds_evokeds(data):
                kwargs["split"] = split
            return _window_maps(draw, args, kwargs)
        if holds_evokeds(data):
            return drawn_from(data, figure, draw, rest, _evoked_table_options(split, within, kwargs))
        if isinstance(kwargs.get("picks"), Mapping):
            _check_region_picks_allowed(figure, fig_key, kwargs)
        if not (figure == "topomap" and rest):  # what stands second is the time
            eeg_defaults(figure, data, kwargs, whole=np.size(split_active) == 1)
        apart = kwargs.pop("_apart", False)
        chosen, unseen = kwargs.pop("_chosen", {}), kwargs.pop("_unseen", ())
        table = hasattr(data, "columns") and hasattr(data, "groupby")
        data = _prepare_drawn_data(data, domain, figure, fig_key, kwargs, table)
        within = None if within is False else within
        if figure in _ONE_COMBINED and _several(data, kwargs):
            from ._several import draw_each

            def together(*args: Any, **options: Any) -> Any:
                return _call_with_caller(plot, fig_key, short, args, options)

            return draw_each(together, short, data, rest, kwargs, chosen)
        if factors is not None and split_active is None and within is None:
            raise ValueError("factors= names the factors for split= or within=; alone it changes nothing.")
        user_split = split_active is not None
        data, places = _panel_factors(data, figure, kwargs, split_active, factors, table)
        if table:
            data, places, unseen = _values(data, figure, kwargs, split, places, chosen)
        if within is not None:
            data = _within(data, within, factors, figure, kwargs, places, table)
        if isinstance(kwargs.get("picks"), Mapping) and figure in ("waveform", "difference"):
            data, places = _regions(data, kwargs, places, f"bp.{fig_key}")
        elif apart:
            data, places = _electrodes(data, kwargs, places)
        say(chosen, unseen)
        if not places:
            return _call_with_caller(plot, fig_key, short, (data, *rest), kwargs)
        if short in ("waveform_topomap", "waveform_topomap_bar"):
            if (
                user_split and kwargs.get("overlay") is None
            ):  # the levels of split= are the panels, also with inset maps
                kwargs["overlay"] = "conditions"
            return _call_with_caller(plot, fig_key, short, (_grouped(data, places), *rest), kwargs)
        return _split(plot, domain, short, data, rest, places, table, kwargs, fixed=name is not None)

    return draw


def _shows_windows(data: Any, rest: Sequence[Any], kwargs: Mapping[str, Any]) -> bool:
    """Whether ``topomap`` draws mean maps of time windows, given or chosen, in a figure of their own."""
    from ._auto import channels_of, wants_windows
    from ._people import holds_evokeds

    if kwargs.get("windows") is not None:
        return True
    if rest or kwargs.get("ax") is not None or kwargs.get("subfig") is not None or not wants_windows(kwargs):
        return False
    return holds_evokeds(data) or len(channels_of(data)) > 1


def _check_region_picks_allowed(figure: str, fig_key: str, kwargs: Mapping[str, Any]) -> None:
    if figure == "topomap_waveform":  # its picks are named by cluster number
        return
    if figure == "gfp":
        raise ValueError(
            "bp.erp.gfp() computes the spatial spread across all electrodes and does not average regions; "
            "use bp.erp.waveform(..., picks=...) for region averages."
        )
    if figure not in ("waveform", "difference", "waveform_topomap") or kwargs.get("by") == "electrode":
        raise ValueError(
            f"bp.{fig_key}() does not average electrodes into regions (picks as a dict); "
            "use bp.erp.waveform, bp.erp.difference, or bp.erp.waveform_topomap."
        )


def _first_mne(data: Any) -> Any:
    if isinstance(data, Mapping):
        for v in data.values():
            found = _first_mne(v)
            if found is not None:
                return found
        return None
    if isinstance(data, (list, tuple)):
        for v in data:
            found = _first_mne(v)
            if found is not None:
                return found
        return None
    return data if hasattr(data, "ch_names") else None


def _regions(data: Any, kwargs: dict[str, Any], places: Sequence[int], caller: str) -> tuple[Any, tuple[int, ...]]:
    """Average each named region's electrodes into one panel, with the region name as its panel title."""
    from ._masks import validate_picks

    picks_map: Mapping[str, Any] = kwargs["picks"]
    inst = _first_mne(data)
    if inst is not None:
        validate_picks(inst, picks_map, caller=caller)
    regions = {str(region): ([chs] if isinstance(chs, str) else list(chs)) for region, chs in picks_map.items()}
    if len(regions) == 1:
        region_name, ch_list = next(iter(regions.items()))
        kwargs["picks"] = ch_list
        kwargs.setdefault("roi_label", region_name)
        return data, tuple(places)
    kwargs["picks"] = None
    kwargs["combine"] = "mean"
    kwargs.setdefault("roi_label", False)  # the panel title carries the region name

    def only(value: Any, ch_list: list[str]) -> Any:
        return [only(v, ch_list) for v in value] if isinstance(value, (list, tuple)) else value.copy().pick(ch_list)

    if not isinstance(data, Mapping):
        return {region: only(data, chs) for region, chs in regions.items()}, (0,)
    return (
        {f"{region}/{name}": only(v, chs) for region, chs in regions.items() for name, v in data.items()},
        (0, *(p + 1 for p in places)),
    )


def _in_order(data: Any, kwargs: dict[str, Any], caller: str) -> Any:
    """``data`` in the ``order=`` asked for: full condition names, or the levels of one factor."""
    if kwargs.get("order") is None:
        return data
    order = kwargs.pop("order")
    if not isinstance(data, Mapping):
        raise ValueError(f"{caller}(): order= needs named conditions; got {type(data).__name__}.")
    if isinstance(order, str) or not isinstance(order, Sequence):
        raise ValueError(f"{caller}(): order= must be a sequence of condition or level names; got {order!r}.")
    wanted = [str(v) for v in order]
    keys = list(data.keys())
    if all(w in keys for w in wanted):
        ordered_keys = [*wanted, *(k for k in keys if k not in wanted)]
        return {k: data[k] for k in ordered_keys}
    split_parts = [_levels(k) for k in keys]
    if len({len(p) for p in split_parts}) == 1 and len(split_parts[0]) >= 2:
        n_factors = len(split_parts[0])
        for pos in range(n_factors):
            col_levels = {p[pos] for p in split_parts}
            if all(w in col_levels for w in wanted):
                rank = {w: i for i, w in enumerate(wanted)}
                indexed = sorted(
                    enumerate(keys),
                    key=lambda item: (rank.get(split_parts[item[0]][pos], len(wanted)), item[0]),
                )
                return {k: data[k] for _, k in indexed}
    known_levels = sorted({p for parts in split_parts for p in parts})
    missing = [w for w in wanted if w not in keys and w not in known_levels]
    raise ValueError(
        f"{caller}(): order= names {missing!r}, which this figure does not show; "
        f"available: {known_levels if known_levels != sorted(keys) else keys}."
    )


def _rename_condition_key(key: str, label_map: Mapping[str, str]) -> tuple[str, bool]:
    """Rename a full condition name or any slash-separated factor level inside it."""
    if key in label_map:
        return label_map[key], True
    alt = key.replace("-", "−")
    if alt in label_map:
        return label_map[alt], True
    parts = _levels(key)
    if len(parts) >= 2:
        new_parts = [label_map.get(p, label_map.get(p.replace("-", "−"), p)) for p in parts]
        if tuple(new_parts) != parts:
            return "/".join(new_parts), True
    return key, False


def _translate_mapping_keys(mapping: Mapping[Any, Any], label_map: Mapping[str, str]) -> dict[Any, Any]:
    """Translate condition or level keys in ``colors=``, ``linestyles=``, or ``mask=`` after renaming."""
    out: dict[Any, Any] = {}
    for k, v in mapping.items():
        new_k, _ = _rename_condition_key(str(k), label_map)
        out[new_k] = v
    return out


def _renamed(data: Any, kwargs: dict[str, Any], caller: str) -> Any:
    """``data``, ``colors=``, ``linestyles=`` and ``mask=`` with the names that ``labels={old: new}`` gives."""
    if not isinstance(kwargs.get("labels"), Mapping):
        return data
    labels_map = kwargs.pop("labels")
    clean_map = {str(k): str(v) for k, v in labels_map.items()}
    if not clean_map:
        return data
    if not isinstance(data, Mapping):
        raise ValueError(
            f"{caller}(): labels= as a dict renames named conditions or groups, "
            "but this input has no named conditions to rename."
        )
    renamed: dict[str, Any] = {}
    any_hit = False
    for k, v in data.items():
        new_k, hit = _rename_condition_key(str(k), clean_map)
        any_hit = any_hit or hit
        if new_k in renamed:
            raise ValueError(f"{caller}(): labels= mapped two conditions to the same name {new_k!r}.")
        renamed[new_k] = v
    if not any_hit:
        raise ValueError(f"{caller}(): labels= names {list(clean_map)!r}, which matches none of {list(data)}.")
    for opt in ("colors", "linestyles", "mask"):
        if isinstance(kwargs.get(opt), Mapping):
            kwargs[opt] = _translate_mapping_keys(kwargs[opt], clean_map)
    return renamed


def _electrodes(data: Any, kwargs: dict[str, Any], places: Sequence[int]) -> tuple[Any, tuple[int, ...]]:
    """The conditions once for each electrode, which becomes the first factor and a panel."""
    picks, kwargs["picks"] = kwargs["picks"], None
    kwargs.setdefault("roi_label", False)  # the title says it

    def only(value: Any, ch: str) -> Any:
        return [only(v, ch) for v in value] if isinstance(value, (list, tuple)) else value.copy().pick(ch)

    if not isinstance(data, Mapping):
        return {ch: only(data, ch) for ch in picks}, (0,)
    return {f"{ch}/{name}": only(v, ch) for ch in picks for name, v in data.items()}, (0, *(p + 1 for p in places))


def _values(data, figure, kwargs, split, places, chosen) -> tuple[Any, tuple[Any, ...], list[Any]]:
    """The table with the rows that the figure counts, its panels, and the columns it averages over."""
    from ._people import one_name_each

    unseen: list[Any] = []
    if figure == "sweep":
        from ._render.predictions import prediction_roles

        return prediction_roles(data, kwargs, split, places, chosen)
    if figure in _MEANS:
        data = one_name_each(data, kwargs, joined=figure == "paired")
    if figure in OF_VALUES:
        data, places, unseen = _fill_columns(data, figure, kwargs, split, places, chosen)
    if figure in _MEANS:
        data = _subject_means(data, kwargs, places)
    elif figure in ("raincloud", "box", "violin"):
        data = _warn_repeated_rows(data, kwargs, places)
    return data, places, unseen


def _fill_columns(
    data: Any, figure: str, kwargs: dict[str, Any], split: Any, places: tuple[Any, ...], chosen: dict[str, Any]
) -> tuple[Any, tuple[Any, ...], list[Any]]:
    """Columns of a table of values for ``x``, ``y``, ``hue`` and ``split``; ``hue=False`` leaves one out."""
    from ._auto import table_roles
    from ._render.modalities import refuse_distribution_y, subject_column

    if "y" not in AUTO[figure]:
        refuse_distribution_y(figure, kwargs)
    who = kwargs.get("subject") if kwargs.get("subject") is not None else subject_column(data)
    roles, unseen = table_roles(data, {**kwargs, "split": split}, who, figure)
    chosen.update(roles)
    if "hue" in kwargs and is_off(kwargs["hue"]):
        kwargs["hue"] = None
    if "split" in roles:
        places = roles["split"] if isinstance(roles["split"], tuple) else (roles["split"],)
    kwargs.update({k: v for k, v in roles.items() if k != "split"})
    if (
        kwargs.get("x") is None and who is not None and "y" in AUTO[figure]
    ):  # nothing to compare: everybody in one column
        data, kwargs["x"] = data.assign(**{" ": "All"}), " "
    return data, places, unseen


def _check_data(data: Any, figure: str) -> None:
    """Refuse what cannot be drawn, by name: a function, nothing, a single number or word, only NaN."""
    for name, value in data.items() if isinstance(data, Mapping) else [(None, data)]:
        where = figure if name is None else f"{figure}, {name!r}"
        if callable(value):
            called = getattr(value, "__name__", type(value).__name__)
            raise TypeError(f"{where}: got the function {called!r} instead of data; pass what it returns.")
        if value is None or (name is None and np.isscalar(value) and not isinstance(value, str)):
            raise TypeError(f"{where}: needs data; got {value!r}.")
        if isinstance(value, np.ndarray) and value.dtype.kind in "fc" and not np.isfinite(value).any():
            raise ValueError(f"{where}: the data hold no finite number.")


def _window_maps(draw: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """Mean maps of time windows: a ``bp.compose`` figure with a block of maps for each group of people."""
    from dataclasses import replace

    from ._assemble import compose
    from ._auto import eeg_defaults, say
    from ._panels import map_blocks, panel_maker
    from ._people import for_figure, holds_evokeds
    from ._pipeline import apply_post_plot_options, collect_post_plot_options

    if kwargs.get("ax") is not None or kwargs.get("subfig") is not None:
        raise ValueError("windows= draws a whole figure; with ax= give a single times= and average= for one map.")
    style, title = kwargs.pop("style", None), kwargs.pop("title", None)
    kwargs = {k: v for k, v in kwargs.items() if (v is not None or k in ("split", "hue")) and k != "kind"}
    if one := [k for k in ("error", "method", "uncertainty") if k in kwargs]:
        raise ValueError(
            f"{one[0]}= draws one map with its uncertainty, not a table of windows=. Give one time, "
            "times=0.13, or one window, times=(0.11, 0.15)."
        )
    if "picks" in kwargs:
        raise ValueError("The maps of windows= show every EEG channel; leave picks= out.")
    options, size = collect_post_plot_options(kwargs), kwargs.pop("size_mm", None)
    data, about = args[0], ""
    if holds_evokeds(data):
        data, kwargs, about = for_figure(data, "topomap", kwargs)
    else:
        eeg_defaults("topomap", data, kwargs)
    kwargs["_checked"] = check_averages(data, kwargs)  # the panels have only the means
    data = _renamed(_in_order(data, kwargs, "bp.topo.topomap"), kwargs, "bp.topo.topomap")
    say(kwargs.pop("_chosen", {}), kwargs.pop("_unseen", ()))
    parts = factors_of(data) if isinstance(data, Mapping) else None
    groups = {title: data}
    if parts and len(parts[0]) > 2 and title is None and not kwargs.get("difference"):
        groups = {g: {rest: data[n] for rest, n in names.items()} for (g,), names in _by_level(data, (0,)).items()}
    panel = panel_maker("topo.topomap", draw)
    maps = [replace(panel(d, *args[1:], title=name, **kwargs), about=about) for name, d in groups.items()]
    return apply_post_plot_options(compose(*map_blocks(maps), style=style, size_mm=size), options)


def _several(data: Any, kwargs: Mapping[str, Any]) -> bool:
    """Several datasets by name, not one dataset that is itself a mapping."""
    if not isinstance(data, Mapping) or len(data) < 2 or kwargs.get("components") is not None:
        return False
    if any(kwargs.get(k) is not None for k in ("ax", "subfig", "axes")):
        return False
    return not any(isinstance(v, Mapping) or np.isscalar(v) for v in data.values())


def _positions(data: Any, split: Any, factors: Any, table: bool) -> tuple[Any, ...]:
    """``split`` as columns of the table or places in the condition names."""
    if split is UNSET or is_off(split):
        return ()
    wanted = (split,) if isinstance(split, (str, int)) else tuple(split)
    if not 1 <= len(wanted) <= 2 or len(set(wanted)) < len(wanted):
        raise ValueError(f"split takes one factor or two different ones (rows, columns); got {split!r}.")
    if table:
        missing = [c for c in wanted if c not in data.columns]
        if missing:
            raise ValueError(f"split: no column {missing[0]!r}; available: {list(data.columns)}.")
        return wanted
    if not isinstance(data, Mapping):
        raise TypeError("split needs a DataFrame, or several datasets as {'Face/Intact': data, ...}.")
    n = _n_factors(data)
    return tuple(_place(w, n, factors, "split") for w in wanted)


def _same_bins(data: Any, kwargs: dict[str, Any], table: bool) -> None:
    """One set of bins for every panel, or the counts do not compare."""
    if table:
        values = data[kwargs.get("x", kwargs.get("value"))]
        if values.dtype.kind not in "iufb":  # words: the figure itself says what it takes
            return
    else:
        values = np.concatenate([np.ravel(v) for v in data.values()])
    kwargs["bins"] = np.histogram_bin_edges(np.asarray(values, dtype=float), bins="auto")


def _panel_factors(
    data: Any, figure: str, kwargs: Mapping[str, Any], split: Any, factors: Any, table: bool
) -> tuple[Any, tuple[Any, ...]]:
    """The factors with a panel per level; a figure of one condition gives every condition its own."""
    each = figure in _ONE and _several(data, kwargs)
    if each and factors is None and _all_apart(data, split):
        return _rows_and_columns(data), (0, 1)
    places = _positions(data, split, factors, table)
    return data, tuple(range(_n_factors(data))) if each and not places else places


def _all_apart(data: Mapping[str, Any], split: Any) -> bool:
    """Whether three factors or more get a panel for every condition, which rows and columns alone cannot name."""
    n = _n_factors(data)
    return n > 2 and (split is None or (not isinstance(split, str) and set(np.atleast_1d(split)) == set(range(n))))


def _rows_and_columns(data: Mapping[str, Any]) -> dict[str, Any]:
    """The conditions named ``"HC, Intact/Face"``: one factor of up to four levels across, the others down."""
    parts = [_levels(k) for k in data]
    sizes = [len(set(f)) for f in zip(*parts)]
    fits = [i for i, n in enumerate(sizes) if n <= 4]
    across = max(fits, key=lambda i: sizes[i]) if fits else len(sizes) - 1
    down = [", ".join(p for i, p in enumerate(ps) if i != across) for ps in parts]
    return {f"{row}/{ps[across]}": v for row, ps, v in zip(down, parts, data.values())}


def _n_factors(data: Mapping[str, Any]) -> int:
    n = {len(_levels(k)) for k in data}
    if len(n) != 1:
        raise ValueError(f"Every condition name must have the same number of levels, split by '/'; got {list(data)}.")
    return n.pop()


def _place(factor: Any, n: int, factors: Any, arg: str) -> int:
    if factors is not None and len(factors) != n:
        raise ValueError(f"factors names {len(factors)} factor(s), but the condition names have {n}.")
    if isinstance(factor, str):
        if factors is None or factor not in factors:
            known = "pass factors=" if factors is None else f"factors={tuple(factors)!r}"
            raise ValueError(f"{arg}={factor!r} is not a known factor ({known}); its place in the names works too.")
        return list(factors).index(factor)
    if not 0 <= int(factor) < n:
        raise ValueError(f"{arg}={factor!r}: the condition names have {n} factor(s), counted from 0.")
    return int(factor)


# ---------------------------------------------------------------- error bars


def without_subjects(values: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Take each subject's own level out of its values, so that their spread is the within-subject one.

    ``values`` holds one array per condition, subjects first. The result keeps every condition mean; its ordinary
    standard error is the one of Cousineau (2005) with the correction of Morey (2008).
    """
    x = np.stack([np.asarray(v, dtype=float) for v in values])
    mean = x.mean(axis=1, keepdims=True)
    own = x - mean
    own = own - own.mean(axis=0, keepdims=True)
    return list(mean + own * math.sqrt(len(x) / (len(x) - 1)))


def _within(data, within, factors, figure, kwargs, places, table):
    if table:
        if figure not in _MEANS:
            raise ValueError(f"within= changes error bars; {figure} has none.")
        if within is not True:
            raise ValueError("With a DataFrame use within=True: its subject column says who was in which condition.")
        return _table_within(data, kwargs, places)
    if figure not in _CURVES or not isinstance(data, Mapping):
        raise ValueError(f"within= needs several conditions of a figure with error bands; {figure} has none here.")
    from ._masks import ci_caption_text, parse_ci_spec

    ci = kwargs.setdefault("ci", 0.95)  # asking for within-subject error is asking for its band
    ci_kind, _ = parse_ci_spec(ci)
    if ci_kind not in ("ci", "se"):
        raise ValueError("within= changes the error band; ask for one with ci=0.95 or ci='se'.")
    n = _n_factors(data)
    if within is True:
        inside = set(range(n))
    else:
        wanted = (within,) if isinstance(within, (str, int)) else tuple(within)
        inside = {_place(w, n, factors, "within") for w in wanted}
    blocks: dict[tuple[str, ...], list[str]] = {}
    for name in data:
        blocks.setdefault(tuple(p for i, p in enumerate(_levels(name)) if i not in inside), []).append(name)
    out, adjusted, as_it_is = dict(data), {}, False
    for names in blocks.values():
        if len(names) < 2:
            raise ValueError(f"{names[0]!r} is the only condition of its subjects, so nothing varies within them.")
        rows = [len(data[k]) if isinstance(data[k], list) or np.ndim(data[k]) == 2 else 0 for k in names]
        if len(set(rows)) > 1 or min(rows) < 2:
            raise ValueError(
                f"within= needs the same subjects, row by row, in {names}; they have {rows} rows. "
                "If some factors are between subjects, name the within ones, such as within=0."
            )
        if not isinstance(data[names[0]], list):
            out.update(zip(names, without_subjects([data[k] for k in names])))
        elif figure == "gfp":  # a spread over channels: the curves are adjusted, not the voltages
            from .erp import _gfp_curves

            curves, _ = _gfp_curves({k: data[k] for k in names}, None)
            adjusted.update(zip(names, without_subjects(list(curves.values()))))
        elif figure == "waveform" or kwargs.get("_from_table"):
            new = without_subjects([np.stack([e.data for e in data[k]]) for k in names])
            for k, block in zip(names, new):
                out[k] = [e.copy() for e in data[k]]
                for e, d in zip(out[k], block):
                    e.data = d
            if kwargs.get("stat_test"):  # a paired test needs the spread without the factor of Morey
                kwargs["_morey"] = math.sqrt(len(names) / (len(names) - 1))
        else:  # the difference of two conditions is within subjects as it is
            as_it_is = True
    if as_it_is:
        return data
    if adjusted:
        kwargs["_within_curves"] = adjusted
    kwargs.setdefault("band_label", ci_caption_text(ci, within=True))
    return out


def _columns(data: Any, kwargs: Mapping[str, Any], places: Sequence[Any]) -> tuple[Any, Any, list[Any]]:
    """The subject column, the value column, and the columns that say which mean a row belongs to."""
    from ._render.modalities import subject_column

    x, y = (kwargs.get(new) or kwargs.get(old) for new, old in (("x", "group"), ("y", "value")))
    cells = [c for c in dict.fromkeys((x, kwargs.get("hue"), *places)) if c is not None]
    known = x is not None and y in data.columns and all(c in data.columns for c in cells)
    who = subject_column(data, kwargs.get("subject")) if known else None
    return None if who in cells else who, y, cells


def _warn_other_subject_column(data: Any, who: str, kwargs: Mapping[str, Any]) -> str | None:
    """Remind when ``paired(subject=...)`` uses a column with fewer values than another people column."""
    import warnings

    from ._namespace import caller_level
    from ._people import _SUBJECT

    if kwargs.get("subject") is None or not isinstance(who, str) or who not in data.columns:
        return None
    others = [c for c in data.columns if c != who and str(c).lower() in _SUBJECT]
    if not others or data[others[0]].nunique() <= data[who].nunique():
        return None
    msg = (
        f"Lines join the mean of all rows with one {who!r}; "
        f"column {others[0]!r} has more distinct values ({data[others[0]].nunique()})."
    )
    warnings.warn(msg, stacklevel=caller_level())
    return msg


def _subject_means(data: Any, kwargs: Mapping[str, Any], places: Sequence[Any]) -> Any:
    """One value per subject and mean. Trials, or levels of a factor the figure does not show, are averaged first:
    counted as they are, they would pass for more subjects and make the error bars too short."""
    who, y, cells = _columns(data, kwargs, places)
    if who is None or not data.dropna(subset=[y]).duplicated([who, *cells]).any():
        return data
    extra = _warn_other_subject_column(data, who, kwargs)
    out = data.dropna(subset=[y]).groupby([who, *cells], sort=False, observed=True, as_index=False)[y].mean()
    out.attrs[NOTE] = " ".join(
        filter(None, [data.attrs.get(NOTE), extra, "Each subject's values were averaged first."])
    )
    return out


def _warn_repeated_rows(data: Any, kwargs: Mapping[str, Any], places: Sequence[Any]) -> Any:
    """Warn and note when raincloud/box/violin receives multiple rows for the same person in one drawn cell."""
    import warnings

    from ._namespace import caller_level
    from ._people import PERSON, one_name_each
    from ._render.modalities import subject_column

    kw = dict(kwargs)
    checked = one_name_each(data, kw, joined=False)
    who, y, cells = _columns(checked, kw, places)
    if who is None or not checked.dropna(subset=[y]).duplicated([who, *cells]).any():
        return data
    raw_who = kwargs.get("subject")
    orig_who = list(raw_who) if isinstance(raw_who, (list, tuple)) else [subject_column(data, raw_who)]
    if who == PERSON and not isinstance(raw_who, (list, tuple)):
        extra = [c for c in data.columns if str(c).lower() == "group" and c not in orig_who and c not in cells]
        group_cols = [*extra, *orig_who, *cells]
    else:
        group_cols = [*dict.fromkeys([*orig_who, *cells])]
    who_label = ", ".join(str(c) for c in orig_who)
    by = ", ".join(repr(c) for c in group_cols)
    msg = f"Values are single rows of the table, several per {who_label}, not one mean each."
    advice = f"To plot one value per person, average first: df.groupby([{by}], as_index=False)[{y!r}].mean()."
    warnings.warn(f"{msg} {advice}", stacklevel=caller_level())
    out = data.copy()
    out.attrs[NOTE] = " ".join([*filter(None, [data.attrs.get(NOTE)]), msg])
    return out


def _table_within(data: Any, kwargs: Mapping[str, Any], places: Sequence[Any]) -> Any:
    who, y, cells = _columns(data, kwargs, places)
    if who is None:
        raise ValueError("within=True needs x=, y= and a column that names the subjects (subject=).")
    rows = data.dropna(subset=[y]).copy()
    per = rows.groupby(who, observed=True)[y].transform("size")
    if (per < 2).any():
        raise ValueError(
            f"within=True: {int((per < 2).sum())} subject(s) have one condition only; leave them out first."
        )
    mean = rows.groupby(cells, observed=True)[y].transform("mean")
    own = rows[y] - mean
    own = own - own.groupby(rows[who], observed=True).transform("mean")
    rows[ERRORS] = mean + own * np.sqrt(per / (per - 1))
    rows.attrs.update(data.attrs)
    return rows


# ---------------------------------------------------------------- one panel per level


def _by_level(names: Iterable[str], places: Sequence[int]) -> dict[tuple[str, ...], dict[str, str]]:
    """``{levels of the panel: {what is left of the name: name}}``."""
    out: dict[tuple[str, ...], dict[str, str]] = {}
    for name in names:
        parts = _levels(name)
        rest = "/".join(p for i, p in enumerate(parts) if i not in places)
        out.setdefault(tuple(parts[p] for p in places), {})[rest] = name
    return out


def _grouped(data: Mapping[str, Any], places: Sequence[int]) -> dict[str, dict[str, Any]]:
    """``{"Face/Older": x}`` split by 1 as ``{"Older": {"Face": x}}``, which the figure lays out itself."""
    split = _by_level(data, places)
    if any("" in names for names in split.values()):
        raise ValueError("split leaves no condition to compare inside the panels of waveform_topomap.")
    return {", ".join(c): {rest: data[n] for rest, n in names.items()} for c, names in split.items()}


def _panels(data: Any, places: Sequence[Any], table: bool, kwargs: dict[str, Any]):
    """``[levels of each factor], {levels: (data, arguments of that panel only)}``."""
    if table:
        keys = data[list(places)].astype(str)
        levels = []
        for p in places:
            order = getattr(data[p], "cat", None)
            there = list(dict.fromkeys(keys[p]))
            levels.append(there if order is None else [str(v) for v in order.categories if str(v) in there])
        cells = {}
        for cell in product(*levels):
            rows = data[np.logical_and.reduce([keys[p] == v for p, v in zip(places, cell)])]
            if len(rows):
                rows.attrs.update(data.attrs)
                cells[cell] = (rows, {})
        return levels, cells
    split = _by_level(data, places)
    kept = {cell: list(names) for cell, names in split.items()}
    order = next(iter(kept.values()))
    for cell, rest in kept.items():
        if set(rest) != set(order):
            raise ValueError(
                f"Every panel must show the same conditions: {', '.join(cell)!r} has {rest}, others have {order}."
            )

    def pick(full: Mapping[str, Any], names: Mapping[str, str]) -> Any:
        return full[names[""]] if order == [""] else {rest: full[names[rest]] for rest in order}

    own = [k for k, v in kwargs.items() if isinstance(v, Mapping) and set(v) == set(data)]  # one value per condition
    levels = [list(dict.fromkeys(f)) for f in zip(*split)]
    cells = {
        c: (pick(data, split[c]), {k: pick(kwargs[k], split[c]) for k in own}) for c in product(*levels) if c in split
    }
    return levels, cells


def _with_all_levels(data: Any, known: Mapping[str, Any], kwargs: dict[str, Any]) -> Any:
    """The levels of the whole table: one absent from a panel, or first in it, keeps its place and its colour."""
    for arg, col in (("order", kwargs.get("x")), ("hue_order", kwargs.get("hue"))):
        if col not in data.columns or kwargs.get(arg) is not None:
            continue
        levels = list(dict.fromkeys(data[col].astype(str)))
        if arg in known:
            kwargs[arg] = levels
        elif arg == "hue_order":
            data = data.copy(deep=False)
            data.attrs[LEVELS] = levels
    return data


def _columns_and_width(n: int, natural: float) -> tuple[int, float]:
    """Panels per row and their width in mm: as wide a row as the page takes, no empty cell, never taller than wide."""
    room = {c: _PAGE_MM / c - 5.0 for c in range(1, n + 1)}
    least = min(natural, 42.0)
    good = [c for c in range(n, 0, -1) if n % c == 0 and c * c >= n and room[c] >= least]
    cols = good[0] if good else next(c for c in range(n, 0, -1) if room[c] >= least)
    return cols, min(natural, room[cols])


def _one_time(kwargs: dict[str, Any]) -> None:
    """``times=[0.13]`` is one map for each condition, as ``times=0.13`` is."""
    times = kwargs.get("times")
    if times is not None and np.ndim(times) == 1 and len(times) == 1:
        kwargs["times"] = times[0]


def _multi_panel_error(kind: str, kwargs: Mapping[str, Any]) -> ValueError:
    if kind == "topomap" and {"error", "method", "uncertainty"} & set(kwargs):
        return ValueError(
            "bp.topo.topomap() draws error=, method= and uncertainty= for one condition at a time; "
            "choose it, such as condition='Face' for a table."
        )
    if kind == "topomap":
        return ValueError(
            "bp.topo.topomap() with multiple conditions and multiple times cannot be drawn in one call. "
            "Use windows=[(t0, t1), ...] for a condition-by-window table (e.g. "
            "bp.topo.topomap(data, windows=[(0.08, 0.12), (0.15, 0.19)])), "
            "pass a single scalar times=0.17, or plot one condition at a time with times=[...]."
        )
    return ValueError(f"split= is for figures that fit one panel; {kind} drew several with these options.")


def _attach_split_p_values(
    cells: Mapping[tuple[str, ...], tuple[Any, dict[str, Any]]],
    places: Sequence[Any],
    kwargs: dict[str, Any],
    caller: str,
) -> None:
    """Slice ``p_values`` into per-panel kwargs for ``split=`` figures."""
    p_values = kwargs.pop("p_values", None)
    if p_values is None:
        return
    from ._brackets import slice_p_values_for_panels

    per_cell = slice_p_values_for_panels(p_values, places, cells, caller=caller)
    for cell, cell_p in per_cell.items():
        cells[cell][1]["p_values"] = cell_p


def _whole_key(guides: Sequence[Any], every: Mapping[str, tuple], levels: Sequence[str]) -> list[Any]:
    """``guides`` of one panel, its key completed by the names that only other panels show."""
    out = []
    for g in guides:
        named = {e[0]: e for e in getattr(g, "entries", ())}
        if named and set(every) - set(named):
            named = {**every, **named}
            order = [n for n in levels if n in named] + [n for n in named if n not in levels]
            g = replace(g, entries=tuple(named[n] for n in order))
        out.append(g)
    return out


def _refuse_split(domain: str, kind: str, kwargs: dict[str, Any]) -> None:
    """Stop where ``split=`` cannot lay out the panels."""
    if not splits(kind) or kwargs.get("by") in ("electrode", "time", "band") or kwargs.get("components") is not None:
        raise ValueError(
            f"split= is for figures that fit one panel; {kind} lays out several, so draw it once per level."
        )
    if kwargs.pop("compose", None):
        raise ValueError(
            f"{kind}.panel does not take split=, which lays out several panels on its own; "
            f"draw bp.{domain}.{kind}(..., split=...) alone, or give bp.compose one {kind}.panel(...) per level."
        )
    for arg in ("ax", "subfig", "cax", "title"):
        if kwargs.pop(arg, None) not in (None, False):
            raise ValueError(f"{arg}= does not go with split=, which lays out and names its own panels.")


def _split(plot, domain, kind, data, rest, places, table, kwargs, *, fixed):
    """One panel per level, drawn by the figure itself, on one scale, with one key and equal colour bars."""
    from ._compose import panel_spec, topo_grid_panel_spec
    from ._guides import extract_legend_guide, mappable_guides, name_width_mm
    from ._page import compose_mosaic
    from ._parts import trial
    from ._pipeline import STYLE_OVERRIDE_KEYS, apply_post_plot_options, extract_style_overrides, scoped_style
    from ._signature import entry, takes
    from ._tokens import LAYOUT_TOKENS

    kwargs.pop("kind", None)
    _refuse_split(domain, kind, kwargs)
    _one_time(kwargs)
    after = {k: kwargs.pop(k) for k in ("caption", "save") if k in kwargs}
    figure = entry(domain, kind)
    known = takes(figure) if figure else {}
    if table:
        data = _with_all_levels(data, known, kwargs)
    levels, cells = _panels(data, places, table, kwargs)
    if len(cells) < 2:
        raise ValueError(f"split= needs two levels or more; found {levels}.")
    _attach_split_p_values(cells, places, kwargs, f"bp.{domain}.{kind}")
    own = STYLE_OVERRIDE_KEYS & set(known) - {"style"}
    look = extract_style_overrides(kwargs, keep=own, figure=figure) if figure else {}
    look.pop("figure", None)
    which = {} if fixed else {"kind": kind}

    def call(cell, **more):
        panel, only = cells[cell]
        d = plot(panel, *rest, **{**which, **kwargs, **only, **more})
        texts[cell] = d.caption()
        return d

    if kind == "histogram" and kwargs.get("bins") is None:
        _same_bins(data, kwargs, table)
    texts: dict[tuple[str, ...], str | None] = {}

    with scoped_style(look) as active:
        size, unit, clims, spans, key, scale, bar = [], "", [], [], {}, None, False
        with trial():
            for cell in cells:
                d = call(cell)
                ax = d.ax
                bars = [a for a in d.fig.axes if getattr(a, "_colorbar", None) is not None]
                if len(d.fig.axes) > 1 + len(bars):
                    raise _multi_panel_error(kind, kwargs)
                heat = bars[0]._colorbar.mappable if bars else _heat_map(ax)
                if heat is not None:
                    clims.append(heat.get_clim())
                    scale, bar = heat, bar or bool(bars)
                    names = (s for a in bars for s in (a.get_title(), a.get_ylabel(), a.get_xlabel()))
                    unit = unit or next((s for s in names if s), "")
                spans.append((sorted(ax.get_xlim()), sorted(ax.get_ylim())))
                ax.apply_aspect()
                fixed_shape = ax.get_aspect() != "auto"
                box = ax.get_window_extent()
                size.append((box.width / d.fig.dpi * 25.4, box.height / d.fig.dpi * 25.4))
                if ax.get_legend() is not None:
                    key |= {e[0]: e for e in getattr(extract_legend_guide(ax), "entries", ())}
        same: dict[str, Any] = {}
        if clims and "vlim" in known and kwargs.get("vlim") is None:
            same["vlim"] = (min(c[0] for c in clims), max(c[1] for c in clims))
        if not clims:
            (x0, x1), (y0, y1) = (zip(*(s[i] for s in spans)) for i in (0, 1))
            if kwargs.get("ylim") is None:
                same["ylim"] = (min(y0), max(y1))
            if kwargs.get("xlim") is None and "order" not in known:  # not the places of categories
                same["xlim"] = (min(x0), max(x1))

        order = list(cells)
        names = dict(zip(order, shown(map("/".join, order))))
        across = len(levels[1]) if len(levels) == 2 else None
        if kind == "topomap":
            head = float(LAYOUT_TOKENS.topo_row_mm)
            cols = across or max(c for c in range(1, len(order) + 1) if len(order) % c == 0 and c * (head + 4) <= 150)
            draws = [
                (lambda ax, c=c, **k: call(c, **{"label": names[c], "name_size": 5.5, **same}, ax=ax, **k))
                for c in order
            ]
            if len(draws) < cols * len(levels[0]) and across:
                raise ValueError("split=(rows, columns) of topomap needs a map in every cell; use one factor.")
            gap = max(4.0, name_width_mm(list(names.values())) + 1.0 - head)
            maps = topo_grid_panel_spec(
                draws, nrow=len(draws) // cols, ncol=cols, diameter_mm=head, col_gap_mm=gap, label_panel=False
            )
            disp = compose_mosaic([["maps", "cbar:0"]], {"maps": maps}, label_panels=False, kind="split")
            disp._caption = _caption(texts)
            return apply_post_plot_options(disp, after, active=active)

        def panel(cell):
            def draw(ax):
                d = call(cell, **same, ax=ax, compose=True)
                guides, heat = [g for g in d.guides or () if g is not None], _heat_map(ax) or scale
                if ax.get_legend() is not None:
                    guides = guides or [extract_legend_guide(ax)]
                    ax.get_legend().remove()
                if bar and heat is not None and not any(hasattr(g, "norm") for g in guides):
                    guides += mappable_guides([heat], unit)
                d.guides = _whole_key(guides, key, getattr(data, "attrs", {}).get(LEVELS) or ())
                return d

            return draw

        w, h = np.max(size, axis=0)
        cols, width = (across, min(w, _PAGE_MM / across - 5.0)) if across else _columns_and_width(len(order), w)
        if width < 24:
            raise ValueError(f"{kind}: {cols} panels in a row would be {width:.0f} mm wide each; split by one factor.")
        if fixed_shape:
            h *= width / w
        specs = {c: panel_spec(panel(c), (width, h), label_panel=False, title=names[c]) for c in order}
        if across:
            rows: list[list[Any]] = [[(r, c) if (r, c) in cells else "." for c in levels[1]] for r in levels[0]]
        else:
            rows = [order[i : i + cols] for i in range(0, len(order), cols)]
        hole = cols - len(rows[-1])
        rows[-1] = [*rows[-1], *["."] * hole]
        if bar:
            rows = [[*row, f"cbar:{i}"] for i, row in enumerate(rows)]
        elif key and hole:  # the key fills the end of a short last row
            rows[-1][-hole:] = ["legend"] * hole
        elif key:
            rows.append(["legend"] * cols)
        short = {f"cbar:{i}": 0.7 * h for i in range(len(rows))}
        disp = compose_mosaic(
            rows, specs, label_panels=False, outer_labels="xy", cbar_height_by_group=short, kind="split"
        )
        disp._caption = _caption(texts)
        return apply_post_plot_options(disp, after, active=active)


def _caption(texts: Mapping[tuple[str, ...], str | None]) -> str | None:
    """What is true of every panel once, then what differs by panel."""
    said = {c: re.findall(r".+?[.](?= |$)", t or "") for c, t in texts.items()}
    said = {c: [s.strip() for s in v] for c, v in said.items()}
    common = [s for s in next(iter(said.values())) if all(s in v for v in said.values())]
    own = {", ".join(c): " ".join(s for s in v if s not in common) for c, v in said.items()}
    return " ".join([*common, *(f"{c}: {s}" for c, s in own.items() if s)]) or None


def _heat_map(ax: Any) -> Any:
    """The heat map of a panel, if it shows one."""
    found = [*ax.images, *(c for c in ax.collections if type(c).__name__ in ("QuadMesh", "PolyQuadMesh"))]
    return next((m for m in found if m.get_array() is not None), None)
