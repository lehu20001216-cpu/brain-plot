"""The parts a figure is made of, what each one looks like, and who may change it.

``LOOKS`` holds the library's own look of every part. A drawing function asks for a part right before drawing it::

    look = part_looks("points", active)
    dots = look("point")            # merged values, or None when the part is switched off

and gets, weakest first: ``LOOKS`` < the paper's style (``bp.theme(parts=...)``) < style arguments of this call < flat
arguments (``point_alpha=0.3``, ``legend=False``) < ``parts=``.
A part that is styled but never drawn is an error, so nothing is accepted without an effect.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from difflib import get_close_matches
from numbers import Real
import re
from typing import Any

from ._design import DASHES, design_colors, design_dashes, factors_of, shown


PARTS: dict[str, str] = {
    "line": "main curve",
    "band": "shaded interval around a curve",
    "point": "one dot per observation",
    "estimate": "mean or effect size",
    "errorbar": "interval of an estimate",
    "bar": "bar of a bar chart, histogram or null distribution",
    "density": "outline of a violin or raincloud",
    "box": "middle half of the values",
    "median": "median line or dot",
    "whisker": "whiskers of a box plot",
    "link": "line joining the values of one person, fixations in order, or a map and its moment",
    "fit": "fitted line",
    "gfp": "global field power on a butterfly plot",
    "overlay": "curve over a single-trial image",
    "state": "block or area of a microstate",
    "area": "outline of a region of interest",
    "image": "surface that shows values as colour",
    "contour": "contour lines of a scalp map",
    "edge": "connection",
    "node": "end point of connections",
    "event_line": "vertical line at time zero",
    "zero_line": "line at value zero",
    "reference": "chance level, threshold or diagonal",
    "mark": "observed or chosen value",
    "window": "marked stretch of time or frequency",
    "significance": "mark of significant times, cells or electrodes",
    "divider": "line between cells, groups or states",
    "head": "head outline, nose and ears",
    "sensor": "electrode",
    "brain": "brain outline or anatomy",
    "crosshair": "position lines of a slice view",
    "name": "name of an electrode, condition, state or region",
    "value": "number in a cell or on a fixation",
    "window_name": "name of a window, or of the moment a map shows",
    "stat_text": "p value, correlation or similar",
    "legend": "key",
    "colorbar": "colour bar",
}

MPL_LINE = {"color": "color", "width": "lw", "style": "ls", "alpha": "alpha"}

# None: decided by the data or the layout. "@name": the field of the active Style, "@name*2" twice it. Numbers are points
# unless they are fractions (alpha, y, length). "show": False marks parts that wait until they are asked for.
_KEY = {"loc": None, "ncol": None, "size": "@legend_size", "color": "@ink"}
_CURVE = {"color": None, "width": "@linewidth", "style": None, "alpha": None}
_NAME = {"color": "@ink", "size": "@tick_size", "weight": None, "loc": None}
LOOKS: dict[str, dict[str, dict[str, Any]]] = {
    "waveform": {
        "line": _CURVE,
        "band": {"color": None, "alpha": "@sem_alpha", "edge_width": 0},
        "event_line": {"color": "@zero_v_color", "width": "@zero_v_lw", "style": "--", "alpha": None},
        "zero_line": {"color": "@zero_h_color", "width": "@zero_h_lw", "style": "-", "alpha": None},
        "window": {"color": "@window_color", "alpha": "@window_alpha"},
        "window_name": {"color": "@ink", "size": "@title_size", "weight": "bold"},
        "significance": {"color": "@ink", "width": 2.4, "y": 0.04, "alpha": None},
        "name": {**_NAME, "weight": "normal"},
        "legend": _KEY,
    },
    "topomap": {
        "image": {"cmap": "@cmap", "alpha": None, "steps": "@topo_steps"},
        "contour": {"color": None, "width": None, "style": None, "alpha": None},
        "head": {"color": "#2B3038", "width": 0.65},
        "sensor": {"show": False, "color": "#1A1D22", "size": 0.9**0.5, "alpha": None},
        "significance": {"color": "#1A1D22", "edge_color": "white", "edge_width": 0.25, "size": 1.6, "marker": "o"},
        "name": _NAME,
        "colorbar": {"size": 6.0, "length": None, "label": None},
    },
    "points": {
        "point": {"color": None, "alpha": 0.38, "size": 8**0.5},
        "estimate": {"color": None, "edge_color": "@ink", "edge_width": 0.6, "size": 4.8, "marker": "o"},
        "errorbar": {"color": "@ink", "width": 1.4, "cap_size": 2.2, "cap_width": 0.6},
    },
    "points by hue": {
        "point": {"color": None, "alpha": 0.28, "size": 6**0.5},
        "estimate": {"color": None, "edge_color": "white", "edge_width": 0.5, "size": 4.5, "marker": "o"},
        "errorbar": {"color": None, "width": 1.1, "cap_size": 2.0, "cap_width": 0.5},
        "legend": _KEY,
    },
}
LOOKS["interaction"] = {"line": {**_CURVE, "width": "@linewidth*1.125"}, **LOOKS["points by hue"]}
# Figures drawn with their own defaults; ``_restyle`` sets what was asked for on the finished parts
_FILL = dict.fromkeys(("color", "alpha", "edge_color", "edge_width"))
_STROKE = dict.fromkeys(("color", "width", "style", "alpha"))
_DOT = dict.fromkeys(("color", "alpha", "size", "marker", "edge_color", "edge_width"))
_BARS = dict.fromkeys(("color", "width", "cap_size", "cap_width"))
_TEXT_LOOK = dict.fromkeys(("color", "size", "weight"))
_AREA = dict.fromkeys(("color", "alpha"))
_RULE = dict.fromkeys(("color", "width", "alpha"))
_IMAGE = dict.fromkeys(("cmap", "alpha"))
_SCALE = dict.fromkeys(("size", "length", "label"))
_LEGEND = dict.fromkeys(("loc", "ncol", "size", "color"))
_CURVES = {"line": _STROKE, "band": _AREA, "event_line": _STROKE, "zero_line": _STROKE}
_CURVES |= {"significance": _RULE, "legend": _LEGEND}
AS_DRAWN: dict[str, dict[str, dict[str, Any]]] = {
    "difference": {**_CURVES, "window": _AREA, "window_name": _TEXT_LOOK},
    "gfp": _CURVES,
    "timecourse": _CURVES,
    "tanova": _CURVES,
    "quantiles": {k: v for k, v in _CURVES.items() if k != "event_line"},
    "butterfly": {"line": _STROKE, "gfp": _STROKE, "name": _TEXT_LOOK, "event_line": _STROKE},
    "microstate.gfp": {
        **{"line": _STROKE, "state": _AREA, "divider": _STROKE, "event_line": _STROKE, "legend": _LEGEND},
        "stat_text": _TEXT_LOOK,
    },
    "erpimage": {"image": _IMAGE, "overlay": _STROKE, "event_line": _STROKE, "colorbar": _SCALE},
    "tfr": {"image": _IMAGE, "significance": _RULE, "event_line": _STROKE, "colorbar": _SCALE},
    "psd": {
        "line": _STROKE,
        "band": _AREA,
        "fit": _STROKE,
        "window": _RULE,
        "window_name": _TEXT_LOOK,
        "legend": _LEGEND,
    },
    "raincloud": {"density": _FILL, "point": _DOT, "box": _RULE, "median": _DOT},
    "box": {"box": _FILL, "whisker": _STROKE, "median": _STROKE, "point": _DOT, "legend": _LEGEND},
    "violin": {"density": _FILL, "box": _RULE, "median": _DOT},
    "bar": {"bar": _FILL, "point": _DOT, "errorbar": _BARS, "legend": _LEGEND},
    "paired": {"link": _STROKE, "point": _DOT, "estimate": _DOT, "errorbar": _BARS, "stat_text": _TEXT_LOOK},
    "histogram": {"bar": _FILL, "legend": _LEGEND},
    "ecdf": {"line": _STROKE, "legend": _LEGEND},
    "qq": {"point": _DOT, "fit": _STROKE, "legend": _LEGEND},
    "scatter": {"point": _DOT, "band": _AREA, "fit": _STROKE, "stat_text": _TEXT_LOOK, "legend": _LEGEND},
    "forest": {"estimate": _DOT, "errorbar": _BARS, "zero_line": _STROKE},
    "heatmap": {
        "image": _IMAGE,
        "value": _TEXT_LOOK,
        "divider": _RULE,
        "significance": _RULE,
        "colorbar": _SCALE,
    },
    "sweep": {"line": _STROKE, "band": _AREA, "mark": _DOT, "reference": _STROKE, "legend": _LEGEND},
    "null": {"bar": _FILL, "reference": _STROKE, "mark": _STROKE, "stat_text": _TEXT_LOOK},
    "raster": {"image": _IMAGE, "significance": _RULE, "event_line": _STROKE, "colorbar": _SCALE},
    "connectivity": {"image": _IMAGE, "colorbar": _SCALE},
    "connectogram": {"edge": _RULE, "node": _DOT, "name": _TEXT_LOOK, "colorbar": _SCALE},
    "network": {"edge": _RULE, "node": _DOT, "sensor": _DOT, "head": _RULE, "colorbar": _SCALE},
    "decoding": {**{k: v for k, v in _CURVES.items() if k != "zero_line"}, "reference": _STROKE},
    "generalization": {"image": _IMAGE, "reference": _STROKE, "event_line": _STROKE, "colorbar": _SCALE},
    "confusion": {"image": _IMAGE, "value": _TEXT_LOOK, "colorbar": _SCALE},
    "ribbon": {"state": _AREA, "name": _TEXT_LOOK, "divider": _RULE, "legend": _LEGEND},
    "share": {"state": _AREA, "legend": _LEGEND},
    "coverage": {"bar": _FILL},
    "transitions": {"image": _IMAGE, "value": _TEXT_LOOK, "divider": _RULE, "colorbar": _SCALE},
    "envelope": {k: _CURVES[k] for k in ("line", "band", "event_line", "legend")},
    "traces": {k: _CURVES[k] for k in ("line", "event_line", "legend")},
    "scanpath": {
        "point": _DOT,
        "link": _STROKE,
        "value": _TEXT_LOOK,
        "area": _RULE,
        "name": _TEXT_LOOK,
        "legend": _LEGEND,
    },
    "fixations": {"image": _IMAGE, "area": _RULE, "name": _TEXT_LOOK, "colorbar": _SCALE},
    "position": {"line": _STROKE, "window": _AREA, "event_line": _STROKE, "legend": _LEGEND},
    "saccades": {"point": _DOT, "fit": _STROKE, "legend": _LEGEND},
    "pupil": _CURVES,
    "looks": {**_CURVES, "reference": _STROKE},
    "slice": {"image": _IMAGE, "colorbar": _SCALE},
    "templates": {"image": _IMAGE, "contour": _RULE, "head": _RULE, "name": _TEXT_LOOK},
}
# Combined figures drawn in one go; the others are put together from single figures, which bring their own parts
_MAP = {"image": _IMAGE, "contour": _RULE, "head": _RULE, "window_name": _TEXT_LOOK, "link": _STROKE}
AS_DRAWN |= {
    "butterfly_topomap": {
        **{k: _STROKE for k in ("line", "gfp", "event_line", "zero_line", "mark")},
        "name": _TEXT_LOOK,
        **_MAP,
        "colorbar": _SCALE,
    },
    "tfr_topomap": {
        "event_line": _STROKE,
        "mark": dict.fromkeys(("edge_color", "edge_width")),
        **_MAP,
        "colorbar": _SCALE,
    },
    "erpimage_waveform": {
        **{k: AS_DRAWN["erpimage"][k] for k in ("image", "overlay", "event_line")},
        **{k: _CURVES[k] for k in ("line", "band", "zero_line", "legend")},
        "colorbar": _SCALE,
    },
}
LOOKS.update(AS_DRAWN)
# Combined figures whose words are not the keys of this table
_PANELS = {
    "templates_gfp": ("templates", "microstate.gfp"),
    "templates_butterfly_ribbon": ("templates", "microstate.gfp", "ribbon"),
    "tanova_gfp_topomap": ("tanova", "gfp", "topomap"),
}
# Parts drawn once per condition, window or state
LISTED = {"line", "band", "window", "point", "estimate", "errorbar", "bar", "box", "median", "whisker", "density"}
LISTED |= {"state", "fit", "mark"}
_TEXT_PARTS = {"name", "window_name", "legend", "colorbar", "value", "stat_text"}  # their size is a font size

# What each setting is, for signatures and help()
PROPS: dict[str, tuple[str, str]] = {
    "color": ("Any", "colour"),
    "alpha": ("float", "opacity, 0 to 1"),
    "width": ("float", "line width in points"),
    "style": ("str", "line style, such as '--'"),
    "size": ("float", "diameter of a dot or size of the text, in points"),
    "weight": ("str", "'normal' or 'bold'"),
    "loc": ("str", "place, such as 'upper right' or 'above'"),
    "marker": ("str", "marker shape, such as 'o'"),
    "edge_color": ("Any", "colour of the outline"),
    "edge_width": ("float", "width of the outline in points"),
    "cap_size": ("float", "half length of the caps in points"),
    "cap_width": ("float", "line width of the caps in points"),
    "ncol": ("int", "number of columns"),
    "y": ("float", "height in the panel, 0 bottom to 1 top"),
    "length": ("float", "length as a share of the panel height"),
    "label": ("str", "text"),
    "cmap": ("Any", "colour map"),
    "steps": ("int", "number of flat colours, such as 10; 256 is smooth"),
}

# Arguments of earlier versions and what they are called now
OLD_ARGS = {
    "significance_lw": "significance_width",
    "roi_loc": "name_loc",
    "label_loc": "name_loc",
    "label_size": "name_size",
    "label_weight": "name_weight",
    "marker_size": "point_size",
}

# Style arguments that cannot show in a figure; giving one to that figure's own call is an error
_NEVER = {"panel_label_case", "topomap_sensors"}
_PLAIN = _NEVER | {"invert_y", "accessible"}
_CURVE = _PLAIN | {"cmap"}
_DOTS = _CURVE | {"linewidth"}
_CELLS = _PLAIN | {"palette", "axes_facecolor", "linewidth"}
_NO_EFFECT: dict[str, set[str]] = {
    "waveform": _NEVER | {"cmap"},
    "topomap": _CELLS - {"topomap_sensors"} | {"grid", "spines"},
    "interaction": _CURVE,
    "difference": _CURVE - {"invert_y"},
    "butterfly": _DOTS - {"invert_y"},
    "microstate.gfp": _DOTS - {"accessible"},
    **dict.fromkeys(("gfp", "timecourse", "tanova", "quantiles", "psd", "decoding", "pupil", "looks"), _CURVE),
    **dict.fromkeys(("points", "points by hue", "raincloud", "box", "violin", "bar", "paired"), _DOTS),
    **dict.fromkeys(("histogram", "ecdf", "qq", "scatter", "forest", "sweep", "envelope", "traces"), _DOTS),
    **dict.fromkeys(("null", "share"), _DOTS | {"palette"}),
    "scanpath": _DOTS | {"axes_facecolor", "grid", "spines"},
    "saccades": _DOTS,
    "position": _CURVE,
    "fixations": _CELLS | {"grid", "spines"},
    "coverage": _DOTS - {"accessible"} | {"palette"},
    **dict.fromkeys(("erpimage", "tfr", "generalization"), _CELLS | {"grid"}),
    **dict.fromkeys(("heatmap", "confusion"), _CELLS | {"spines"}),
    **dict.fromkeys(("raster", "connectivity"), _CELLS),
    "transitions": _CELLS | {"spines"},
    "ribbon": _CELLS - {"accessible"} | {"cmap", "grid"},
    "connectogram": _CELLS - {"palette"} | {"grid", "spines", "font_size"},
    **dict.fromkeys(("network", "slice"), _CELLS | {"grid", "spines", "font_size"}),
    "butterfly_topomap": {"palette", "panel_label_case", "accessible"},
    "topomap_waveform": {"panel_label_case", "topomap_sensors"},
    "tfr_topomap": _CELLS - {"topomap_sensors"} | {"grid"},
    "erpimage_waveform": {"panel_label_case", "accessible", "topomap_sensors"},
    "topomap_erpimage_psd_variance": {"panel_label_case", "invert_y", "accessible"},
    **dict.fromkeys(
        ("templates_butterfly_ribbon", "templates_gfp"), {"palette", "topomap_sensors", "linewidth", "invert_y"}
    ),
    "templates": _CELLS | {"tone", "visual_tone", "text_color", "grid", "spines"},
}

# Style arguments of a call and the Style fields they set: these beat the paper's parts, but not parts= of the call
_TEXT = ("font_size", "tick_size", "legend_size", "title_size")
_TONE = ("ink", "zero_v_color", "zero_v_lw", "zero_h_color", "zero_h_lw", "window_color", "window_alpha")
_FIELDS = {"text_color": ("ink",), "font_size": _TEXT, "tone": _TONE, "visual_tone": _TONE, "ppt_theme": _TONE}
_LEGEND_SPOTS = {"above", "top_strip", "best", "center", "right", "center left", "center right", "lower center"} | {
    f"{v} {h}" for v in ("upper", "lower") for h in ("left", "right", "center")
}


NAMED_WIDTHS_MM: dict[str, float] = {"single": 85.0, "double": 180.0}


def _parse_size_mm(size_mm: Any) -> tuple[float, float | None]:
    """Parse ``size_mm`` as ``'single'`` (85 mm), ``'double'`` (180 mm), or ``(width_mm, height_mm)``."""
    if isinstance(size_mm, str):
        key = size_mm.strip().lower()
        if key in NAMED_WIDTHS_MM:
            return NAMED_WIDTHS_MM[key], None
        raise ValueError(f"size_mm={size_mm!r}: use 'single' (85 mm), 'double' (180 mm), or (width_mm, height_mm).")
    try:
        w, h = size_mm
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"size_mm={size_mm!r}: use 'single' (85 mm), 'double' (180 mm), or (width_mm, height_mm)."
        ) from exc
    if h is None:
        _check_value("size_mm", "size", w)
        if float(w) < 15:
            raise ValueError(f"size_mm is width in millimetres; {size_mm!r} is too small to draw in.")
        return float(w), None
    _check_value("size_mm", "size", [w, h])
    if min(float(w), float(h)) < 15:
        raise ValueError(f"size_mm is width and height in millimetres; {size_mm!r} is too small to draw in.")
    return float(w), float(h)


@dataclass
class _Call:
    """What one public call asked for, and what became of it."""

    parts: Mapping[str, Any]
    style_args: frozenset[str]
    size_mm: tuple[float, float | None] | None = None
    parent: _Call | None = None
    figure: str | None = None
    asked: set[str] = field(default_factory=set)  # keys of ``parts`` that reached a part about to be drawn
    offered: dict[str, None] = field(default_factory=dict)  # names a caller may use here
    counts: dict[str, int] = field(default_factory=dict)
    drawn: list[tuple[str, int, Any]] = field(default_factory=list)  # part, which one of its kind, object
    notes: list[str] = field(default_factory=list)


_call: ContextVar[_Call | None] = ContextVar("brainplot_call", default=None)
_trial: ContextVar[bool] = ContextVar("brainplot_trial", default=False)


def _options(names: Iterable[str]) -> str:
    return ", ".join(names) or "none"


def _nearest(word: str, options: Iterable[str]) -> str:
    choices = [opt for opt in options if opt != word and not opt.startswith(f"{word}_")]  # not its text size
    close = get_close_matches(word, choices, 1, 0.6)
    return f" (did you mean {close[0]!r}?)" if close else ""


def panels(figure: str) -> list[str]:
    """The entries of ``LOOKS`` that ``figure`` shows: its own, or those of the single figures it is made of."""
    names = (figure,) if figure in LOOKS else _PANELS.get(figure, figure.split("_"))
    return [n for n in LOOKS if n.split(" by ")[0] in names]


def useless_style(figure: str) -> set[str]:
    """Style arguments that cannot show in ``figure``; a combined one shows whatever one of its panels shows."""
    if figure in _NO_EFFECT:
        return _NO_EFFECT[figure]
    out = set.intersection(*(_NO_EFFECT.get(n, set()) for n in panels(figure)))
    return out - {"panel_label_case"} if "_" in figure else out


def flat_names(figure: str) -> dict[str, tuple[str, str | None]]:
    """``{"line_width": ("line", "width"), "legend": ("legend", None), ...}`` for a single or a combined figure."""
    out: dict[str, tuple[str, str | None]] = {}
    for name in panels(figure):
        for part, props in LOOKS[name].items():
            out[part] = (part, None)
            out.update({f"{part}_{p}": (part, p) for p in props if p != "show"})
    return out


def _not_taken(who: str, key: str, value: Any, flat: Mapping[str, Any], takes: Iterable[str]) -> TypeError:
    """What to say about an argument that ``who`` does not take; ``flat`` and ``takes`` are those it does."""
    from ._aliases import mne_hint

    names = [*flat, *(n for n in takes if n not in flat and n not in ("accessible", "compose", "kwargs"))]
    short = who.split(".")[-1]
    said = f"{short} does not take {key!r}"
    if (hint := mne_hint(who, key, value, names)) is not None:
        return TypeError(f"{said}{hint}.")
    if key in flat:  # a part under its own name: only its switch
        return TypeError(f"{short}: {key}= is True or False, to show or hide the part ({PARTS[key]}).")
    if key.lower() in ("color", "colors", "colour", "colours") and "colors" not in names:
        own = [n for n, (_, prop) in flat.items() if prop == "color"] + ["cmap"] * ("cmap" in names)
        return TypeError(f"{said}{'; its colours are set by ' + ', '.join(f'{n}=' for n in own) if own else ''}.")
    # a list of states is not the switch that hides the part "state"
    return TypeError(f"{said}{_nearest(key, [n for n in names if f'{n}s' != key or n not in flat])}.")


def take_flat(kwargs: dict[str, Any], figure: str, takes: Iterable[str] = ()) -> dict[str, Any]:
    """Pop the flat arguments of ``figure`` from ``kwargs`` and return them as ``parts``; ``parts=`` itself wins.

    ``takes`` are the other arguments of the figure. Anything that is neither is refused with the nearest right name.
    """
    flat, parts = flat_names(figure), {}
    for key in list(kwargs):
        name = OLD_ARGS.get(key, key)
        if name not in flat:
            continue
        part, prop = flat[name]
        value = kwargs[key]
        if prop is None and part == "legend" and isinstance(value, str):
            prop = "loc"
        if prop is None and not isinstance(value, bool):
            continue  # data under the same name, such as band= or window=
        del kwargs[key]
        if value is None:
            continue
        if prop is None:
            parts[part] = value
        else:
            _check_value(key, prop, value)
            parts[part] = {**(parts[part] if isinstance(parts.get(part), dict) else {}), prop: value}
    for key in kwargs if takes else ():
        if key not in takes:
            from ._aliases import current_caller

            who = current_caller.get() or figure
            raise _not_taken(who if "." in who else figure, key, kwargs[key], flat, takes)
    given = kwargs.pop("parts", None) or {}
    if not isinstance(given, Mapping):
        return given  # call_scope explains
    for part, value in given.items():
        both = isinstance(value, Mapping) and isinstance(parts.get(part), dict)
        parts[part] = {**parts[part], **value} if both else value
    return parts


def _check_value(where: str, name: str, value: Any) -> None:
    from matplotlib.colors import is_color_like

    if value is None:
        raise ValueError(f"{where}: {name} needs a value; leave it out to keep the default.")
    if isinstance(value, list):
        if not value:
            raise ValueError(f"{where}: {name} is an empty list.")
        for v in value:
            _check_value(where, name, v)
        return
    if name in ("color", "edge_color") and not (is_color_like(value) or value == "none"):
        raise ValueError(f"{where}: {value!r} is not a colour.")
    if name in ("alpha", "y") and not (isinstance(value, Real) and 0 <= float(value) <= 1):
        raise ValueError(f"{where}: {name} must be between 0 and 1; got {value!r}.")
    if name == "steps" and not (isinstance(value, int) and 2 <= value <= 256):
        raise ValueError(f"{where}: steps must be a whole number from 2 to 256; got {value!r}.")
    if name in ("width", "size", "edge_width", "cap_size", "cap_width", "length", "ncol") and (
        isinstance(value, bool) or not isinstance(value, Real) or not 0 <= float(value) < float("inf")
    ):
        raise ValueError(f"{where}: {name} must be a number of at least 0; got {value!r}.")


def check_parts(parts: Any, *, figure: str | None = None, looks: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return ``parts`` as a dict after checking names and values, against one figure or the whole vocabulary."""
    if not isinstance(parts, Mapping):
        raise TypeError(f"parts must be a dict such as {{'line': {{'width': 2}}, 'legend': False}}; got {parts!r}.")
    table = LOOKS if looks is None else looks
    known: dict[str, set[str]] = {}
    for name, fig in table.items():
        if figure in (None, name):
            for part, props in fig.items():
                known.setdefault(part, set()).update(p for p in props if p != "show")
    where = f"{figure} has" if figure else "parts of the figures that can be styled so far are"
    for part, value in parts.items():
        if part not in known:
            raise ValueError(f"unknown part {part!r}{_nearest(part, known)}; {where}: {_options(known)}.")
        if isinstance(value, bool):
            continue
        if not isinstance(value, Mapping):
            raise ValueError(
                f"part {part!r} takes True, False or a dict of {_options(sorted(known[part]))}; got {value!r}."
            )
        for prop, v in value.items():
            if prop not in known[part]:
                hint = _nearest(prop, known[part])
                raise ValueError(f"part {part!r} has no {prop!r}{hint}; it has: {_options(sorted(known[part]))}.")
            if isinstance(v, list) and part not in LISTED:
                raise ValueError(f"part {part!r} is drawn once; {prop} takes one value, not a list.")
            _check_value(f"part {part!r}", prop, v)
    return dict(parts)


def _refuse_useless(figure: str, style_args: Iterable[str]) -> None:
    useless = sorted(set(style_args) & useless_style(figure))
    if useless:
        raise ValueError(f"{', '.join(useless)} cannot change a {figure} figure; leave it out.")


@contextmanager
def call_scope(parts=None, style_args: Iterable[str] = (), *, size_mm=None, figure=None):
    """One public plotting call: remembers its ``parts`` and refuses, at the end, whatever had no effect."""
    if parts is not None and not isinstance(parts, Mapping):
        raise TypeError(f"parts must be a dict such as {{'line': {{'width': 2}}, 'legend': False}}; got {parts!r}.")
    parsed_size = _parse_size_mm(size_mm) if size_mm is not None else None
    if figure is not None and figure not in LOOKS:  # put together from other figures, which cannot refuse for it
        _refuse_useless(figure, style_args)
    call = _Call(dict(parts or {}), frozenset(style_args), parsed_size, _call.get(), figure)
    token = _call.set(call)
    try:
        yield call
        check_call()
    except TypeError as exc:  # an unknown argument of the renderer: name the nearest right one
        from ._aliases import current_caller, current_user_kwargs, rewrite_type_error
        from ._signature import _FIGURES, takes

        who = current_caller.get() or figure
        if not who:
            raise
        short = who.split(".")[-1]
        base = figure.split(" by ")[0] if figure else short
        flat = flat_names(base) if base in LOOKS else {}
        wrong = re.search(r"unexpected keyword argument '(\w+)'", str(exc))
        if wrong:
            key = wrong[1]
            user_keys = current_user_kwargs.get()
            if user_keys is not None and key not in user_keys:
                raise
            raise _not_taken(who, key, None, flat, takes(base) if base in _FIGURES else ()) from exc
        rewritten = rewrite_type_error(exc, short, figure_key=who, allowed=flat)
        if rewritten is not None:
            raise rewritten from exc
        raise
    finally:
        _call.reset(token)


@contextmanager
def trial():
    """Drawings made only to measure them look like the real ones but do not count as panels of the figure."""
    calls, call = [], _call.get()
    while call is not None:
        calls.append((call, dict(call.counts), list(call.notes)))
        call = call.parent
    before = _trial.set(True)
    try:
        yield
    finally:
        _trial.reset(before)
        for call, counts, texts in calls:
            call.counts, call.notes = counts, texts


def check_call() -> None:
    """Raise if the running call was given something that did not reach the figure."""
    call = _call.get()
    if call is None:
        return
    lost = [k for k, v in call.parts.items() if k not in call.asked and not (v is False and k in call.offered)]
    if lost:
        if not call.offered:
            raise ValueError("parts= is not available for this figure yet.")
        raise ValueError(
            f"{', '.join(map(repr, lost))} had no effect: this figure did not draw it with these data and options, "
            f"or the name is wrong. Names that work here: {_options(call.offered)}."
        )
    if call.size_mm is not None and "size_mm" not in call.asked:
        raise ValueError("size_mm= has no effect here: the figure is drawn into axes or a canvas given to it.")


def size_in(default: tuple[float, float]) -> tuple[float, float]:
    """Canvas size in inches: ``size_mm=`` of the call, else ``default``."""
    asked = asked_size_mm()
    if asked is None:
        return default
    w_in = asked[0] / 25.4
    if asked[1] is None:
        h_in = default[1] * (w_in / default[0]) if default[0] > 0 else default[1]
        return w_in, h_in
    return w_in, asked[1] / 25.4


def asked_size_mm() -> tuple[float, float | None] | None:
    """``size_mm=`` of the running call, for a canvas that will have it."""
    call = _call.get()
    if call is None or call.size_mm is None:
        return None
    call.asked.add("size_mm")
    return float(call.size_mm[0]), None if call.size_mm[1] is None else float(call.size_mm[1])


def note(text: str) -> None:
    """Add a sentence to the automatic caption of the figure being drawn, and of the combined figure around it."""
    call = _call.get()
    while call is not None:
        if text not in call.notes:
            call.notes.append(text)
        call = call.parent


def note_lead(text: str) -> None:
    """Prepend the opening sentence of the automatic caption for the running call."""
    call = _call.get()
    if call is not None and text and text not in call.notes:
        call.notes.insert(0, text)


def remind(text: str) -> None:
    """Warn at the caller outside brainplot and write the same sentence into the figure caption."""
    import warnings

    from ._namespace import caller_level

    warnings.warn(text, stacklevel=caller_level())
    note(text)


def note_counts(counts: Mapping[str, int]) -> None:
    """Say how many observations stand behind each condition."""
    if len(set(counts.values())) == 1:
        n = next(iter(counts.values()))
        note(f"n = {n} per condition." if len(counts) > 1 else f"n = {n}.")
    elif counts:
        note("n = " + "; ".join(f"{v} ({k})" for k, v in zip(shown(counts), counts.values())) + ".")


def notes() -> list[str]:
    """Sentences collected for the running call."""
    call = _call.get()
    return [] if call is None else list(call.notes)


def tag(part: str, *artists: Any, item: int = 0) -> Any:
    """Remember which part these Matplotlib objects are; ``item``: of which condition or window. Returns the first."""
    call = _call.get()
    for a in artists:
        a._brainplot_part = part
        if call is not None:
            call.drawn.append((part, item, a))
    return artists[0] if artists else None


def composing(fig: Any) -> bool:
    """Whether ``fig`` is a combined figure, or a trial drawing for one: more panels may follow."""
    return _trial.get() or hasattr(fig, "_brainplot_compose_scale")


def call_figure() -> str | None:
    """The entry of the parts table the running call draws."""
    call = _call.get()
    return None if call is None else call.figure


def drawing() -> bool:
    """Whether a figure is being drawn."""
    return _call.get() is not None


def drawn_parts() -> dict[str, list[tuple[int, Any]]]:
    """What the running call has tagged: ``{part: [(item, object), ...]}``."""
    call, out = _call.get(), {}
    for part, item, artist in () if call is None else call.drawn:
        out.setdefault(part, []).append((item, artist))
    return out


class part_looks:  # noqa: N801  (used like a function)
    """The looks of one figure's parts for the running call; call it with a part name just before drawing that part."""

    def __init__(self, figure: str, active: Any) -> None:
        self.figure, self.active = figure, active
        table = active.looks if active.looks is not None else LOOKS
        self.table = table.get(figure) or LOOKS[figure]  # a style saved before this figure had parts
        self.call = _call.get()
        self.asks: list[tuple[_Call, str, Any]] = []  # (call, key in its parts, value for one part) weakest first
        self.by_part: dict[str, list[tuple[_Call, str, Any]]] = {}
        call = self.call
        if call is None:
            return
        _refuse_useless(figure, call.style_args)
        name = figure.split(" by ")[0].split(".")[-1]
        chain, outer = [], call.parent
        while outer is not None:
            chain.append(outer)
            outer = outer.parent
        for key in self.table:
            call.offered[key] = None
        self._collect(call, check_parts(call.parts, figure=figure, looks=table), None)
        for up in chain:
            up.counts[name] = n = up.counts.get(name, 0) + 1
            for key in (name, f"{name}.{n}", *self.table):
                up.offered[key] = None
            if name not in ("bar", "box"):  # both a figure and a part: there the figure is meant
                self._collect(up, self._shared(up.parts), None)
            else:
                self._collect(up, self._shared({k: v for k, v in up.parts.items() if k != name}), None)
            for key in (name, f"{name}.{n}"):
                if key in up.parts:
                    val = up.parts[key]
                    if (
                        key == name
                        and name in ("bar", "box")
                        and (not isinstance(val, Mapping) or (val and set(val) <= set(self.table[name])))
                    ):
                        self._collect(up, self._shared({name: val}), None)
                    else:
                        self._collect(up, check_parts(val, figure=figure, looks=table), key)

    def _shared(self, parts: Mapping[str, Any]) -> dict[str, Any]:
        """What a combined figure's bare part names mean for this panel; other panels may have more settings."""
        mine = check_parts({k: v for k, v in parts.items() if k in self.table})
        for part, value in mine.items():
            if isinstance(value, Mapping):
                mine[part] = {p: v for p, v in value.items() if p in self.table[part]}
        return {k: v for k, v in mine.items() if v != {}}

    def _collect(self, call: _Call, parts: Mapping[str, Any], key: str | None) -> None:
        check_parts(parts, figure=self.figure, looks={self.figure: self.table})
        for part, value in parts.items():
            self.by_part.setdefault(part, []).append((call, key or part, value))

    def __call__(self, part: str, *, base: Mapping[str, Any] | None = None, **given: Any) -> dict[str, Any] | None:
        """Values for ``part``; None when it is off. ``base``: defaults that depend on the data; ``given``: arguments."""
        active, out = self.active, dict(self.table[part])
        shown = out.pop("show", True)
        source = {p: v[1:].split("*") for p, v in out.items() if isinstance(v, str) and v.startswith("@")}
        for prop, value in out.items():
            if prop in source:
                name, *times = source[prop]
                out[prop] = getattr(active, name) * float(times[0]) if times else getattr(active, name)
            elif prop == "size" and part in _TEXT_PARTS and value is not None:
                out[prop] = value * active.font_scale
        out.update(base or {})
        settled = dict(out)

        paper = active.parts.get(part)
        if isinstance(paper, bool):
            shown = paper
        elif paper:
            out.update({k: v for k, v in paper.items() if k in out})

        call = self.call
        if call is not None:
            fresh = {f for a in call.style_args for f in _FIELDS.get(a, (a,))}
            out.update({p: settled[p] for p, (f, *_) in source.items() if f in fresh and p not in (base or {})})
        show = given.pop("show", None)
        shown = shown if show is None else show
        for prop, value in given.items():
            if value is not None:
                _check_value(prop, prop, value)
                out[prop] = value
        for owner, key, value in self.by_part.get(part, ()):
            owner.asked.add(key)
            if isinstance(value, bool):
                shown = value
            else:
                shown = True
                out.update(value)
        if part == "legend" and out["loc"] is not None and out["loc"] not in _LEGEND_SPOTS:
            raise ValueError(f"legend loc must be one of {sorted(_LEGEND_SPOTS)}; got {out['loc']!r}.")
        return out if shown else None


def shared_legend(active: Any) -> dict[str, Any] | None:
    """The look of the one key of a combined figure; None when it is off."""
    call = _call.get()
    given = [active.parts.get("legend")]
    if call is not None:
        call.offered["legend"] = None
        if "legend" in call.parts:
            call.asked.add("legend")
            given.append(check_parts({"legend": call.parts["legend"]})["legend"])
    out, shown = {"loc": None, "ncol": None, "size": active.legend_size, "color": None}, True
    for value in given:
        if isinstance(value, Mapping):
            shown = True
            out.update(value)
        elif value is not None:
            shown = value
    return out if shown else None


def shared_colorbar() -> dict[str, Any] | None:
    """What was asked for the colour bars of a combined figure; None when they are off."""
    call = _call.get()
    if call is None:
        return {}
    call.offered["colorbar"] = None
    value = call.parts.get("colorbar", {})
    if "colorbar" in call.parts:
        call.asked.add("colorbar")
        value = check_parts({"colorbar": value})["colorbar"]
    return None if value is False else {} if value is True else dict(value)


def colorbar_label_override() -> str | None:
    """Read and consume ``parts={'colorbar': {'label': ...}}`` when a panel emits a ColorGuide."""
    call = _call.get()
    if call is None or "colorbar" not in call.parts:
        return None
    value = call.parts["colorbar"]
    if isinstance(value, Mapping) and value.get("label") is not None:
        call.asked.add("colorbar")
        return str(value["label"])
    return None


def picked(look: Mapping[str, Any], i: int, n: int, part: str) -> dict[str, Any]:
    """The look of item ``i`` of ``n``; a list holds one value per item."""
    out = {}
    for prop, value in look.items():
        if isinstance(value, list):
            if len(value) != n:
                raise ValueError(f"part {part!r}: {prop} has {len(value)} values for {n} items.")
            value = value[i]
        out[prop] = value
    return out


def _condition_parts(name: str) -> tuple[str, ...]:
    return tuple(p.strip() for p in name.split("/"))


def _match_condition_keys(
    mapping: Mapping[Any, Any], names: Sequence[str], *, arg: str
) -> dict[str, tuple[str, Any, bool]]:
    """Match exact or partial factor-level keys in *mapping* to *names*; refuse unknown or overlapping keys."""
    names = [str(n) for n in names]
    name_parts = {n: _condition_parts(n) for n in names}
    hits: dict[str, list[tuple[str, Any, bool]]] = {n: [] for n in names}
    unknown: list[str] = []
    for raw_k, val in mapping.items():
        k = str(raw_k)
        alt = k.replace("-", "−")
        k_parts = _condition_parts(k)
        alt_parts = _condition_parts(alt)
        matched_any = False
        for n in names:
            parts = name_parts[n]
            if k == n or alt == n:
                hits[n].append((k, val, True))
                matched_any = True
            elif len(parts) >= 2 and (
                k in parts
                or alt in parts
                or (len(k_parts) >= 2 and (set(k_parts).issubset(parts) or set(alt_parts).issubset(parts)))
            ):
                hits[n].append((k, val, False))
                matched_any = True
        if not matched_any:
            unknown.append(k)
    if unknown:
        raise ValueError(f"{arg} names {unknown!r}, which this figure does not show; it shows: {_options(names)}.")
    out: dict[str, tuple[str, Any, bool]] = {}
    for n in names:
        if len(hits[n]) > 1:
            keys = [h[0] for h in hits[n]]
            raise ValueError(f"{arg} gives more than one entry for {n!r}: {keys!r}.")
        if hits[n]:
            out[n] = hits[n][0]
    return out


def resolve_linestyles(linestyles: Any, names: Sequence[Any] | None) -> list[Any]:
    """``linestyles=`` as one per curve: a list, one style for all, or ``{name_or_level: style}``."""
    if isinstance(linestyles, str):
        return [linestyles]
    if not isinstance(linestyles, Mapping):
        return list(linestyles)
    name_list = [str(n) for n in names or ()]
    matched = _match_condition_keys(linestyles, name_list, arg="linestyles")
    return [matched[n][1] if n in matched else "-" for n in name_list]


def with_colors(active: Any, colors: Any, names: Sequence[str]) -> Any:
    """``active`` with the colours of this figure's conditions, given in order or by condition/level name."""
    from matplotlib.colors import is_color_like

    from ._color import tint

    names = [str(n) for n in names]
    if colors is None and factors_of(names) is None:
        return active
    full = design_colors(names, active.colors)
    if isinstance(colors, Mapping):
        matched = _match_condition_keys(colors, names, arg="colors")
        # Group partial matches so the remaining factor keeps its tint distinction.
        partial_groups: dict[str, list[str]] = {}
        for n in names:
            if n in matched and not matched[n][2]:
                partial_groups.setdefault(matched[n][0], []).append(n)
        tinted: dict[str, Any] = {}
        for key, members in partial_groups.items():
            base_col = matched[members[0]][1]
            if not is_color_like(base_col):
                raise ValueError(f"colors: {base_col!r} is not a colour.")
            m = len(members) - 1
            if m <= 0:
                tinted[members[0]] = base_col
            else:
                lightest = 0.5 if m == 1 else 0.72
                for j, member in enumerate(members):
                    tinted[member] = base_col if j == 0 else tint(base_col, lightest * j / m)
        full = [tinted[n] if n in tinted else (matched[n][1] if n in matched else c) for n, c in zip(names, full)]
    elif colors is not None:
        full = [colors] if is_color_like(colors) and not isinstance(colors, list) else list(colors)
        if len(full) < len(names):
            raise ValueError(f"colors has {len(full)} values for {len(names)} conditions: {_options(names)}.")
    bad = [c for c in full if not is_color_like(c)]
    if bad:
        raise ValueError(f"colors: {bad[0]!r} is not a colour.")
    return replace(active, colors=tuple(full))


def with_colors_and_dashes(
    active: Any, colors: Any, names: Sequence[str], linestyles: Any = None
) -> tuple[Any, list[Any]]:
    """``with_colors``, and a line style per name that tells apart what the colours do not."""
    shown_style = with_colors(active, colors, names)
    if linestyles is not None:
        ls = resolve_linestyles(linestyles, names)
        return shown_style, [ls[i % len(ls)] for i in range(len(names))]
    if colors is None:
        return shown_style, design_dashes(names, active.colors)
    given = [str(c) for c in shown_style.colors[: len(names)]]
    if len(set(given)) == len(given):
        return shown_style, design_dashes(names, range(len(names)))
    return shown_style, [DASHES[given[:i].count(c) % len(DASHES)] for i, c in enumerate(given)]
