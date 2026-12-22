"""The parts a figure is made of, what each one looks like, and who may change it.

``LOOKS`` holds the library's own look of every part. A drawing function asks for a part right before drawing it::

    look = part_looks("points", active)
    dots = look("point")            # merged values, or None when the part is switched off

and gets, weakest first: ``LOOKS`` < the paper's style (``bp.theme(parts=...)``) < arguments of this call < ``parts=``.
A part that is styled but never drawn is an error, so nothing is accepted without an effect.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from numbers import Real
from typing import Any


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
    "link": "line joining the values of one person",
    "fit": "fitted line",
    "gfp": "global field power on a butterfly plot",
    "overlay": "curve over a single-trial image",
    "state": "block or area of a microstate",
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
    "label": "name of an electrode, condition, state or region",
    "value": "number in a cell",
    "window_label": "name of a window",
    "stat_text": "p value, correlation or similar",
    "legend": "key",
    "colorbar": "colour bar",
}

MPL_LINE = {"color": "color", "linewidth": "lw", "linestyle": "ls", "alpha": "alpha"}

# None: decided by the data or the layout. "@name": the field of the active Style, "@name*2" twice it. Numbers are points unless they are
# fractions (alpha, y, length). "show": False marks parts that wait until they are asked for.
_KEY = {"loc": None, "ncol": None, "font_size": "@legend_size", "color": "@ink"}
_CURVE = {"color": None, "linewidth": "@linewidth", "linestyle": None, "alpha": None}
LOOKS: dict[str, dict[str, dict[str, Any]]] = {
    "waveform": {
        "line": _CURVE,
        "band": {"color": None, "alpha": "@sem_alpha", "linewidth": 0},
        "event_line": {"color": "@zero_v_color", "linewidth": "@zero_v_lw", "linestyle": "--", "alpha": None},
        "zero_line": {"color": "@zero_h_color", "linewidth": "@zero_h_lw", "linestyle": "-", "alpha": None},
        "window": {"color": "@window_color", "alpha": "@window_alpha"},
        "window_label": {"color": "@ink", "font_size": "@title_size", "font_weight": "bold"},
        "significance": {"color": "@ink", "linewidth": 2.4, "y": 0.04, "alpha": None},
        "label": {"color": "@ink", "font_size": "@tick_size", "font_weight": "normal", "loc": None},
        "legend": _KEY,
    },
    "topomap": {
        "image": {"cmap": "@cmap", "alpha": None},
        "contour": {"color": None, "linewidth": None, "linestyle": None, "alpha": None},
        "head": {"color": "#2B3038", "linewidth": 0.65},
        "sensor": {"show": False, "color": "#1A1D22", "size": 0.9**0.5, "alpha": None},
        "significance": {"color": "#1A1D22", "edgecolor": "white", "linewidth": 0.25, "size": 1.6, "marker": "o"},
        "label": {"color": "@ink", "font_size": "@tick_size", "font_weight": None, "loc": None},
        "colorbar": {"font_size": 6.0, "length": None, "label": None},
    },
    "points": {
        "point": {"color": None, "alpha": 0.38, "size": 8**0.5},
        "estimate": {"color": None, "edgecolor": "@ink", "linewidth": 0.6, "size": 4.8, "marker": "o"},
        "errorbar": {"color": "@ink", "linewidth": 1.4, "capsize": 2.2, "capwidth": 0.6},
    },
    "points by hue": {
        "point": {"color": None, "alpha": 0.28, "size": 6**0.5},
        "estimate": {"color": None, "edgecolor": "white", "linewidth": 0.5, "size": 4.5, "marker": "o"},
        "errorbar": {"color": None, "linewidth": 1.1, "capsize": 2.0, "capwidth": 0.5},
        "legend": _KEY,
    },
}
LOOKS["interaction"] = {"line": {**_CURVE, "linewidth": "@linewidth*1.125"}, **LOOKS["points by hue"]}

# Style arguments that cannot show in a figure; giving one to that figure's own call is an error
_NO_EFFECT = {
    "waveform": {"cmap", "topomap_sensors"},
    "topomap": {
        "palette",
        "linewidth",
        "grid",
        "spines",
        "polarity",
        "accessible",
        "axes_facecolor",
        "panel_label_case",
    },
    "points": {"linewidth", "cmap", "polarity", "topomap_sensors", "accessible", "panel_label_case"},
}
_NO_EFFECT["waveform"].add("panel_label_case")
_NO_EFFECT["points by hue"] = _NO_EFFECT["points"]
_NO_EFFECT["interaction"] = _NO_EFFECT["points"] - {"linewidth"}

# Style arguments of a call and the Style fields they set: these beat the paper's parts, but not parts= of the call
_TEXT = ("font_size", "tick_size", "legend_size", "title_size")
_TONE = ("ink", "zero_v_color", "zero_v_lw", "zero_h_color", "zero_h_lw", "window_color", "window_alpha")
_FIELDS = {"text_color": ("ink",), "font_size": _TEXT, "tone": _TONE, "visual_tone": _TONE, "ppt_theme": _TONE}
_LEGEND_SPOTS = {"above", "top_strip", "best", "center", "right", "center left", "center right", "lower center"} | {
    f"{v} {h}" for v in ("upper", "lower") for h in ("left", "right", "center")
}


@dataclass
class _Call:
    """What one public call asked for, and what became of it."""

    parts: Mapping[str, Any]
    style_args: frozenset[str]
    marker_size: float | None = None
    size_mm: tuple[float, float] | None = None
    parent: _Call | None = None
    asked: set[str] = field(default_factory=set)  # keys of ``parts`` that reached a part about to be drawn
    offered: dict[str, None] = field(default_factory=dict)  # names a caller may use here
    counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


_call: ContextVar[_Call | None] = ContextVar("brainplot_call", default=None)


def _options(names: Iterable[str]) -> str:
    return ", ".join(names) or "none"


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
    if name in ("color", "edgecolor") and not (is_color_like(value) or value == "none"):
        raise ValueError(f"{where}: {value!r} is not a colour.")
    if name in ("alpha", "y") and not (isinstance(value, Real) and 0 <= float(value) <= 1):
        raise ValueError(f"{where}: {name} must be between 0 and 1; got {value!r}.")
    if name in ("linewidth", "size", "font_size", "capsize", "capwidth", "length", "ncol") and (
        isinstance(value, bool) or not isinstance(value, Real) or not 0 <= float(value) < float("inf")
    ):
        raise ValueError(f"{where}: {name} must be a number of at least 0; got {value!r}.")


def check_parts(parts: Any, *, figure: str | None = None, looks: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return ``parts`` as a dict after checking names and values, against one figure or the whole vocabulary."""
    if not isinstance(parts, Mapping):
        raise TypeError(f"parts must be a dict such as {{'line': {{'linewidth': 2}}, 'legend': False}}; got {parts!r}.")
    table = LOOKS if looks is None else looks
    known: dict[str, set[str]] = {}
    for name, fig in table.items():
        if figure in (None, name):
            for part, props in fig.items():
                known.setdefault(part, set()).update(p for p in props if p != "show")
    where = f"{figure} has" if figure else "parts of the figures that can be styled so far are"
    for part, value in parts.items():
        if part not in known:
            raise ValueError(f"unknown part {part!r}; {where}: {_options(known)}.")
        if isinstance(value, bool):
            continue
        if not isinstance(value, Mapping):
            raise ValueError(
                f"part {part!r} takes True, False or a dict of {_options(sorted(known[part]))}; got {value!r}."
            )
        for prop, v in value.items():
            if prop not in known[part]:
                raise ValueError(f"part {part!r} has no {prop!r}; it has: {_options(sorted(known[part]))}.")
            _check_value(f"part {part!r}", prop, v)
    return dict(parts)


@contextmanager
def call_scope(parts=None, style_args: Iterable[str] = (), *, marker_size=None, size_mm=None):
    """One public plotting call: remembers its ``parts`` and refuses, at the end, whatever had no effect."""
    if parts is not None and not isinstance(parts, Mapping):
        raise TypeError(f"parts must be a dict such as {{'line': {{'linewidth': 2}}, 'legend': False}}; got {parts!r}.")
    if size_mm is not None:
        w, h = size_mm
        _check_value("size_mm", "size", [w, h])
        if min(w, h) < 15:
            raise ValueError(f"size_mm is width and height in millimetres; {size_mm!r} is too small to draw in.")
    if marker_size is not None:
        _check_value("marker_size", "size", marker_size)
    call = _Call(dict(parts or {}), frozenset(style_args), marker_size, size_mm, _call.get())
    token = _call.set(call)
    try:
        yield call
        check_call()
    finally:
        _call.reset(token)


@contextmanager
def trial():
    """Drawings made only to measure them look like the real ones but do not count as panels of the figure."""
    calls, call = [], _call.get()
    while call is not None:
        calls.append((call, dict(call.counts)))
        call = call.parent
    try:
        yield
    finally:
        for call, counts in calls:
            call.counts = counts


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
            f"parts {', '.join(map(repr, lost))} had no effect: this figure did not draw it with these data and options, "
            f"or the name is wrong. Names that work here: {_options(call.offered)}."
        )
    for name, needs in (("marker_size", "dots"), ("size_mm", "a canvas of its own (no ax=, no combined figure)")):
        if getattr(call, name) is not None and name not in call.asked:
            raise ValueError(f"{name}= has no effect here: it needs a figure with {needs}.")


def size_in(default: tuple[float, float]) -> tuple[float, float]:
    """Canvas size in inches: ``size_mm=`` of the call, else ``default``."""
    call = _call.get()
    if call is None or call.size_mm is None:
        return default
    call.asked.add("size_mm")
    return call.size_mm[0] / 25.4, call.size_mm[1] / 25.4


def note(text: str) -> None:
    """Add a sentence to the automatic caption of the figure being drawn, and of the combined figure around it."""
    call = _call.get()
    while call is not None:
        if text not in call.notes:
            call.notes.append(text)
        call = call.parent


def note_counts(counts: Mapping[str, int]) -> None:
    """Say how many observations stand behind each condition."""
    if len(set(counts.values())) == 1:
        note(
            f"n = {next(iter(counts.values()))} per condition."
            if len(counts) > 1
            else f"n = {next(iter(counts.values()))}."
        )
    elif counts:
        note("n = " + "; ".join(f"{v} ({k})" for k, v in counts.items()) + ".")


def notes() -> list[str]:
    """Sentences collected for the running call."""
    call = _call.get()
    return [] if call is None else list(call.notes)


def tag(part: str, *artists: Any) -> None:
    """Remember which part these Matplotlib objects are, for ``Display.parts``."""
    for a in artists:
        a._brainplot_part = part


class part_looks:  # noqa: N801  (used like a function)
    """The looks of one figure's parts for the running call; call it with a part name just before drawing that part."""

    def __init__(self, figure: str, active: Any) -> None:
        self.figure, self.active = figure, active
        table = active.looks if active.looks is not None else LOOKS
        self.table = table[figure]
        self.call = _call.get()
        self.asks: list[tuple[_Call, str, Any]] = []  # (call, key in its parts, value for one part) weakest first
        self.by_part: dict[str, list[tuple[_Call, str, Any]]] = {}
        call = self.call
        if call is None:
            return
        useless = sorted(call.style_args & _NO_EFFECT.get(figure, set()))
        if useless:
            raise ValueError(f"{', '.join(useless)} cannot change a {figure} figure; leave it out.")
        name = figure.split(" by ")[0]
        chain, outer = [], call.parent
        while outer is not None:
            chain.append(outer)
            outer = outer.parent
        for up in reversed(chain):
            up.counts[name] = n = up.counts.get(name, 0) + 1
            for key in (name, f"{name}.{n}", *self.table):
                up.offered[key] = None
            if name not in ("bar", "box"):  # both a figure and a part: there the figure is meant
                self._collect(up, {k: v for k, v in up.parts.items() if k in self.table}, None)
            for key in (name, f"{name}.{n}"):
                if key in up.parts:
                    self._collect(up, check_parts(up.parts[key], figure=figure, looks=table), key)
        for key in self.table:
            call.offered[key] = None
        self._collect(call, check_parts(call.parts, figure=figure, looks=table), None)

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
            elif prop == "font_size":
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
            if part == "point" and call.marker_size is not None:
                out["size"] = call.marker_size
                call.asked.add("marker_size")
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


def with_colors(active: Any, colors: Any, names: Sequence[str]) -> Any:
    """``active`` with the colours of this figure's conditions, given in order or by name."""
    from matplotlib.colors import is_color_like

    if colors is None:
        return active
    names = [str(n) for n in names]
    full = [active.colors[i % len(active.colors)] for i in range(len(names))]
    if isinstance(colors, Mapping):
        unknown = [k for k in colors if k not in names]
        if unknown:
            raise ValueError(f"colors names {unknown!r}, which this figure does not show; it shows: {_options(names)}.")
        full = [colors.get(n, c) for n, c in zip(names, full)]
    else:
        full = [colors] if is_color_like(colors) and not isinstance(colors, list) else list(colors)
        if len(full) < len(names):
            raise ValueError(f"colors has {len(full)} values for {len(names)} conditions: {_options(names)}.")
    bad = [c for c in full if not is_color_like(c)]
    if bad:
        raise ValueError(f"colors: {bad[0]!r} is not a colour.")
    return replace(active, colors=tuple(full))
