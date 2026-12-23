"""``bp.compose``: a figure from single figures, written as they are written alone, laid out by the house rules."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import takewhile
from typing import Any

import numpy as np

from ._design import factors_of, shown
from ._inputs import check_channels
from ._tokens import LAYOUT_TOKENS

# mm; data boxes have one height, and "square" figures are as wide as high
_HEIGHT = 34.0
_SQUARE = {"generalization", "confusion", "transitions", "connectivity"}
_WIDTH = {"waveform": 62.0, "tfr": 46.0, "points": 40.0, **dict.fromkeys(_SQUARE, _HEIGHT)}
_HEAD, _SMALLEST_HEAD = 26.0, 14.0
TEMPLATE_BOX = 1.2  # side of the axes of a microstate template, in heads: the ears are inside
_ROW_GAP = 5.0
BLOCK_HEAD_MM = (_HEIGHT - _ROW_GAP) / 2  # two rows of maps are as high as the waveform beside them


@dataclass(frozen=True)
class Panel:
    """A figure not drawn yet: ``bp.erp.waveform.panel(data, picks="Pz")``."""

    figure: str
    draw: Any
    args: tuple[Any, ...]
    options: dict[str, Any]
    title: str | None = None
    size: tuple[float, float] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def panel_maker(figure: str, draw: Any):
    """What ``bp.<domain>.<figure>.panel`` is."""
    from ._compose import wrong_arguments

    if "_" in figure:

        def refuse(*args: Any, **options: Any) -> Panel:
            singles = ", ".join(f"{name}.panel(...)" for name in figure.split("_"))
            raise TypeError(f"{figure} is already a combined figure; give bp.compose its single figures: {singles}.")

        return refuse

    def panel(*args: Any, title: str | None = None, size: tuple[float, float] | None = None, **options: Any) -> Panel:
        if wrong := wrong_arguments(draw, args):
            raise TypeError(f"{figure}.panel{wrong}")
        extra = {k: options.pop(k) for k in ("window", "difference") if figure == "topomap" and k in options}
        return Panel(figure, draw, args, options, title, size, extra)

    panel.__doc__ = f"""The figure as a panel for ``bp.compose``; the arguments are those of ``{figure}``.

    ``title`` stands beside the panel letter, ``size=(width, height)`` in mm fixes the data box."""
    return panel


def _spans(p: Panel) -> list[tuple[Any, ...]]:
    """The time windows of a topomap panel; ``window=`` is one of them or a list."""
    window = p.extra.get("window")
    if window is None:
        return []
    return [tuple(window)] if np.isscalar(window[0]) else [tuple(w) for w in window]


def _maps(p: Panel) -> tuple[list[np.ndarray], Any, list[str]]:
    """The maps of a topomap panel, a row per condition with one map per window, and the names of these rows."""
    data = p.args[0]
    data = dict(data) if isinstance(data, Mapping) else {"": data}
    spans, info = _spans(p), p.options.get("info")
    if len(spans) > 1 and p.options.get("mask") is not None:
        raise ValueError("mask= marks electrodes of one window; give the panel one window=(start, end).")
    if all(hasattr(v, "times") for v in data.values()):
        if not spans:
            raise ValueError("a topomap panel of Evoked data needs window=(start, end) in seconds.")
        info = next(iter(data.values())).info
        for name, ev in data.items():
            inside = [(ev.times >= w[0] - 1e-9) & (ev.times <= w[1] + 1e-9) for w in spans]
            for w, samples in zip(spans, inside):
                if not samples.any():
                    raise ValueError(f"window={w} holds no sample.")
            data[name] = [ev.data[:, samples].mean(1) * 1e6 for samples in inside]
    elif info is None:
        raise ValueError("a topomap panel of arrays needs info=, the mne.Info of the channels.")
    elif len(spans) > 1:
        raise ValueError("arrays hold one map per condition; several windows need Evoked data.")
    else:
        data = {name: [np.asarray(v, dtype=float)] for name, v in data.items()}
    good = [i for i, ch in enumerate(info["ch_names"]) if ch not in info["bads"]]
    for name, row in data.items():
        check_channels(np.stack(row, axis=1)[good], [info["ch_names"][i] for i in good], f"Scalp map {name!r}")
    rows, names = list(data.values()), list(data)
    if p.extra.get("difference"):
        if len(rows) != 2:
            raise ValueError(f"difference=True needs two conditions; got {len(rows)}.")
        rows, names = [*rows, [a - b for a, b in zip(*rows)]], [*names, f"{names[0]} − {names[1]}"]
    return [m for row in rows for m in row], info, shown(names)


def _states(p: Panel) -> list[str]:
    """The names of the maps of a templates panel."""
    if p.title is not None:
        raise ValueError("title= has no effect on a templates panel; its maps carry their names, set with labels=.")
    centers = p.args[0] if p.args else p.options["centers"]
    if isinstance(centers, Mapping):
        raise TypeError("a templates panel takes one set of templates; bp.microstate.templates draws several as rows.")
    return list(p.options.get("labels") or (f"S{i + 1}" for i in range(len(np.atleast_2d(centers)))))


def full_rows(n: int) -> int:
    """Rows for ``n`` equal panels with no empty cell, never taller than wide: 4 is 2 by 2, 6 is 2 by 3, 5 one row."""
    return max(r for r in range(1, math.isqrt(n) + 1) if n % r == 0)


def map_rows(names: Sequence[str]) -> int:
    """Rows for one map per condition: with crossed factors one row per level of the first, if that is not too tall."""
    parts = factors_of(names)
    n_first = len({p[0] for p in parts}) if parts else 0
    crossed = n_first and len(parts) % n_first == 0 and n_first <= len(parts) // n_first
    return n_first if crossed else full_rows(len(names))


def _title(p: Panel) -> str | None:
    spans = _spans(p)
    return "  ".join(_span_name(spans[0])) if p.title is None and len(spans) == 1 else p.title


def _span_name(span: Sequence[Any]) -> list[str]:
    start, stop, *name = span
    return [*name, f"{1000 * start:g}–{1000 * stop:g} ms"]


def _without_name(draw: Any, axis: str):
    def f(ax):
        out = draw(ax)
        ax.set(**{f"{axis}label": ""})
        return out

    return f


def _level_names(fig: Any, axes: Sequence[Any], axis: str) -> None:
    """Put the names of the ``axis`` ("x" or "y") of ``axes`` on one line, that of the one farthest out."""
    names = [a for a in (getattr(ax, f"{axis}axis") for ax in axes) if a.label.get_text()]
    at = [getattr(a.label.get_window_extent(fig.canvas.get_renderer()), "x0" if axis == "y" else "y0") for a in names]
    for a, v in zip(names, at):
        a.labelpad += (v - min(at)) * 72 / fig.dpi


def compose(*rows: Sequence[Panel], style: Any = None, max_width_mm: float = 180.0):
    """Put single figures together, one list per row: ``bp.compose([bp.erp.waveform.panel(...), ...], [...])``.

    Every row reaches from the left edge to the right one, and letters follow reading order. What panels have in common
    is found and drawn once: scalp maps share one colour scale and one head size, and each row of them has one bar;
    waveforms of the same conditions share the voltage axis; conditions shown by several panels have one key below, those
    of one panel are named inside it. A waveform beside or above scalp maps shades their time windows.

    In a figure of one row, scalp maps stand in a block as high as the waveform beside them; in one of several rows, up to
    three stand side by side. ``topomap.panel(data, window=[...])`` with several windows is a table: a row per condition,
    a column per window.
    """
    from ._compose import (
        ColorGuide,
        _measure_color_guide_mm,
        _measure_spec,
        compose_mosaic,
        extract_legend_guide,
        name_width_mm,
        panel_spec,
        shared_rounded_vlim,
        templates_panel_spec,
        topo_maps_panel_spec,
    )
    from ._parts import trial
    from ._style import resolve_style

    given = [[row] if isinstance(row, Panel) else list(row) for row in rows]
    wrong = [p for row in given for p in row if not isinstance(p, Panel)]
    if wrong or not given or not all(given):
        raise TypeError(
            "bp.compose takes one list of panels per row, such as [bp.erp.waveform.panel(...)]"
            + (f"; got {type(wrong[0]).__name__}." if wrong else ".")
        )
    grid = [[f"{r}.{i}" for i in range(len(row))] for r, row in enumerate(given)]
    panels = {k: p for keys, row in zip(grid, given) for k, p in zip(keys, row)}
    maps = {k: _maps(p) for k, p in panels.items() if p.figure == "topomap"}
    states = {k: _states(p) for k, p in panels.items() if p.figure == "templates"}
    found: dict[str, dict[str, Any]] = {k: {} for k in panels}  # arguments that follow from the other panels
    if states:  # the named maps are the key of the states; without states in colour their names stay black
        found |= {k: {"legend": False} for k, p in panels.items() if p.figure == "share"}
        if not any(p.figure in ("share", "ribbon", "coverage") or "labels" in p.options for p in panels.values()):
            found |= {k: {"colors": [resolve_style(style).ink] * len(names)} for k, names in states.items()}

    units: dict[str, list[str]] = {}
    for k in maps:
        units.setdefault(panels[k].options.get("unit", "µV"), []).append(k)
    for same in units.values():
        vlim = shared_rounded_vlim([m for k in same for m in maps[k][0]], maps[same[0]][1])
        found |= {k: {"vlim": vlim} for k in same}
    for r, keys in enumerate(grid):
        rows_of_maps = takewhile(lambda row: all(k in maps for k in row), grid[r + 1 :])
        near = [*keys, *(k for row in rows_of_maps for k in row)]
        windows = list(dict.fromkeys(w for k in near for w in _spans(panels[k])))
        for k in keys:
            if panels[k].figure == "waveform":
                found[k] = {"windows": windows} if windows else {}

    flanked = {k for keys in grid if not set(keys) <= set(maps) for k in keys if k in maps}  # not in rows of maps alone

    def rows_of(k: str) -> int:
        """One row for a few maps, else as many full ones as the conditions call for."""
        names = maps[k][2]
        if len(_spans(panels[k])) > 1:
            return len(names)
        if "nrow" in panels[k].options:
            return panels[k].options["nrow"]
        if k in flanked and len(grid) == 1 and len(names) == 2:
            return 2
        return 1 if len(names) <= (3 if k in flanked else 5) else map_rows(names)

    def spec_of(k: str, head: float = _HEAD):
        p = panels[k]
        if k in maps:
            ms, info, names = maps[k]
            active = resolve_style(style)
            look: dict[str, Any] = {
                "nrow": rows_of(k),
                "row_gap_mm": _ROW_GAP,
                "flush": k not in flanked or rows_of(k) == 1,  # a block keeps clear of the waveform
                "middle": True,
                "name_size": active.tick_size,
            }
            widest = name_width_mm(names, active.tick_size)
            if len(spans := _spans(p)) > 1:
                above = [_span_name(w) for w in spans]
                look["columns"] = ["\n".join(lines) for lines in above]
                widest = name_width_mm([line for lines in above for line in lines], active.title_size)
            look["col_gap_mm"] = max(5.0, widest + 1.0 - head)  # names must not touch
            look |= {"diameter_mm": head, **found[k], **p.options}
            look["masks"] = [None] * (len(ms) - 1) + [look.pop("mask", None)]
            look.pop("info", None)
            return topo_maps_panel_spec(ms, info, labels=names, group_header=_title(p), style=style, **look)
        if k in states:
            return templates_panel_spec(
                partial(p.draw, *p.args, **{**found[k], **p.options}),
                n_templates=len(states[k]),
                diameter_mm=TEMPLATE_BOX * min(head, BLOCK_HEAD_MM),  # a key, not the subject of the figure
                gap_mm=3.0,
            )
        size = p.size or (_WIDTH.get(p.figure, 50.0), _HEIGHT)
        return panel_spec(partial(p.draw, *p.args, **{**found[k], **p.options}), size, title=_title(p))

    # A trial drawing tells which conditions, scales and limits the panels have in common
    with trial():
        measured = {k: _measure_spec(k, spec_of(k), style=style) for k in panels}
    axes = {k: m.extra["ax"] for k, m in measured.items() if "ax" in m.extra}
    flexible = {k for k in axes if panels[k].figure not in _SQUARE and panels[k].size is None}
    colours = {k: g for k, m in measured.items() for g in m.guides if isinstance(g, ColorGuide)}

    groups: dict[Any, list[str]] = {}
    for k, ax in axes.items():
        guide = extract_legend_guide(ax)
        named = any({e[0] for e in guide.entries} <= set(names) for names in states.values()) if guide else True
        if not named and len(guide.entries) > 1:  # template maps name the states themselves
            groups.setdefault(guide.entries, []).append(k)
    for members in groups.values():
        waves = [k for k in members if panels[k].figure == "waveform" and "ylim" not in panels[k].options]
        if len(waves) > 1:
            lims = [sorted(axes[k].get_ylim()) for k in waves]
            for k in waves:
                found[k]["ylim"] = (min(v[0] for v in lims), max(v[1] for v in lims))
    powers: dict[Any, list[str]] = {}
    for k, g in colours.items():
        if panels[k].figure == "tfr" and "vlim" not in panels[k].options:
            powers.setdefault(g.unit, []).append(k)
    for same in powers.values():
        norms = [colours[k].norm for k in same]
        for k in same:
            found[k]["vlim"] = (min(n.vmin for n in norms), max(n.vmax for n in norms))

    # Heads as large as the fullest row allows with its other panels at three quarters of their width
    columns = {k: -(-len(maps[k][0]) // rows_of(k)) for k in maps} | {
        k: TEMPLATE_BOX * len(names) for k, names in states.items()
    }
    heads = [sum(columns.get(k, 0) for k in keys) for keys in grid]
    largest = _HEAD
    blocks = {k for k in maps if rows_of(k) > 1}
    plots_w = max((sum(measured[k].data_w_mm for k in keys) for keys in grid if set(keys) - set(maps)), default=0)
    if blocks or (plots_w and any(len(keys) > 1 and set(keys) <= set(maps) for keys in grid)):
        largest = BLOCK_HEAD_MM
        if not blocks & flanked:  # below the plots, heads grow with the width of these and stay close together
            most = max(n for keys, n in zip(grid, heads) if set(keys) <= set(maps))
            largest = min(_HEAD, max(BLOCK_HEAD_MM, plots_w / (1.3 * most - 0.3)))
    bars_mm = [_measure_color_guide_mm(g, bar_height_mm=0.6 * largest, style=style) for g in colours.values()]
    bar = max((LAYOUT_TOKENS.cbar_gap_mm + w + right for w, right, *_ in bars_mm), default=0.0)
    first, last = (
        max(getattr(measured[keys[i]], side) for keys in grid) for i, side in ((0, "left_mm"), (-1, "right_mm"))
    )

    room = [largest]
    for keys, n in zip(grid, heads):
        row = [measured[k] for k in keys]
        beside = sum(a.right_mm + LAYOUT_TOKENS.combo_gap_mm + b.left_mm for a, b in zip(row, row[1:]))
        boxes = sum(measured[k].data_w_mm * (0.75 if k in flexible else 1.0) for k in keys)
        if n:
            full = 2 * LAYOUT_TOKENS.outer_margin_mm + first + boxes + beside + last + bar
            room.append(_HEAD + (max_width_mm - full) / n)
    head = max(_SMALLEST_HEAD, min(room))

    specs = {k: spec_of(k, head) for k in panels}

    def scale_y(k: str) -> Any:
        return panels[k].figure, axes[k].get_ylabel(), found[k].get("ylim", axes[k].get_ylim())

    # A name stands once below a stack of panels, and once beside neighbours on one axis
    for r, keys in enumerate(grid):
        under = grid[r + 1] if r + 1 < len(grid) and len(grid[r + 1]) == len(keys) else [None] * len(keys)
        for k, below, before in zip(keys, under, [None, *keys]):
            if k in axes and below in axes and axes[k].get_xlabel() == axes[below].get_xlabel():
                specs[k] = replace(specs[k], draw=_without_name(specs[k].draw, "x"))
            if k in axes and before in axes and scale_y(k) == scale_y(before):
                specs[k] = replace(specs[k], draw=_without_name(specs[k].draw, "y"))

    # Neighbours on one colour scale have one bar, after the last of them
    def scale(k: str | None) -> Any:
        if k not in colours:
            return None
        norm = colours[k].norm
        return colours[k].unit, panels[k].options.get("vlim", found[k].get("vlim", (norm.vmin, norm.vmax)))

    bars = [
        k for keys in grid for k, after in zip(keys, [*keys[1:], None]) if k in colours and scale(k) != scale(after)
    ]
    ends = [keys[-1] for keys in grid]
    outer = next((f"cbar:{k}" for k in ends if k in bars), None)  # the bars at the right end stand outside all rows
    layout = [[c for k in keys for c in ([k, f"cbar:{k}"] if k in bars else [k])] for keys in grid]
    layout += [[f"legend:{i}"] for i in range(len(groups))]
    cells = max(map(len, layout))

    def bar_height(k: str) -> float:
        """Short beside one row of maps, as high as the heads beside a block; never higher than two rows of them."""
        if k not in maps:
            return 0.7 * _HEIGHT
        return 0.6 * head if rows_of(k) == 1 else 2 * head + _ROW_GAP

    out = compose_mosaic(
        [r * cells if r[0].startswith("legend") else r + ["."] * (cells - len(r)) for r in layout],
        specs,
        style=resolve_style(style),
        max_width_mm=max_width_mm,
        cbar_height_by_group={f"cbar:{k}": bar_height(k) for k in bars},
        justify=flexible,
        legend_inside=True,
        beside_bar={k: outer for k in ends if outer and k not in bars},
    )
    placed = out.fig._brainplot_compose_slots
    _level_names(out.fig, [placed[keys[0]][0] for keys in grid if keys[0] in axes], "y")
    for keys in grid:
        _level_names(out.fig, [placed[k][0] for k in keys if k in axes], "x")
    return out
