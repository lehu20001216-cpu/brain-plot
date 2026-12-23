"""``bp.compose``: a figure from single figures, written as they are written alone, laid out by the house rules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

import numpy as np

from ._tokens import LAYOUT_TOKENS

# mm; data boxes have one height, and "square" figures are as wide as high
_HEIGHT = 34.0
_WIDTH = {"waveform": 62.0, "tfr": 46.0, "points": 40.0, "generalization": _HEIGHT, "confusion": _HEIGHT}
_SQUARE = {"generalization", "confusion", "transitions", "connectivity"}
_HEAD, _SMALLEST_HEAD = 26.0, 14.0
_BAR = 12.0  # a colour bar with its numbers and the gap before it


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

    def panel(*args: Any, title: str | None = None, size: tuple[float, float] | None = None, **options: Any) -> Panel:
        extra = {k: options.pop(k) for k in ("window", "difference") if figure == "topomap" and k in options}
        return Panel(figure, draw, args, options, title, size, extra)

    panel.__doc__ = f"""The figure as a panel for ``bp.compose``; the arguments are those of ``{figure}``.

    ``title`` stands beside the panel letter, ``size=(width, height)`` in mm fixes the data box."""
    return panel


def _maps(p: Panel) -> tuple[list[np.ndarray], Any, list[str]]:
    """The maps of a topomap panel, one per condition and one for the difference, with their names."""
    data = p.args[0]
    data = dict(data) if isinstance(data, Mapping) else {"": data}
    window, info = p.extra.get("window"), p.options.get("info")
    if all(hasattr(v, "times") for v in data.values()):
        if window is None:
            raise ValueError("a topomap panel of Evoked data needs window=(start, end) in seconds.")
        info = next(iter(data.values())).info
        for name, ev in data.items():
            inside = (ev.times >= window[0] - 1e-9) & (ev.times <= window[1] + 1e-9)
            if not inside.any():
                raise ValueError(f"window={window} holds no sample.")
            data[name] = ev.data[:, inside].mean(1) * 1e6
    elif info is None:
        raise ValueError("a topomap panel of arrays needs info=, the mne.Info of the channels.")
    maps, names = [np.asarray(v, dtype=float) for v in data.values()], list(data)
    if p.extra.get("difference"):
        if len(maps) != 2:
            raise ValueError(f"difference=True needs two conditions; got {len(maps)}.")
        maps, names = [*maps, maps[0] - maps[1]], [*names, f"{names[0]} − {names[1]}"]
    return maps, info, names


def _title(p: Panel) -> str | None:
    if p.title is not None:
        return p.title
    if p.figure == "topomap":
        return "{:g}–{:g} ms".format(*(1000 * s for s in p.extra["window"])) if "window" in p.extra else None
    picks = p.options.get("picks")
    return None if picks is None else picks if isinstance(picks, str) else ", ".join(map(str, picks))


def _with_key_inside(draw: Any, grow: float):
    """``draw`` with its own key in a free corner, for a panel whose conditions no other panel shows."""

    def f(ax):
        from ._render._axes import house_font, key_inside
        from ._style import resolve_style

        out = draw(ax)
        handles, names = ax.get_legend_handles_labels()
        key_inside(ax, handles, names, grow=grow, prop=house_font(resolve_style(None).legend_size))
        return out

    return f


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
    is found and drawn once: scalp maps share one colour scale and one head size, and each row of them has one short bar;
    waveforms of the same conditions share the voltage axis; conditions shown by several panels have one key below, those
    of one panel are named inside it. A waveform beside or above scalp maps shades their time windows.
    """
    from ._compose import (
        ColorGuide,
        _measure_spec,
        compose_mosaic,
        extract_legend_guide,
        panel_spec,
        shared_rounded_vlim,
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
    found: dict[str, dict[str, Any]] = {k: {} for k in panels}  # arguments that follow from the other panels

    units: dict[str, list[str]] = {}
    for k in maps:
        units.setdefault(panels[k].options.get("unit", "µV"), []).append(k)
    for same in units.values():
        vlim = shared_rounded_vlim([m for k in same for m in maps[k][0]], maps[same[0]][1])
        found |= {k: {"vlim": vlim} for k in same}
    for r, keys in enumerate(grid):
        under = grid[r + 1] if r + 1 < len(grid) and not any(k in maps for k in keys) else []
        beside = under if under and all(k in maps for k in under) else keys
        windows = list(dict.fromkeys(panels[k].extra["window"] for k in beside if "window" in panels[k].extra))
        for k in keys:
            if panels[k].figure == "waveform":
                found[k] = {"roi_label": False} | ({"windows": windows} if windows else {})

    def spec_of(k: str, head: float = _HEAD):
        p = panels[k]
        if k in maps:
            ms, info, names = maps[k]
            look = {"col_gap_mm": 5.0, "flush": True, "middle": True, "name_size": resolve_style(style).tick_size}
            look |= {"diameter_mm": head, **found[k], **p.options}
            look["masks"] = [None] * (len(ms) - 1) + [look.pop("mask", None)]
            look.pop("info", None)
            return topo_maps_panel_spec(ms, info, labels=names, group_header=_title(p), style=style, **look)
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
        if guide is not None and len(guide.entries) > 1:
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
    head = _HEAD
    for keys in grid:
        if heads := sum(len(maps[k][0]) for k in keys if k in maps):
            widths = (
                m.left_mm + m.right_mm + m.data_w_mm * (0.75 if k in flexible else 1.0)
                for k, m in ((k, measured[k]) for k in keys)
            )
            full = sum(widths) + 2 * LAYOUT_TOKENS.outer_margin_mm + LAYOUT_TOKENS.combo_gap_mm * (len(keys) - 1) + _BAR
            head = min(head, max(_SMALLEST_HEAD, _HEAD - (full - max_width_mm) / heads))

    specs = {k: spec_of(k, head) for k in panels}
    for members in groups.values():
        if len(members) == 1:
            (k,) = members
            grow = 0.0 if "ylim" in panels[k].options else 0.3
            specs[k] = replace(specs[k], draw=_with_key_inside(specs[k].draw, grow))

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
        return (colours[k].unit, panels[k].options.get("vlim", found[k].get("vlim", k))) if k in colours else None

    bars = [
        k for keys in grid for k, after in zip(keys, [*keys[1:], None]) if k in colours and scale(k) != scale(after)
    ]
    layout = [[c for k in keys for c in ([k, f"cbar:{k}"] if k in bars else [k])] for keys in grid]
    layout += [[f"legend:{i}"] for i in range(sum(len(m) > 1 for m in groups.values()))]
    columns = max(map(len, layout))
    out = compose_mosaic(
        [r * columns if r[0].startswith("legend") else r + ["."] * (columns - len(r)) for r in layout],
        specs,
        style=resolve_style(style),
        max_width_mm=max_width_mm,
        cbar_height_by_group={f"cbar:{k}": 0.6 * head if k in maps else 0.7 * _HEIGHT for k in bars},
        justify=flexible,
    )
    placed = out.fig._brainplot_compose_slots
    _level_names(out.fig, [placed[keys[0]][0] for keys in grid if keys[0] in axes], "y")
    for keys in grid:
        _level_names(out.fig, [placed[k][0] for k in keys if k in axes], "x")
    return out
