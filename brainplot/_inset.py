"""Scalp maps inside the frame of a waveform: ``bp.erp.waveform.panel(data, picks="Pz", inset=(0.3, 0.6))``.

The curves lead. Heads go where the curves leave the frame empty; they get smaller, or stand below each other, before the
voltage axis gives way, and it gives way by a quarter at most. What does not fit then is refused.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product
from typing import Any

import numpy as np

_HEADS = tuple(np.arange(16.0, 7.5, -0.5).tolist())  # mm, largest first
_GAP, _NAME, _PAD = 1.6, 2.7, 1.0  # mm
_GROWTH = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25)  # share of the voltage range added above or below the curves
_CELL = 0.4  # mm, grid on which free places are looked for


def bar_beside(ax: Any, shown: Any, low: float, top: float, vlim: tuple[float, float], unit: str, active: Any) -> None:
    """The colour bar of the heads that reach from ``low`` to ``top`` mm above the time axis, right of the frame."""
    from ._render._axes import style_colorbar

    box, mm = ax.get_window_extent(), 25.4 / ax.figure.dpi
    width, height = box.width * mm, box.height * mm
    c = ax.inset_axes((1 + 2.0 / width, low / height, 1.4 / width, (top - low) / height))
    c._brainplot_is_inset = True
    style_colorbar(ax.figure.colorbar(shown, cax=c), size=int(active.tick_size), vlim=vlim, label=unit)


def with_key_below(draw: Any):
    """``draw`` with its conditions named under the time axis of the panel itself."""

    def f(ax: Any) -> Any:
        from ._design import shown
        from ._render._axes import house_font
        from ._style import resolve_style

        out = draw(ax)
        handles, names = ax.get_legend_handles_labels()
        below = (-11.0 if ax.get_xlabel() else -6.5) / (ax.get_window_extent().height * 25.4 / ax.figure.dpi)
        look = {"frameon": False, "handlelength": 1.6, "columnspacing": 1.2, "borderpad": 0.0, "borderaxespad": 0.0}
        look |= {"ncol": len(names), "prop": house_font(resolve_style(None).legend_size)}
        ax.legend(handles, shown(names), loc="upper center", bbox_to_anchor=(0.5, below), **look)
        for h in handles:
            h.set_label("_named_below")
        return out

    return f


def _taken(ax: Any, limits: tuple[float, float], width: float, height: float) -> np.ndarray:
    """Cells of the frame, from its lower left corner, that hold a curve, its band, the zero line or the event line."""
    x0, x1 = ax.get_xlim()
    nx, ny = int(width / _CELL), int(height / _CELL)
    grid = np.zeros((ny, nx), dtype=bool)
    at = x0 + (np.arange(nx) + 0.5) / nx * (x1 - x0)

    def fill(low: np.ndarray, high: np.ndarray) -> None:
        a, b = ((v - limits[0]) / (limits[1] - limits[0]) * ny for v in (low, high))
        margin = 0.8 / _CELL
        rows = np.arange(ny)[:, None] + 0.5
        grid[(rows >= a - margin) & (rows <= b + margin)] = True

    for line in ax.lines:
        x, y = (np.asarray(v, dtype=float) for v in line.get_data())
        if len(x) > 10:
            v = np.interp(at, x, y, left=np.nan, right=np.nan)
            step = np.abs(np.gradient(np.nan_to_num(v)))  # a steep curve covers several cells of its column
            fill(v - step, v + step)
    for c in ax.collections:
        for p in c.get_paths():
            if len(p.vertices) > 20:
                cell = np.clip(np.nan_to_num((p.vertices[:, 0] - x0) / (x1 - x0) * nx), 0, nx - 1).astype(int)
                low, high = np.full(nx, np.nan), np.full(nx, np.nan)
                np.fmin.at(low, cell, p.vertices[:, 1])
                np.fmax.at(high, cell, p.vertices[:, 1])
                fill(low, high)
    fill(np.zeros(nx), np.zeros(nx))
    if x0 < 0 < x1:
        zero = int(-x0 / (x1 - x0) * nx)
        grid[:, : zero + 3] = True  # nothing before the event: heads belong to what follows it
    return grid


def _free(grid: np.ndarray, wide: float, tall: float, right: bool) -> tuple[int, int] | None:
    """Lower left cell of the free place of that size nearest to a right corner."""
    h, w = int(np.ceil(tall / _CELL)), int(np.ceil(wide / _CELL))
    if h > grid.shape[0] or w > grid.shape[1]:
        return None
    s = np.pad(grid.astype(int).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    empty = s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w] == 0
    if right:
        empty[:, : grid.shape[1] // 2] = False
    rows, cols = np.nonzero(empty)
    if not len(rows):
        return None
    from_edge = np.minimum(rows, grid.shape[0] - h - rows)
    best = int(np.argmin((grid.shape[1] - w - cols) + from_edge))
    return int(rows[best]), int(cols[best])


def _places(
    ax: Any, windows: int, n: int, names_mm: float, width: float, height: float, largest: float
) -> tuple[Any, ...] | None:
    """Head size, columns, limits and one place per window: on the right if possible, heads as large as possible there."""
    low, high = ax.get_ylim()
    shapes = [c for c in range(n, 0, -1) if n % c == 0]
    for right, head, grow in product((True, False), [h for h in _HEADS if h <= largest], _GROWTH):
        sides = [(0.0, 0.0)] if not grow else [(0.0, grow), (grow, 0.0), (grow / 2, grow / 2)]
        for (below, above), columns in product(sides, shapes):
            limits = (low - below * (high - low), high + above * (high - low))
            grid = _taken(ax, limits, width, height)
            step = max(head + _GAP, names_mm + 1.0)
            wide, tall = columns * step, _NAME + 1.0 + n // columns * (head + _NAME + 0.8)
            found = []
            for _ in range(windows):
                place = _free(grid, wide + _PAD, tall + _PAD, right)
                if place is None:
                    break
                r, c = place
                grid[r : r + int(tall / _CELL) + 2, c : c + int(wide / _CELL) + 2] = True
                found.append((c * _CELL + _PAD / 2, r * _CELL + _PAD / 2 + tall, step))
            else:
                return head, columns, limits, sorted(found, key=lambda at: (at[0], -at[1]))  # in the order of time
    return None


def with_maps_inside(
    draw: Any,
    rows: Sequence[Sequence[Any]],
    titles: Sequence[str],
    names: Sequence[str],
    bar: bool = True,
    largest: float = _HEADS[0],
    **look: Any,
):
    """``draw`` with the heads of each time window in a free place of the frame, ``largest`` mm wide at most; ``bar`` adds the colour bar."""

    def f(ax: Any) -> Any:
        from ._compose import _in_panel
        from ._guides import name_width_mm
        from ._render._axes import house_font
        from ._style import resolve_style
        from .topo import plot

        out = _in_panel(draw)(ax)
        if ax.yaxis_inverted():
            raise ValueError("inset= draws positive up; put a topomap panel beside a waveform with negative up.")
        active = resolve_style(None)
        size = active.tick_size - 0.5
        box, mm = ax.get_window_extent(), 25.4 / ax.figure.dpi
        width, height, n = box.width * mm, box.height * mm, len(names)
        ticks = [v for v in ax.get_yticks() if ax.get_ylim()[0] <= v <= ax.get_ylim()[1]]
        found = _places(ax, len(rows), n, name_width_mm(names, size), width, height, largest)
        if found is None:
            raise ValueError(
                f"The curves leave no room for {n * len(rows)} maps in {width:.0f} x {height:.0f} mm. Use one window, "
                "a larger size=(w, h), or a topomap panel beside the waveform."
            )
        head, columns, limits, places = found
        ax._brainplot_head = head
        ax.set_ylim(limits)
        ax.set_yticks(ticks)
        ax._brainplot_fixed_y = True  # the key must not squeeze the curves either
        font = {"fontproperties": house_font(size), "color": active.ink, "transform": ax.transAxes, "ha": "center"}
        for maps, title, (left, top, step) in zip(rows, titles, places):
            ax.text((left + columns * step / 2) / width, top / height, title, va="top", **font)
            for i, (m, name) in enumerate(zip(maps, names)):
                x = left + (i % columns) * step + (step - head) / 2
                y = top - _NAME - 1.0 - head - (i // columns) * (head + _NAME + 0.8)
                a = ax.inset_axes((x / width, y / height, head / width, head / height))
                plot(m, ax=a, compose=True, **look)
                a.set_facecolor("none")
                a._brainplot_is_inset = True
                ax.text((x + head / 2) / width, (y - 0.4) / height, name, va="top", **font)
        if bar:
            image = ax.child_axes[-1].images[0]
            top = places[-1][1] - _NAME - 1.0  # level with the heads it belongs to
            low = top - head - (n // columns - 1) * (head + _NAME + 0.8)
            long = max(head, 0.6 * (top - low))
            middle = (top + low) / 2
            bar_beside(ax, image, middle - long / 2, middle + long / 2, look["vlim"], look["unit"], active)
        return out

    return f
