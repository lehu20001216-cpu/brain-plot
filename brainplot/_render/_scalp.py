"""Shared 2-D scalp projection, non-overlapping inset layout, and head outline helpers.

Used by both ERP topographic grids (:mod:`brainplot._render.waveform`) and
TFR topographic grids / spatial PSD insets (:mod:`brainplot._render.spectral`).
"""

from __future__ import annotations

import re

import numpy as np

from .._house import MM, common_sphere

__all__ = [
    "_draw_head_outline",
    "_draw_topo_grid_head_background",
    "_electrode_grid",
    "_fit_electrodes",
    "_name_electrode",
    "_project_scalp_positions",
    "_resolve_topo_grid_canvas",
]


def _project_scalp_positions(info):
    """Validate finite sensor montage coordinates on `info` and project to normalized 2D scalp coords."""
    import mne
    from mne.channels.layout import _find_topomap_coords

    if not isinstance(info, mne.Info) or not info["ch_names"]:
        raise ValueError("A non-empty mne.Info with EEG channel positions is required for topo_grid.")
    missing = []
    for ch in info["chs"]:
        loc = np.asarray(ch.get("loc", np.zeros(3))[:3], dtype=float)
        if not np.isfinite(loc).all() or float(np.linalg.norm(loc)) <= 1e-12:
            missing.append(ch["ch_name"])
    if missing:
        preview = ", ".join(missing[:6]) + (" ..." if len(missing) > 6 else "")
        raise ValueError(
            f"Missing or invalid montage sensor positions for EEG channel(s): {preview}. "
            "Attach a montage first, e.g. info.set_montage('standard_1020') or info.set_montage('biosemi64')."
        )
    sphere = common_sphere(info)
    pos_2d = np.asarray(
        _find_topomap_coords(info, picks=np.arange(len(info["ch_names"])), sphere=sphere),
        dtype=float,
    )
    if pos_2d.ndim != 2 or pos_2d.shape != (len(info["ch_names"]), 2) or not np.isfinite(pos_2d).all():
        raise ValueError(
            "Could not project EEG sensor positions into finite 2D scalp coordinates. "
            "Attach a valid montage with info.set_montage(...)."
        )
    radius = float(sphere[3])
    return pos_2d / radius, sphere


NAME_MM = 2.6  # an electrode name above its panel
_ROWS = {"FP": 0, "AF": 1, "F": 2, "FC": 3, "FT": 3, "C": 4, "T": 4, "CP": 5, "TP": 5, "P": 6, "PO": 7, "O": 8, "I": 9}
_OLD_NAMES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def _electrode_grid(names, xy):
    """Column (from the midline) and row (from the back) that put every electrode on a level, symmetric grid."""
    named = _named_grid(names, xy)
    return _nearest_grid(xy) if named is None else named


def _named_grid(names, xy):
    """Grid of a 10-20 cap from its names, None for other caps.

    Every row closes up towards the midline, as on the head, where the front and back rows are short.
    """
    cells = []
    for name, (x, _) in zip(names, xy):
        name = name.upper()
        m = re.fullmatch(r"([A-Z]{1,2})(Z|10|[1-9])", _OLD_NAMES.get(name, name))
        if m is None or m[1] not in _ROWS:
            return None
        number = 0 if m[2] == "Z" else int(m[2])
        side = 0 if not number else -1 if number % 2 else 1
        if side * x < 0 or (not side and abs(x) > 0.1):  # another cap that happens to use the same names
            return None
        cells.append((side * ((number + 1) // 2), _ROWS[m[1]]))
    if len(set(cells)) < len(cells):
        return None
    steps = {r: sorted({abs(c) for c, row in cells if row == r} - {0}) for _, r in cells}
    rows = sorted(steps, reverse=True)
    return np.array(
        [(np.sign(c) * (steps[r].index(abs(c)) + 1 if c else 0), rows.index(r)) for c, r in cells], dtype=int
    )


def _nearest_grid(xy):
    """Grid of any other cap: the coarsest one with a place for everyone, filled with the least movement."""
    from scipy.optimize import linear_sum_assignment

    xy = np.asarray(xy, dtype=float)
    xy = xy - (xy.max(0) + xy.min(0)) / 2
    xy /= max(np.hypot(*xy.T).max(), 1e-9)
    for steps in np.arange(0.0, len(xy) + 1.0, 0.25):
        side = np.arange(-int(steps), int(steps) + 1)
        cells = np.array([(c, r) for r in side for c in side if np.hypot(c, r) <= steps])
        if len(cells) >= len(xy):
            break
    cost = ((xy[:, None] - cells / max(steps, 1.0)) ** 2).sum(-1)
    grid = cells[linear_sum_assignment(cost)[1]]
    grid[:, 1] = np.unique(grid[:, 1], return_inverse=True)[1]
    return grid


def _fill_head(grid, spans, r_mm, *, name_mm, gap_mm=1.2):
    """One (x, y, w, h) box per electrode, relative to the head's centre, that together fill a head of ``r_mm``.

    Every row is as tall as its own waveforms need at one common scale, so quiet rows leave their room to the others.
    """
    column, row = grid.T
    middles = np.linspace(0, 1, 81)[:, None]

    def rows(scale):
        edges = np.concatenate([[0.0], np.cumsum(scale * spans + name_mm + gap_mm)])
        return edges[:-1], edges[1:] - gap_mm

    best = (-1.0, 1.0, 0.05, 0.0)
    reach = np.abs(column) + 0.4  # the corners of a panel are nearly always blank
    for width in np.linspace(0.08, 1.2, 80) * r_mm:
        if reach.max() * width >= r_mm:
            break
        low, high = 0.0, 2 * r_mm / spans.max()
        for _ in range(18):
            scale = (low + high) / 2
            bottom, top = rows(scale)
            centre = middles * top[-1]
            far = np.maximum(top[row] - centre, centre - bottom[row])
            radii = np.hypot(reach * width, far).max(axis=1)
            fits = radii.min() <= r_mm and 0.9 * scale * spans.max() <= width
            low, high = (scale, high) if fits else (low, scale)
            if fits:
                middle = float(centre[radii.argmin(), 0])
        if low and width <= 2.4 * (low * spans.max()) + 1e-6 and width * low > best[0]:
            best = (width * low, width, low, middle)
    _, width, scale, middle = best
    bottom, top = rows(scale)
    wide = width - gap_mm
    return np.column_stack(
        [column * width - wide / 2, bottom[row] - middle, np.full(len(row), wide), scale * spans[row]]
    )


def _head_between_corners(corners, *, r_mm=None, size_mm=None, top_mm=1.5):
    """Canvas (w, h) and head (x, y, radius) in mm that leave the bottom left and right ``corners`` (w, h) free.

    The canvas follows from ``r_mm``, or the largest head is fitted into ``size_mm``.
    """
    for r in [r_mm] if size_mm is None else np.linspace(size_mm[0] / 2.12, 5.0, 300):
        width = size_mm[0] if size_mm else max(2.12 * r + 2, corners[0][0] + corners[1][0] + 4)
        y = r + 1.5
        for w_c, h_c in corners:
            across = max(0.0, width / 2 - w_c)
            if across < r + 1.5:
                y = max(y, h_c + float(np.sqrt((r + 1.5) ** 2 - across**2)))
        height = y + 1.1 * r + top_mm
        if size_mm is None or height <= size_mm[1]:
            break
    if size_mm:
        y, height = y + max(0.0, size_mm[1] - height) / 2, size_mm[1]
    return (float(width), float(height)), (float(width / 2), float(y), float(r))


def _fit_electrodes(grid, spans, *, scale_mm, key_mm, top_mm, size_mm=None):
    """Canvas (w, h), head (x, y, radius) and one (x, y, w, h) box per electrode, all in mm.

    ``spans`` is the data range of each row, ``scale_mm`` the room for the tick labels of the scale (as large as the
    largest panel) in the bottom left corner, and ``key_mm`` the size of the key in the right one.
    """
    r_mm = float(np.clip(10 * np.sqrt(np.prod(np.ptp(grid, axis=0) + 1)), 28.0, 84.0))
    corner = (27.0, 20.0)
    for _ in range(4):  # the corner depends on the panel size it helps to decide
        canvas, head = _head_between_corners((corner, key_mm), r_mm=r_mm, size_mm=size_mm, top_mm=top_mm)
        boxes = _fill_head(grid, spans, 0.98 * head[2], name_mm=NAME_MM)
        corner = (boxes[0, 2] + scale_mm[0], boxes[:, 3].max() + scale_mm[1])
    return canvas, head, boxes + (head[0], head[1], 0.0, 0.0)


def _draw_head_outline(ax, style, *, legacy: bool | None = None):
    """Draw a clean 2D scalp head circle with nose and ear markers in normalized coordinates."""
    from matplotlib.patches import Circle

    is_legacy = bool(legacy) if legacy is not None else (getattr(style, "name", None) == "legacy")
    edge = "#444444" if is_legacy else style.spine
    lw = max(0.6, style.axes_linewidth)
    head = Circle((0.0, 0.0), 1.0, fill=False, edgecolor=edge, linewidth=lw, alpha=0.5, zorder=1)
    ax.add_patch(head)
    # Nose triangle
    ax.plot([-0.08, 0.0, 0.08], [0.996, 1.09, 0.996], color=edge, linewidth=lw, alpha=0.5, zorder=1)
    # Left and right ear arcs
    theta = np.linspace(-0.35, 0.35, 25)
    ear_x = 1.0 + 0.055 * np.cos(theta * (np.pi / 0.7))
    ear_y = 0.14 * np.sin(theta * (np.pi / 0.7))
    ax.plot(ear_x, ear_y, color=edge, linewidth=lw, alpha=0.5, zorder=1)
    ax.plot(-ear_x, ear_y, color=edge, linewidth=lw, alpha=0.5, zorder=1)
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.10, 1.15)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


def _resolve_topo_grid_canvas(fig, subfig, ax, *, figsize_mm, dpi: int, style):
    """Validate target exclusivity and resolve topo grid canvas dimensions, container, and slot factory."""
    from matplotlib.axes import Axes
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure, SubFigure

    from .topomap import _root_figure

    provided_targets = sum(x is not None for x in (fig, subfig, ax))
    if provided_targets > 1:
        raise ValueError("Specify at most one of 'fig', 'subfig', or 'ax'.")

    w_mm, h_mm = float(figsize_mm[0]), float(figsize_mm[1])
    container = None
    host_ax = None
    if ax is not None:
        if not isinstance(ax, Axes):
            raise TypeError("ax must be a matplotlib.axes.Axes.")
        host_ax = ax
        root_fig = _root_figure(ax)
        pos_box = ax.get_position()
        fig_w_in, fig_h_in = root_fig.get_size_inches()
        w_mm = max(25.0, float(pos_box.width * fig_w_in) / MM)
        h_mm = max(25.0, float(pos_box.height * fig_h_in) / MM)
        ax.set_axis_off()
    elif subfig is not None:
        if not isinstance(subfig, SubFigure):
            raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
        container = subfig
        root_fig = _root_figure(subfig)
        fig_w_in, fig_h_in = root_fig.get_size_inches()
        rel = subfig.bbox_relative
        w_mm = max(25.0, float(rel.width * fig_w_in) / MM)
        h_mm = max(25.0, float(rel.height * fig_h_in) / MM)
    elif fig is None:
        fig = Figure(figsize=(w_mm * MM, h_mm * MM), dpi=dpi, facecolor=style.facecolor)
        FigureCanvasAgg(fig)
        container = fig
        root_fig = fig
    else:
        container = fig
        root_fig = _root_figure(fig)

    def _add_slot_axes(rect, *, zorder):
        if host_ax is not None:
            return host_ax.inset_axes(rect, zorder=zorder)
        return container.add_axes(rect, zorder=zorder)

    return w_mm, h_mm, container, host_ax, root_fig, _add_slot_axes


def _draw_topo_grid_head_background(
    add_slot_axes,
    *,
    cx_head: float,
    cy_head: float,
    r_head: float,
    w_mm: float,
    h_mm: float,
    style,
    legacy: bool | None = None,
):
    """Create the background head outline Axes for a 2D topo grid and mark it for QA."""
    head_half_x = 1.12 * r_head
    head_half_y_bot = 1.10 * r_head
    head_half_y_top = 1.15 * r_head
    head_rect = [
        (cx_head - head_half_x) / w_mm,
        (cy_head - head_half_y_bot) / h_mm,
        (2.0 * head_half_x) / w_mm,
        (head_half_y_bot + head_half_y_top) / h_mm,
    ]
    head_ax = add_slot_axes(head_rect, zorder=0)
    head_ax.set_facecolor("none")
    head_ax._brainplot_is_background = True
    _draw_head_outline(head_ax, style, legacy=legacy)
    return head_ax


def _name_electrode(ax, name, style, *, legacy=False):
    from ._axes import house_font

    ax.annotate(
        name,
        (0.5, 1.0),
        xycoords="axes fraction",
        xytext=(0, 0.8),
        textcoords="offset points",
        ha="center",
        va="bottom",
        color=style.ink,
        fontproperties=house_font(style.tick_size, legacy=legacy),
    )
