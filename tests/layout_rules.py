"""Faults of a finished figure against the house rules of layout: full rows, level edges, balance, equal siblings."""

from collections import defaultdict

import numpy as np
from matplotlib.collections import QuadMesh

from brainplot._compose import measure_head_outline_bbox_px

MM = 25.4


def _groups(values, tol):
    """Sorted values cut into runs whose neighbours differ by at most ``tol``."""
    values = np.sort(np.asarray(values, dtype=float))
    return np.split(values, np.flatnonzero(np.diff(values) > tol) + 1)


def _is_bar(ax):
    return getattr(ax, "_brainplot_part", None) == "colorbar" or hasattr(ax, "_brainplot_cbar_quantity")


def _legends(fig):
    found = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    return [g for g in found if g.get_visible()]


def _links(artist):
    return getattr(artist, "_brainplot_part", None) == "edge"


def layout_faults(fig, *, empty_corner=0.15):
    """Return one sentence per broken rule; an empty list means the figure is tidy."""
    fig.canvas.draw()
    renderer, mm = fig.canvas.get_renderer(), MM / fig.dpi
    faults = []

    # Full rows: rows of maps end at one edge, and keys never end in a short row.
    axes = [ax for ax in fig.axes if ax.get_visible()]
    heads = {ax: np.array(b) * mm for ax in axes if (b := measure_head_outline_bbox_px(ax, renderer)) is not None}
    boxes = np.array(list(heads.values())).reshape(-1, 4)
    if len(boxes):
        middle = (boxes[:, 1] + boxes[:, 3]) / 2
        rows = [boxes[(middle >= r[0]) & (middle <= r[-1])] for r in _groups(middle, 1.0)]
        if len({len(r) for r in rows}) > 1 and np.ptp([r[:, 2].max() for r in rows]) > 1.0:
            faults.append(f"rows of maps hold {[len(r) for r in rows]} heads")
        if np.ptp([len(_groups(r[:, 0], 0.3)) for r in rows]) == 0 and len(_groups(boxes[:, 0], 0.3)) != len(rows[0]):
            faults.append("maps of different rows are not in one column")
        # Equal siblings: heads of one figure have one size.
        if np.ptp(boxes[:, 2] - boxes[:, 0]) > 0.3:
            faults.append(f"heads differ in size by {np.ptp(boxes[:, 2] - boxes[:, 0]):.1f} mm")
    for key in _legends(fig):
        n, ncol = len(key.get_texts()), key._ncols
        if n > ncol and n % ncol:
            faults.append(f"the key has {n} entries in {ncol} columns")

    # Colour bars: one width, level with what they explain, one range per quantity.
    bars = [ax for ax in axes if _is_bar(ax)]
    frames = {ax: np.array(ax.get_window_extent(renderer).extents) * mm for ax in axes}
    if bars and np.ptp([frames[b][2] - frames[b][0] for b in bars]) > 0.2:
        faults.append("colour bars differ in width")
    images = [
        f
        for ax, f in frames.items()
        if ax not in heads
        and ax not in bars
        and (ax.images or any(isinstance(c, QuadMesh) or _links(c) for c in ax.get_children()))
    ]
    for bar in bars:
        lo, hi = frames[bar][[1, 3]]
        near = [b for b in [*boxes, *images] if min(hi, b[3]) - max(lo, b[1]) > 0.2 * (b[3] - b[1])]
        if not near:
            faults.append("a colour bar stands beside nothing")
        elif abs((lo + hi) / 2 - (min(b[1] for b in near) + max(b[3] for b in near)) / 2) > 1.0:
            faults.append("a colour bar is off the middle of its maps")
    ranges = defaultdict(set)
    for bar in bars:
        ranges[getattr(bar, "_brainplot_cbar_quantity", "one")].add(tuple(np.round(bar.get_ylim(), 9)))
    faults += [f"{q}: colour bars show {len(r)} ranges" for q, r in ranges.items() if len(r) > 1]

    # Balance: no corner of the exported (cropped) figure is empty.
    ink = (np.asarray(fig.canvas.buffer_rgba())[..., :3] < 250).any(-1)
    for ax, box in frames.items():
        if ax not in heads and ax.axison:  # white space inside a plot belongs to its data
            x0, y0, x1, y1 = np.clip(np.round(box / mm).astype(int), 0, None)
            ink[max(len(ink) - y1, 0) : len(ink) - y0, x0:x1] = True
    ys, xs = np.nonzero(ink)
    ink = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    corners = {"upper left": ink, "upper right": ink[:, ::-1], "lower left": ink[::-1], "lower right": ink[::-1, ::-1]}
    for name, part in corners.items():
        first = np.where(part.any(1), part.argmax(1), part.shape[1])  # blank pixels before the first ink of each row
        area = (np.minimum.accumulate(first) * np.arange(1, len(first) + 1)).max() / part.size
        if area > empty_corner:
            faults.append(f"the {name} corner is empty ({area:.0%} of the figure)")
    return faults
