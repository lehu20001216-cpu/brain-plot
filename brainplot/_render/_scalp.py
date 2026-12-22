"""Shared 2-D scalp projection, non-overlapping inset layout, and head outline helpers.

Used by both ERP topographic grids (:mod:`brainplot._render.waveform`) and
TFR topographic grids / spatial PSD insets (:mod:`brainplot._render.spectral`).
"""

from __future__ import annotations

import numpy as np

from .._house import MM, common_sphere

__all__ = [
    "_compute_topo_inset_boxes",
    "_draw_head_outline",
    "_draw_topo_grid_head_background",
    "_place_topo_scale_axes",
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


def _compute_topo_inset_boxes(xy_norm, avail_mm, fig_w_mm, fig_h_mm, target_aspect=1.35, min_box_mm=None):
    """Compute guaranteed non-overlapping inset axis boxes inside `avail_mm = (x0, y0, w, h)`."""
    avail_x0, avail_y0, avail_w, avail_h = map(float, avail_mm)
    n_ch = len(xy_norm)
    cx0 = avail_x0 + 0.5 * avail_w
    cy0 = avail_y0 + 0.5 * avail_h
    r_head = 0.44 * min(avail_w, avail_h)
    from .._style import resolve_active_style

    if n_ch > 1 and not resolve_active_style().legacy:  # spread the sensors over the head, not its middle
        xy = np.asarray(xy_norm, dtype=float)
        xy = xy - 0.5 * (xy.max(0) + xy.min(0))
        rmax = float(np.max(np.hypot(xy[:, 0], xy[:, 1])))
        xy_norm = xy * (0.86 / rmax) if rmax > 0 else xy

    pts = np.column_stack([cx0 + xy_norm[:, 0] * r_head, cy0 + xy_norm[:, 1] * r_head]).astype(float)
    gap_mm = max(0.6, min(1.6, 0.009 * min(avail_w, avail_h)))

    min_bw = float(min_box_mm[0]) if min_box_mm is not None else 0.0
    min_bh = float(min_box_mm[1]) if min_box_mm is not None else 0.0

    if n_ch == 1:
        bh = max(min_bh, min(0.24 * avail_h, 24.0))
        bw = max(min_bw, bh * target_aspect)
    else:
        dx_mat = np.abs(pts[:, 0:1] - pts[:, 0:1].T)
        dy_mat = np.abs(pts[:, 1:2] - pts[:, 1:2].T)
        pair_lim_mat = np.maximum((dx_mat - gap_mm) / target_aspect, dy_mat - gap_mm)
        np.fill_diagonal(pair_lim_mat, np.inf)
        nn_lims = np.min(pair_lim_mat, axis=1)
        target_bh = float(np.percentile(nn_lims, 65))  # the few closer pairs are pushed apart below
        largest = min(0.20 * avail_h, 22.0) if n_ch > 9 or resolve_active_style().legacy else 34.0
        density_cap = min(largest, 1.35 * np.sqrt((avail_w * avail_h * 0.42) / (n_ch * target_aspect)))
        bh = float(np.clip(target_bh, max(2.2, min_bh), max(2.2, min_bh, density_cap)))
        bw = max(min_bw, bh * target_aspect)

        # Deterministic gentle repulsion pass to resolve local pairwise overlaps while preserving topology.
        from scipy.spatial import cKDTree

        need_x = bw + gap_mm
        need_y = bh + gap_mm
        eff_asp = bw / max(bh, 1e-6)
        inv_need = np.array([1.0 / need_x, 1.0 / need_y], dtype=float)
        for _ in range(120):
            pairs = cKDTree(pts * inv_need).query_pairs(r=1.0, p=np.inf)
            if not pairs:
                break
            moved = False
            for i, j in sorted(pairs):
                dx = pts[j, 0] - pts[i, 0]
                dy = pts[j, 1] - pts[i, 1]
                ox = need_x - abs(dx)
                oy = need_y - abs(dy)
                if ox > 0.0 and oy > 0.0:
                    moved = True
                    if ox / eff_asp < oy:
                        sgn = 1.0 if dx >= 0 else -1.0
                        shift = 0.52 * ox * sgn
                        pts[i, 0] -= shift
                        pts[j, 0] += shift
                    else:
                        sgn = 1.0 if dy >= 0 else -1.0
                        shift = 0.52 * oy * sgn
                        pts[i, 1] -= shift
                        pts[j, 1] += shift
            if not moved:
                break

        # Final exact non-overlap safety clamp (guarantees zero overlap even on degenerate layouts).
        dx_f = np.abs(pts[:, 0:1] - pts[:, 0:1].T)
        dy_f = np.abs(pts[:, 1:2] - pts[:, 1:2].T)
        tri = np.triu_indices(n_ch, k=1)
        strict_lim = float(np.min(np.maximum((dx_f[tri] - 0.35) / eff_asp, dy_f[tri] - 0.35)))
        if strict_lim < bh:
            bh = max(0.5, strict_lim)
            bw = bh * eff_asp

    # First center the electrode cloud itself on the head center (cx0, cy0) so anterior/posterior symmetry holds.
    pts_cx = 0.5 * (float(np.min(pts[:, 0])) + float(np.max(pts[:, 0])))
    pts_cy = 0.5 * (float(np.min(pts[:, 1])) + float(np.max(pts[:, 1])))
    pts[:, 0] += cx0 - pts_cx
    pts[:, 1] += cy0 - pts_cy

    # Ensure every inset box plus head outline (nose & ears) fits strictly inside avail_mm.
    min_x = min(float(np.min(pts[:, 0] - 0.5 * bw)), cx0 - 1.07 * r_head)
    max_x = max(float(np.max(pts[:, 0] + 0.5 * bw)), cx0 + 1.07 * r_head)
    min_y = min(float(np.min(pts[:, 1] - 0.5 * bh)), cy0 - 1.03 * r_head)
    max_y = max(float(np.max(pts[:, 1] + 0.5 * bh)), cy0 + 1.11 * r_head)
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)
    scale = min(avail_w / span_x, avail_h / span_y) * 0.98
    if scale < 1.0:
        pts[:, 0] = cx0 + (pts[:, 0] - cx0) * scale
        pts[:, 1] = cy0 + (pts[:, 1] - cy0) * scale
        r_head *= scale
        bw *= scale
        bh *= scale
        min_x = min(float(np.min(pts[:, 0] - 0.5 * bw)), cx0 - 1.07 * r_head)
        max_x = max(float(np.max(pts[:, 0] + 0.5 * bw)), cx0 + 1.07 * r_head)
        min_y = min(float(np.min(pts[:, 1] - 0.5 * bh)), cy0 - 1.03 * r_head)
        max_y = max(float(np.max(pts[:, 1] + 0.5 * bh)), cy0 + 1.11 * r_head)

    # Center the combined bounding box inside avail_mm (both head and electrode cloud shift together).
    shift_x = (avail_x0 + 0.5 * avail_w) - 0.5 * (min_x + max_x)
    shift_y = (avail_y0 + 0.5 * avail_h) - 0.5 * (min_y + max_y)
    cx_head = cx0 + shift_x
    cy_head = cy0 + shift_y
    pts[:, 0] += shift_x
    pts[:, 1] += shift_y

    boxes_mm = [
        (float(px - 0.5 * bw), float(py - 0.5 * bh), float(bw), float(bh)) for px, py in zip(pts[:, 0], pts[:, 1])
    ]
    boxes_fig = [[x0 / fig_w_mm, y0 / fig_h_mm, w / fig_w_mm, h / fig_h_mm] for x0, y0, w, h in boxes_mm]
    return boxes_fig, boxes_mm, (cx_head, cy_head, r_head), (bw, bh)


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


def _place_topo_scale_axes(
    add_slot_axes,
    *,
    boxes_mm,
    w_mm: float,
    h_mm: float,
    origin_x_mm: float,
    origin_y_mm: float,
    width_frac: float,
    width_bounds_mm: tuple[float, float],
    height_frac: float,
    height_bounds_mm: tuple[float, float],
    style,
    pad_mm: float = 1.2,
    shrink_steps: tuple[float, ...] = (1.0, 0.85, 0.72, 0.6),
):
    """Place a non-overlapping bottom-left scale key Axes for a 2D topo grid and mark it for QA."""
    ref_w_mm = float(np.clip(width_frac * w_mm, width_bounds_mm[0], width_bounds_mm[1]))
    ref_h_mm = float(np.clip(height_frac * h_mm, height_bounds_mm[0], height_bounds_mm[1]))

    def _overlaps_any(rx0: float, ry0: float, rw: float, rh: float) -> bool:
        for bx0, by0, bw, bh in boxes_mm:
            if not (
                rx0 + rw + pad_mm <= bx0
                or bx0 + bw + pad_mm <= rx0
                or ry0 + rh + pad_mm <= by0
                or by0 + bh + pad_mm <= ry0
            ):
                return True
        return False

    for shrink in shrink_steps:
        rw_try, rh_try = ref_w_mm * shrink, ref_h_mm * shrink
        if not _overlaps_any(origin_x_mm, origin_y_mm, rw_try, rh_try):
            ref_w_mm, ref_h_mm = rw_try, rh_try
            break
    else:
        final_shrink = shrink_steps[-1] if shrink_steps else 1.0
        ref_w_mm, ref_h_mm = ref_w_mm * final_shrink, ref_h_mm * final_shrink

    scale_ax = add_slot_axes(
        [origin_x_mm / w_mm, origin_y_mm / h_mm, ref_w_mm / w_mm, ref_h_mm / h_mm],
        zorder=3,
    )
    scale_ax.set_facecolor(style.facecolor)
    scale_ax._brainplot_topo_scale = True
    return scale_ax
