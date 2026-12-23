"""Structured QA checks, exported artifact verification, and presentation-only auto-repair for brain-plot."""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
from pathlib import Path
import re
import textwrap
import matplotlib.collections as mcollections
import matplotlib.colors as mcolors
import matplotlib.contour as mcontour
import matplotlib.transforms as mtransforms
import numpy as np

from brainplot._style import audit_palette, contrast_ratio, get_preset, MM
from brainplot._themes import COLOR_THEMES

#: Tier-1 hard structural & truthfulness checks — ALWAYS ``severity="FAIL"`` in BOTH house and fidelity modes.
TIER1_HARD_CHECKS: frozenset[str] = frozenset(
    {
        "canvas_clip",
        "legend_clip",
        "text_overlap",
        "axes_overlap",
        "text_contrast",
        "topomap_circularity",
        "empty_data_panel",
        "missing_legend",
        "missing_colorbar",
        "svg_editable_text",
        "pdf_artifact",
        "eps_artifact",
        "tiff_artifact",
    }
)

#: Tier-2 house-style aesthetic & physical size checks — ``FAIL`` in house mode, downgraded to ``WARN`` in fidelity mode.
TIER2_HOUSE_CHECKS: frozenset[str] = frozenset(
    {
        "palette_accessibility",
        "physical_png_size",
    }
)

#: Hard-gate QA checks whose violations produce ``severity="FAIL"`` in default house mode.
HARD_GATE_CHECKS: frozenset[str] = TIER1_HARD_CHECKS | TIER2_HOUSE_CHECKS

#: Maximum DPI used for internal canvas/pixel QA probing (keeps 600 DPI QA well under 0.3s).
_QA_PROBE_MAX_DPI: float = 150.0

#: Advisory QA checks whose notices produce ``severity="WARN"`` (non-blocking guidance).
ADVISORY_CHECKS: frozenset[str] = frozenset(
    {
        "canvas_width_limit",
        "canvas_height_limit",
        "provenance_metadata",
    }
)


@dataclass
class QACheck:
    check_id: str
    panel_id: str
    severity: str  # "PASS" | "WARN" | "FAIL"
    observed: str
    expected: str
    fix: str
    status: str  # "ok" | "needs_fix" | "repaired"
    diagnostics: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _panel_id_for_axis(ax, ax_index_map: dict[int, int]) -> str:
    if ax is None:
        return "figure"
    tagged = getattr(ax, "_brainplot_panel_id", None)
    if tagged:
        return str(tagged)
    idx = ax_index_map.get(id(ax))
    return f"panel_{idx}" if idx is not None else "panel"


def _bbox_overflow(bb, fig_box, tol: float = 1.5) -> tuple[list[str], float]:
    edges: list[str] = []
    max_ov = 0.0
    if bb.x0 < fig_box.x0 - tol:
        edges.append("left")
        max_ov = max(max_ov, float(fig_box.x0 - bb.x0))
    if bb.x1 > fig_box.x1 + tol:
        edges.append("right")
        max_ov = max(max_ov, float(bb.x1 - fig_box.x1))
    if bb.y0 < fig_box.y0 - tol:
        edges.append("bottom")
        max_ov = max(max_ov, float(fig_box.y0 - bb.y0))
    if bb.y1 > fig_box.y1 + tol:
        edges.append("top")
        max_ov = max(max_ov, float(bb.y1 - fig_box.y1))
    return edges, round(max_ov, 1)


def _iter_all_axes(fig) -> list:
    """Return all axes on ``fig``, recursively including inset ``child_axes`` (deduplicated)."""
    out: list = []
    seen: set[int] = set()
    queue = list(getattr(fig, "axes", ()))
    while queue:
        ax = queue.pop(0)
        aid = id(ax)
        if aid in seen:
            continue
        seen.add(aid)
        out.append(ax)
        for child in getattr(ax, "child_axes", ()):
            if id(child) not in seen:
                queue.append(child)
    return out


def _inset_axis_ids(fig) -> set[int]:
    """Return axis IDs that are inset axes (child_axes, tagged _brainplot_is_inset, or inset locator)."""
    insets: set[int] = set()
    all_axes = _iter_all_axes(fig)
    for ax in all_axes:
        for child in getattr(ax, "child_axes", ()):
            insets.add(id(child))
        if getattr(ax, "_brainplot_is_inset", False):
            insets.add(id(ax))
        loc = ax.get_axes_locator() if hasattr(ax, "get_axes_locator") else None
        if loc is not None and "inset" in type(loc).__name__.lower():
            insets.add(id(ax))
    return insets


def _axes_are_twinned(ax_a, ax_b) -> bool:
    """Return True if two axes are twinx/twiny siblings sharing the same frame."""
    tw = getattr(ax_a, "_twinned_axes", None)
    if tw is not None:
        try:
            if tw.joined(ax_a, ax_b):
                return True
        except Exception:
            pass
    return False


def _visible_texts(fig):
    out = [(t, None, "figure_text") for t in fig.texts]
    for ax in _iter_all_axes(fig):
        if not ax.get_visible():
            continue
        for item in (ax.title, getattr(ax, "_left_title", None), getattr(ax, "_right_title", None)):
            out.append((item, ax, "title"))
        for item in ax.texts:
            out.append((item, ax, "annotation"))
        for axis, lbl_role, tick_role in (
            (ax.xaxis, "xlabel", "xtick"),
            (ax.yaxis, "ylabel", "ytick"),
        ):
            if axis.get_visible():
                out.append((axis.label, ax, lbl_role))
                lo, hi = sorted(axis.get_view_interval())
                span = max(hi - lo, 1e-12)
                for tick in axis.get_major_ticks():
                    loc = tick.get_loc()
                    if tick.label1.get_visible() and lo - 1e-6 * span <= loc <= hi + 1e-6 * span:
                        out.append((tick.label1, ax, tick_role))
                    if tick.label2.get_visible() and lo - 1e-6 * span <= loc <= hi + 1e-6 * span:
                        out.append((tick.label2, ax, tick_role))
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            out.extend((lt, ax, "legend") for lt in leg.get_texts())
    for leg in getattr(fig, "legends", []):
        if leg.get_visible():
            out.extend((lt, None, "legend") for lt in leg.get_texts())
    seen = set()
    uniq = []
    for t, owner, role in out:
        if t is None or id(t) in seen:
            continue
        seen.add(id(t))
        if t.get_visible() and (t.get_text() or "").strip():
            uniq.append((t, owner, role))
    return uniq


def _blend_rgb(
    fg_rgba: tuple[float, float, float, float], bg_rgb: tuple[float, float, float]
) -> tuple[float, float, float]:
    a = float(max(0.0, min(1.0, fg_rgba[3])))
    return (
        a * fg_rgba[0] + (1.0 - a) * bg_rgb[0],
        a * fg_rgba[1] + (1.0 - a) * bg_rgb[1],
        a * fg_rgba[2] + (1.0 - a) * bg_rgb[2],
    )


def _canvas_base_rgb(fig, spec: dict) -> tuple[float, float, float]:
    fig_fc = mcolors.to_rgba(fig.get_facecolor())
    if fig_fc[3] < 0.05:
        is_dark = bool(getattr(fig, "_brainplot_ppt_dark_slide", False) or spec.get("dark_slide", False))
        return mcolors.to_rgb("#0F172A" if is_dark else "#FFFFFF")
    return _blend_rgb(fig_fc, (1.0, 1.0, 1.0))


def _effective_text_bg_hex(
    fig, owner, text_artist, text_bb, renderer, spec: dict, rgba_buf: np.ndarray | None = None
) -> str:
    bg_rgb = _canvas_base_rgb(fig, spec)
    bbox_patch = text_artist.get_bbox_patch()
    if bbox_patch is not None and bbox_patch.get_visible():
        bp_fc = mcolors.to_rgba(bbox_patch.get_facecolor())
        if bp_fc[3] > 0.01:
            return mcolors.to_hex(_blend_rgb(bp_fc, bg_rgb))

    if rgba_buf is not None and rgba_buf.ndim == 3 and rgba_buf.shape[0] > 2 and rgba_buf.shape[1] > 2:
        h_px, w_px = rgba_buf.shape[:2]
        x0 = max(0, min(w_px - 1, int(np.floor(text_bb.x0)) - 1))
        x1 = max(0, min(w_px - 1, int(np.ceil(text_bb.x1)) + 1))
        y_top = max(0, min(h_px - 1, h_px - 1 - int(np.ceil(text_bb.y1)) - 1))
        y_bot = max(0, min(h_px - 1, h_px - 1 - int(np.floor(text_bb.y0)) + 1))
        xs = np.linspace(x0, x1, num=min(12, max(2, x1 - x0 + 1)), dtype=int)
        ys = np.linspace(min(y_top, y_bot), max(y_top, y_bot), num=min(8, max(2, abs(y_bot - y_top) + 1)), dtype=int)
        samples = np.concatenate(
            [
                rgba_buf[y_top, xs, :],
                rgba_buf[y_bot, xs, :],
                rgba_buf[ys, x0, :],
                rgba_buf[ys, x1, :],
            ],
            axis=0,
        )
        med = np.median(samples, axis=0) / 255.0
        if med[3] > 0.05:
            return mcolors.to_hex(_blend_rgb((float(med[0]), float(med[1]), float(med[2]), float(med[3])), bg_rgb))

    cx = 0.5 * (text_bb.x0 + text_bb.x1)
    cy = 0.5 * (text_bb.y0 + text_bb.y1)
    for ax in sorted(_iter_all_axes(fig), key=lambda a: a.get_zorder()):
        if not ax.get_visible() or not ax.patch.get_visible():
            continue
        ax_bb = ax.get_window_extent(renderer=renderer)
        if ax_bb.contains(cx, cy):
            ax_fc = mcolors.to_rgba(ax.get_facecolor())
            if ax_fc[3] > 0.01:
                bg_rgb = _blend_rgb(ax_fc, bg_rgb)
    return mcolors.to_hex(bg_rgb)


def _colorbar_axis_ids(fig) -> set[int]:
    cbar_ids: set[int] = set()
    all_axes = _iter_all_axes(fig)
    for ax in all_axes:
        if ax.get_label() == "<colorbar>" or getattr(ax, "_colorbar", None) is not None:
            cbar_ids.add(id(ax))
        for m in (*ax.collections, *ax.images):
            cb = getattr(m, "colorbar", None)
            if cb is not None and getattr(cb, "ax", None) is not None:
                cbar_ids.add(id(cb.ax))
    return cbar_ids


def _axis_scalar_mappables(ax) -> list:
    """Return all visible scalar-mapped artists (QuadMesh, ContourSet, 2D AxesImage) on ``ax``."""
    mappables: list = []
    for coll in ax.collections:
        if not coll.get_visible():
            continue
        if isinstance(coll, (mcollections.QuadMesh, mcontour.ContourSet)):
            mappables.append(coll)
    for im in ax.images:
        if not im.get_visible():
            continue
        arr = im.get_array()
        # Exclude 3D RGB/RGBA raster images (e.g. 3D brain screenshots) that are not scalar-mapped
        if arr is not None and getattr(arr, "ndim", 0) == 2:
            mappables.append(im)
    return mappables


def _axis_has_scalar_mappable(ax) -> bool:
    return bool(_axis_scalar_mappables(ax))


def _mappable_scale_sig(m) -> tuple[str, float, float] | None:
    """Return ``(cmap_name, vmin, vmax)`` for a scalar mappable, or ``None`` if unavailable."""
    try:
        cmap = m.get_cmap()
        cmap_name = re.sub(
            r"_\d{1,3}$", "", str(getattr(cmap, "name", cmap))
        )  # "RdBu_r_10", "brainplot_diverging_256": the same map in steps
        vmin, vmax = m.get_clim()
        if vmin is None or vmax is None:
            return None
        fv0, fv1 = float(vmin), float(vmax)
        if not (np.isfinite(fv0) and np.isfinite(fv1)):
            return None
        return (cmap_name, fv0, fv1)
    except Exception:
        return None


def _scale_sigs_match(sig_a: tuple[str, float, float] | None, sig_b: tuple[str, float, float] | None) -> bool:
    if sig_a is None or sig_b is None:
        return False
    if sig_a[0] != sig_b[0]:
        return False
    span = max(abs(sig_a[2] - sig_a[1]), abs(sig_b[2] - sig_b[1]), 1.0)
    tol = 1e-4 * span
    return abs(sig_a[1] - sig_b[1]) <= tol and abs(sig_a[2] - sig_b[2]) <= tol


def _is_empty_container_axis(ax) -> bool:
    """Return True for frame-off placeholder/host axes (e.g. Nilearn GridSpec containers) with no plotted data."""
    if getattr(ax, "axison", True):
        return False
    if ax.lines or ax.collections or ax.patches or ax.tables:
        return False
    if not ax.images:
        return True
    # Nilearn plot_stat_map draws a solid-color backdrop AxesImage on its host container axis.
    if len(ax.images) == 1:
        try:
            arr = np.asarray(ax.images[0].get_array())
            if arr.size == 0:
                return True
            if arr.ndim == 3 and arr.shape[-1] in (3, 4):
                flat = arr.reshape(-1, arr.shape[-1])
                return bool(np.allclose(flat, flat[0]))
            finite = arr[np.isfinite(arr)] if np.issubdtype(arr.dtype, np.floating) else arr.ravel()
            if finite.size == 0 or float(np.min(finite)) == float(np.max(finite)):
                return True
        except Exception:
            return False
    return False


def _bbox_overlaps_axis(pos_a, pos_b, pad: float = 0.01) -> bool:
    """Return True if two figure-coordinate Bboxes overlap (within ``pad``)."""
    return (
        min(float(pos_a.x1), float(pos_b.x1)) - max(float(pos_a.x0), float(pos_b.x0)) > -pad
        and min(float(pos_a.y1), float(pos_b.y1)) - max(float(pos_a.y0), float(pos_b.y0)) > -pad
    )


def _axis_has_covering_colorbar(ax, all_axes: list, cbar_ids: set[int]) -> bool:
    """Return True if scalar-mapped axis ``ax`` has its own or a matching shared colorbar."""
    mappables = _axis_scalar_mappables(ax)
    if not mappables:
        return True

    # 1. Direct colorbar attached to any scalar mappable on this axis
    for m in mappables:
        cb = getattr(m, "colorbar", None)
        if cb is not None and getattr(cb, "ax", None) is not None and cb.ax.get_visible():
            return True

    # 2. Multi-axes colorbar explicitly referencing this axis as a parent (e.g. fig.colorbar(im, ax=[ax0, ax1]))
    for cb_ax in all_axes:
        if id(cb_ax) not in cbar_ids or not cb_ax.get_visible():
            continue
        info = getattr(cb_ax, "_colorbar_info", None)
        if isinstance(info, dict):
            parents = info.get("parents") or ()
            if any(p is ax for p in parents):
                return True

    # 3. Shared colorbar on a sibling panel or standalone cax with matching (cmap, vmin, vmax) scale
    ax_sigs = [_mappable_scale_sig(m) for m in mappables]
    attached_cbar_ids: set[int] = set()
    for other in all_axes:
        if other is ax or not other.get_visible() or id(other) in cbar_ids:
            continue
        for om in _axis_scalar_mappables(other):
            cb = getattr(om, "colorbar", None)
            if cb is None or getattr(cb, "ax", None) is None or not cb.ax.get_visible():
                continue
            attached_cbar_ids.add(id(cb.ax))
            osig = _mappable_scale_sig(om)
            if any(_scale_sigs_match(asig, osig) for asig in ax_sigs):
                return True

    # 3b. Standalone ScalarMappable colorbar on a cax (e.g. fig.colorbar(ScalarMappable(...), cax=cax))
    #     whose mappable is not attached to any axis and whose _colorbar_info is None
    for cb_ax in all_axes:
        if id(cb_ax) not in cbar_ids or not cb_ax.get_visible():
            continue
        if getattr(cb_ax, "_colorbar_info", None) is not None:
            continue
        cb = getattr(cb_ax, "_colorbar", None)
        cb_mappable = getattr(cb, "mappable", None) if cb is not None else None
        if cb_mappable is not None:
            csig = _mappable_scale_sig(cb_mappable)
            if any(_scale_sigs_match(asig, csig) for asig in ax_sigs):
                return True

    # 4. Standalone ColorbarBase axis (e.g. Nilearn plot_stat_map/plot_glass_brain) sharing a container host
    #    with ``ax`` and not already bound to another axis's mappable
    container_hosts = [
        h for h in all_axes if h is not ax and h.get_visible() and id(h) not in cbar_ids and _is_empty_container_axis(h)
    ]
    if container_hosts:
        ax_pos = ax.get_position()
        matching_hosts = [h for h in container_hosts if _bbox_overlaps_axis(h.get_position(), ax_pos)]
        if matching_hosts:
            for cb_ax in all_axes:
                if (
                    id(cb_ax) not in cbar_ids
                    or not cb_ax.get_visible()
                    or id(cb_ax) in attached_cbar_ids
                    or getattr(cb_ax, "_colorbar_info", None) is not None
                ):
                    continue
                cb_pos = cb_ax.get_position()
                if any(_bbox_overlaps_axis(h.get_position(), cb_pos) for h in matching_hosts):
                    return True

    return False


def _is_reference_transform(artist, ax) -> bool:
    """Return True if artist uses an axis-span/axes-fraction transform (e.g. axvline/axhline/axvspan)."""
    x_tr = ax.get_xaxis_transform()
    y_tr = ax.get_yaxis_transform()
    ax_tr = ax.transAxes
    transforms = [artist.get_transform()]
    if hasattr(artist, "get_data_transform"):
        transforms.append(artist.get_data_transform())
    for tr in transforms:
        if tr is None or tr is ax.transData:
            continue
        if tr == x_tr or tr == y_tr or tr == ax_tr:
            return True
    return False


def _line_intersects_viewport(
    xy: np.ndarray,
    fin_mask: np.ndarray,
    xlo: float,
    xhi: float,
    ylo: float,
    yhi: float,
    *,
    has_line_stroke: bool,
    has_visible_marker: bool,
) -> bool:
    """Return True if any finite marker or adjacent finite line segment intersects the padded axes viewport."""
    xpad = max(1e-9, 0.02 * abs(xhi - xlo))
    ypad = max(1e-9, 0.02 * abs(yhi - ylo))
    rx0, rx1 = xlo - xpad, xhi + xpad
    ry0, ry1 = ylo - ypad, yhi + ypad

    fx = xy[fin_mask, 0]
    fy = xy[fin_mask, 1]
    if fx.size == 0:
        return False
    # Quick bounding-box rejection
    if float(fx.max()) < rx0 or float(fx.min()) > rx1 or float(fy.max()) < ry0 or float(fy.min()) > ry1:
        return False

    in_box = (fx >= rx0) & (fx <= rx1) & (fy >= ry0) & (fy <= ry1)
    if has_visible_marker and bool(in_box.any()):
        return True
    if not has_line_stroke:
        return False

    if xy.shape[0] < 2:
        return False
    seg_mask = fin_mask[:-1] & fin_mask[1:]
    if not bool(seg_mask.any()):
        return False

    p0 = xy[:-1][seg_mask]
    p1 = xy[1:][seg_mask]
    x0, y0 = p0[:, 0], p0[:, 1]
    x1, y1 = p1[:, 0], p1[:, 1]

    # Fast accept if either endpoint of any finite segment lies inside the viewport
    p0_in = (x0 >= rx0) & (x0 <= rx1) & (y0 >= ry0) & (y0 <= ry1)
    p1_in = (x1 >= rx0) & (x1 <= rx1) & (y1 >= ry0) & (y1 <= ry1)
    if bool((p0_in | p1_in).any()):
        return True

    # Vectorized Liang-Barsky / slab intersection for segments crossing the viewport
    dx = x1 - x0
    dy = y1 - y0
    tmin = np.zeros(x0.shape, dtype=float)
    tmax = np.ones(x0.shape, dtype=float)
    valid = np.ones(x0.shape, dtype=bool)

    dx_zero = dx == 0.0
    valid &= (~dx_zero) | ((x0 >= rx0) & (x0 <= rx1))
    safe_dx = np.where(dx_zero, 1.0, dx)
    tx1 = (rx0 - x0) / safe_dx
    tx2 = (rx1 - x0) / safe_dx
    tmin = np.where(dx_zero, tmin, np.maximum(tmin, np.minimum(tx1, tx2)))
    tmax = np.where(dx_zero, tmax, np.minimum(tmax, np.maximum(tx1, tx2)))

    dy_zero = dy == 0.0
    valid &= (~dy_zero) | ((y0 >= ry0) & (y0 <= ry1))
    safe_dy = np.where(dy_zero, 1.0, dy)
    ty1 = (ry0 - y0) / safe_dy
    ty2 = (ry1 - y0) / safe_dy
    tmin = np.where(dy_zero, tmin, np.maximum(tmin, np.minimum(ty1, ty2)))
    tmax = np.where(dy_zero, tmax, np.minimum(tmax, np.maximum(ty1, ty2)))

    return bool(np.any(valid & (tmin <= tmax)))


def _image_has_visible_content(im, ax_bg: tuple[float, float, float], eff_alpha: float) -> bool:
    """Return True if an AxesImage has finite pixels that visually differ from ``ax_bg``."""
    arr = im.get_array()
    if not _array_has_finite_values(arr):
        return False

    def _chunk_visible(sub_arr) -> bool:
        rgba = np.asarray(im.to_rgba(sub_arr, bytes=False), dtype=float)
        if rgba.ndim < 2 or rgba.shape[-1] < 4:
            return True
        flat = rgba.reshape(-1, rgba.shape[-1])
        fin = np.isfinite(flat[:, :4]).all(axis=1)
        if not bool(fin.any()):
            return False
        flat = flat[fin]
        ea = flat[:, 3] * float(eff_alpha)
        vis = ea > 0.01
        if not bool(vis.any()):
            return False
        flat = flat[vis]
        ea = ea[vis, None]
        bg = np.asarray(ax_bg, dtype=float)[None, :]
        blended = flat[:, :3] * ea + bg * (1.0 - ea)
        return bool(np.any(np.max(np.abs(blended - bg), axis=1) >= 0.02))

    try:
        arr_view = arr
        if hasattr(arr_view, "ndim") and arr_view.ndim >= 2 and (arr_view.shape[0] > 128 or arr_view.shape[1] > 128):
            sy = max(1, arr_view.shape[0] // 64)
            sx = max(1, arr_view.shape[1] // 64)
            if _chunk_visible(arr_view[::sy, ::sx]):
                return True
        return _chunk_visible(arr_view)
    except (TypeError, ValueError, RuntimeError):
        return True


def _iter_visible_reference_artists(axes) -> list:
    """Collect visible reference-transform artists (axvline/axhline/axvspan/etc.) across ``axes``."""
    refs: list = []
    seen: set[int] = set()
    for ax in axes:
        for group in (ax.lines, ax.collections, ax.patches, getattr(ax, "artists", ())):
            for artist in group:
                if artist is ax.patch:
                    continue
                if artist.get_visible() and _is_reference_transform(artist, ax):
                    aid = id(artist)
                    if aid not in seen:
                        seen.add(aid)
                        refs.append(artist)
    return refs


def _artist_effective_alpha(artist) -> float:
    """Return effective opacity of a Matplotlib artist (0.0 if invisible or alpha <= 0.01)."""
    if not artist.get_visible():
        return 0.0
    a = artist.get_alpha()
    if a is not None:
        try:
            a_val = float(a)
        except (TypeError, ValueError):
            a_val = 1.0
        if not np.isfinite(a_val) or a_val <= 0.01:
            return 0.0
        return a_val
    return 1.0


def _array_has_finite_values(arr) -> bool:
    """Return True if array/masked-array contains at least one finite unmasked value."""
    if arr is None:
        return False
    if np.ma.isMaskedArray(arr):
        vals = np.asarray(arr.compressed())
    else:
        vals = np.asarray(arr)
    if vals.size == 0:
        return False
    if np.issubdtype(vals.dtype, np.floating) or np.issubdtype(vals.dtype, np.complexfloating):
        return bool(np.isfinite(vals).any())
    return True


def _axis_bg_rgb(ax, fig_bg_rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    """Return effective RGB background color of an axis."""
    if not ax.patch.get_visible():
        return fig_bg_rgb
    try:
        ax_fc = mcolors.to_rgba(ax.get_facecolor())
    except (TypeError, ValueError):
        return fig_bg_rgb
    if ax_fc[3] <= 0.01:
        return fig_bg_rgb
    return _blend_rgb(ax_fc, fig_bg_rgb)


def _axis_interior_slice_bounds(
    ax_bb,
    h_px: int,
    w_px: int,
    probe_dpi: float,
) -> tuple[int, int, int, int] | None:
    """Compute inset pixel slice ``(y_top, y_bot, x0, x1)`` for an axis interior, or None if too small."""
    base_pad = max(3, int(np.ceil(5.0 * float(probe_dpi) / 72.0)))
    min_dim = min(float(ax_bb.width), float(ax_bb.height))
    spine_pad = max(3, min(base_pad, int(0.18 * min_dim))) if min_dim > 0.0 else base_pad
    x0 = max(0, min(w_px, int(np.ceil(ax_bb.x0)) + spine_pad))
    x1 = max(0, min(w_px, int(np.floor(ax_bb.x1)) - spine_pad))
    y_top = max(0, min(h_px, h_px - int(np.floor(ax_bb.y1)) + spine_pad))
    y_bot = max(0, min(h_px, h_px - int(np.ceil(ax_bb.y0)) - spine_pad))
    if (x1 - x0) < 8 or (y_bot - y_top) < 8:
        return None
    return y_top, y_bot, x0, x1


def _rgba_interior_is_uniform(
    rgba_buf: np.ndarray | None,
    ax_bb,
    probe_dpi: float,
) -> bool:
    """Return True if the inset interior of ``ax_bb`` in ``rgba_buf`` has constant pixel values."""
    if rgba_buf is None or rgba_buf.ndim != 3 or rgba_buf.shape[0] <= 10 or rgba_buf.shape[1] <= 10:
        return False
    h_px, w_px = rgba_buf.shape[:2]
    bounds = _axis_interior_slice_bounds(ax_bb, h_px, w_px, probe_dpi)
    if bounds is None:
        return False
    y_top, y_bot, x0, x1 = bounds
    interior = rgba_buf[y_top:y_bot, x0:x1, :]
    if interior.size == 0:
        return False
    # Fast strided pre-check; only scan full interior if strided slice is constant
    strided = interior[::4, ::4, :]
    return bool(np.all(strided == strided[0, 0])) and bool(np.all(interior == interior[0, 0]))


def _iter_axis_visible_data_artists(ax) -> list:
    """Return visible non-reference data artists on ``ax`` sorted by ``zorder`` (excluding ``ax.patch``)."""
    artists: list = []
    seen: set[int] = set()
    for group in (ax.lines, ax.images, ax.collections, ax.patches, getattr(ax, "artists", ())):
        for artist in group:
            if artist is ax.patch:
                continue
            aid = id(artist)
            if aid in seen or not artist.get_visible():
                continue
            if _is_reference_transform(artist, ax):
                continue
            seen.add(aid)
            artists.append(artist)
    artists.sort(key=lambda a: a.get_zorder())
    return artists


def _probe_axis_data_raster_agg(
    fig,
    ax,
    renderer,
    buf_fn,
    ax_bb,
    fig_bg_rgb: tuple[float, float, float],
    probe_dpi: float,
    *,
    restore_canvas: bool,
) -> bool | None:
    """Probe a single axis interior on an Agg canvas by drawing only its data artists.

    Returns ``True`` if the axis interior is uniform (blank), ``False`` if non-uniform
    (visible data rendered), or ``None`` if the canvas cannot be probed in-place and the
    caller should fall back to hide-and-redraw.
    """
    live_buf = np.asarray(buf_fn())
    if live_buf.ndim != 3 or live_buf.shape[0] <= 10 or live_buf.shape[1] <= 10:
        return False
    if not live_buf.flags.writeable:
        return None
    h_px, w_px = live_buf.shape[:2]
    bounds = _axis_interior_slice_bounds(ax_bb, h_px, w_px, probe_dpi)
    if bounds is None:
        return False

    data_artists = _iter_axis_visible_data_artists(ax)
    saved_region = None
    if restore_canvas:
        has_unclipped = any(not a.get_clip_on() for a in data_artists)
        if has_unclipped:
            save_bb = mtransforms.Bbox.from_extents(0.0, 0.0, float(w_px), float(h_px))
        else:
            save_bb = mtransforms.Bbox.from_extents(
                max(0.0, float(np.floor(ax_bb.x0)) - 2.0),
                max(0.0, float(np.floor(ax_bb.y0)) - 2.0),
                min(float(w_px), float(np.ceil(ax_bb.x1)) + 2.0),
                min(float(h_px), float(np.ceil(ax_bb.y1)) + 2.0),
            )
        saved_region = fig.canvas.copy_from_bbox(save_bb)

    clear_rgba = np.array(
        [
            int(round(max(0.0, min(1.0, fig_bg_rgb[0])) * 255.0)),
            int(round(max(0.0, min(1.0, fig_bg_rgb[1])) * 255.0)),
            int(round(max(0.0, min(1.0, fig_bg_rgb[2])) * 255.0)),
            255,
        ],
        dtype=np.uint8,
    )
    bx0 = max(0, min(w_px, int(np.floor(ax_bb.x0))))
    bx1 = max(0, min(w_px, int(np.ceil(ax_bb.x1))))
    by_top = max(0, min(h_px, h_px - int(np.ceil(ax_bb.y1))))
    by_bot = max(0, min(h_px, h_px - int(np.floor(ax_bb.y0))))

    try:
        live_buf[by_top:by_bot, bx0:bx1, :] = clear_rgba
        if ax.patch.get_visible():
            ax.patch.draw(renderer)
        for artist in data_artists:
            artist.draw(renderer)
        probed_buf = np.asarray(buf_fn())
        return _rgba_interior_is_uniform(probed_buf, ax_bb, probe_dpi)
    finally:
        if saved_region is not None:
            fig.canvas.restore_region(saved_region)


def _inspect_axis_data_content(
    ax,
    renderer,
    rgba_buf: np.ndarray | None,
    *,
    fig_bg_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    probe_dpi: float = 100.0,
    check_raster: bool = True,
) -> tuple[bool, int, int, str | None]:
    """Inspect a visible non-colorbar axis for plotted finite data and visible rendered content.

    Returns ``(is_data_panel, total_data_artists, finite_data_artists, failure_reason)``.
    """
    if getattr(ax, "_brainplot_topo_scale", False):
        return False, 0, 0, None

    total_artists = 0
    finite_artists = 0

    try:
        xlo, xhi = sorted(float(v) for v in ax.get_xlim())
        ylo, yhi = sorted(float(v) for v in ax.get_ylim())
        has_valid_limits = np.isfinite(xlo) and np.isfinite(xhi) and np.isfinite(ylo) and np.isfinite(yhi)
    except (TypeError, ValueError):
        xlo = xhi = ylo = yhi = 0.0
        has_valid_limits = False

    try:
        ax_bb = ax.get_window_extent(renderer=renderer) if renderer is not None else None
    except Exception:
        ax_bb = None

    ax_bg = _axis_bg_rgb(ax, fig_bg_rgb)

    def _color_rows_visible_against_bg(color_rows: list, *, mult_alpha: float = 1.0) -> bool:
        for row in color_rows:
            try:
                crgba = mcolors.to_rgba(row)
            except (TypeError, ValueError):
                return True
            ea = crgba[3] * mult_alpha
            if ea <= 0.01:
                continue
            blended = _blend_rgb((crgba[0], crgba[1], crgba[2], ea), ax_bg)
            if max(abs(c - b) for c, b in zip(blended, ax_bg)) >= 0.02:
                return True
        return False

    def _poly_has_visible_color(poly_coll) -> bool:
        if poly_coll.get_array() is not None:
            return True
        color_rows: list = []
        fc_arr = poly_coll.get_facecolor()
        if fc_arr is not None and len(fc_arr) > 0:
            color_rows.extend(fc_arr)
        lw_arr = poly_coll.get_linewidth()
        has_edge_lw = True
        if lw_arr is not None:
            try:
                lw_np = np.asarray(lw_arr, dtype=float)
                has_edge_lw = bool(lw_np.size == 0 or np.any(lw_np > 0.0))
            except (TypeError, ValueError):
                has_edge_lw = True
        if has_edge_lw:
            ec_arr = poly_coll.get_edgecolor()
            if ec_arr is not None and len(ec_arr) > 0:
                color_rows.extend(ec_arr)
        if not color_rows:
            return False
        return _color_rows_visible_against_bg(color_rows, mult_alpha=1.0)

    def _collection_has_in_view_path(coll) -> bool:
        paths = coll.get_paths()
        if not paths:
            return False
        check_data_limits = has_valid_limits and coll.get_transform() == ax.transData
        xpad = max(1e-9, 0.02 * abs(xhi - xlo))
        ypad = max(1e-9, 0.02 * abs(yhi - ylo))
        for p in paths:
            try:
                verts = np.asarray(p.vertices, dtype=float)
            except (TypeError, ValueError):
                continue
            if verts.ndim != 2 or verts.shape[0] < 2 or verts.shape[1] < 2:
                continue
            fin_mask = np.isfinite(verts[:, 0]) & np.isfinite(verts[:, 1])
            if not fin_mask.any():
                continue
            if check_data_limits:
                fx = verts[fin_mask, 0]
                fy = verts[fin_mask, 1]
                if float(fx.max()) < xlo - xpad or float(fx.min()) > xhi + xpad:
                    continue
                if float(fy.max()) < ylo - ypad or float(fy.min()) > yhi + ypad:
                    continue
            return True
        return False

    def _collection_has_visible_color(coll) -> bool:
        if coll.get_array() is not None:
            return True
        lw_arr = coll.get_linewidth()
        has_edge_lw = True
        if lw_arr is not None:
            try:
                lw_np = np.asarray(lw_arr, dtype=float)
                has_edge_lw = bool(lw_np.size == 0 or np.any(lw_np > 0.0))
            except (TypeError, ValueError):
                has_edge_lw = True
        if isinstance(coll, mcollections.LineCollection):
            if not has_edge_lw:
                return False
            colors = coll.get_colors()
            if colors is None or len(colors) == 0:
                colors = coll.get_edgecolor()
            if colors is None or len(colors) == 0:
                return False
            return _color_rows_visible_against_bg(list(colors), mult_alpha=1.0)
        color_rows: list = []
        fc_arr = coll.get_facecolor()
        if fc_arr is not None and len(fc_arr) > 0:
            color_rows.extend(fc_arr)
        if has_edge_lw:
            ec_arr = coll.get_edgecolor()
            if ec_arr is not None and len(ec_arr) > 0:
                color_rows.extend(ec_arr)
        if not color_rows and hasattr(coll, "get_colors"):
            c_arr = coll.get_colors()
            if c_arr is not None and len(c_arr) > 0:
                color_rows.extend(c_arr)
        if not color_rows:
            return False
        return _color_rows_visible_against_bg(color_rows, mult_alpha=1.0)

    has_image_backdrop = bool(
        any(
            im.get_visible()
            and _artist_effective_alpha(im) > 0.01
            and _image_has_visible_content(im, ax_bg, _artist_effective_alpha(im))
            for im in ax.images
        )
        or any(
            c.get_visible()
            and _artist_effective_alpha(c) > 0.01
            and isinstance(c, (mcollections.QuadMesh, mcontour.ContourSet))
            for c in ax.collections
        )
    )
    has_backdrop_fill = bool(
        has_image_backdrop
        or any(
            c.get_visible()
            and not _is_reference_transform(c, ax)
            and _artist_effective_alpha(c) > 0.01
            and isinstance(c, mcollections.PolyCollection)
            and _poly_has_visible_color(c)
            and _collection_has_in_view_path(c)
            for c in ax.collections
        )
    )

    for line in ax.lines:
        if not line.get_visible() or _is_reference_transform(line, ax):
            continue
        total_artists += 1
        eff_alpha = _artist_effective_alpha(line)
        if eff_alpha <= 0.01:
            continue
        ls = str(line.get_linestyle() or "None")
        marker = str(line.get_marker() or "None")
        try:
            lw = float(line.get_linewidth())
        except (TypeError, ValueError):
            lw = 1.0
        try:
            ms = float(line.get_markersize())
        except (TypeError, ValueError):
            ms = 1.0
        has_line_stroke = ls not in ("None", "none", "", " ") and np.isfinite(lw) and lw > 0.0
        has_visible_marker = marker not in ("None", "none", "", " ") and np.isfinite(ms) and ms > 0.0
        if not has_line_stroke and not has_visible_marker:
            continue
        try:
            xy = np.asarray(line.get_xydata(), dtype=float)
        except (TypeError, ValueError):
            xy = np.empty((0, 2), dtype=float)
        if xy.ndim == 2 and xy.shape[0] > 0 and xy.shape[1] >= 2:
            fin_mask = np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])
            n_fin = int(fin_mask.sum())
            if n_fin >= 2 or (n_fin == 1 and has_visible_marker):
                # Verify actual finite line segments/markers intersect axis view limits
                if has_valid_limits and line.get_transform() == ax.transData:
                    if not _line_intersects_viewport(
                        xy,
                        fin_mask,
                        xlo,
                        xhi,
                        ylo,
                        yhi,
                        has_line_stroke=has_line_stroke,
                        has_visible_marker=has_visible_marker,
                    ):
                        continue
                # Reject lines painted identically to the axis background (white-on-white)
                if not has_backdrop_fill:
                    try:
                        lrgba = mcolors.to_rgba(line.get_color())
                        blended = _blend_rgb((lrgba[0], lrgba[1], lrgba[2], lrgba[3] * eff_alpha), ax_bg)
                        if max(abs(c - b) for c, b in zip(blended, ax_bg)) < 0.02:
                            continue
                    except (TypeError, ValueError):
                        pass
                finite_artists += 1

    for im in ax.images:
        if not im.get_visible():
            continue
        total_artists += 1
        eff_im_alpha = _artist_effective_alpha(im)
        if eff_im_alpha <= 0.01:
            continue
        if _image_has_visible_content(im, ax_bg, eff_im_alpha):
            finite_artists += 1

    for coll in ax.collections:
        if not coll.get_visible() or _is_reference_transform(coll, ax):
            continue
        total_artists += 1
        if _artist_effective_alpha(coll) <= 0.01:
            continue
        arr = coll.get_array()
        if arr is not None and not _array_has_finite_values(arr):
            continue
        if isinstance(coll, mcollections.PathCollection):
            sizes = coll.get_sizes()
            if sizes is not None:
                try:
                    sizes_np = np.asarray(sizes, dtype=float)
                    if sizes_np.size > 0 and not np.any(np.isfinite(sizes_np) & (sizes_np > 0.0)):
                        continue
                except (TypeError, ValueError):
                    pass
            try:
                offsets = np.asarray(coll.get_offsets(), dtype=float)
            except (TypeError, ValueError):
                offsets = np.empty((0, 2), dtype=float)
            is_data_path_coll = (
                coll.get_transform() == ax.transData
                and coll.get_offset_transform() != ax.transData
                and len(coll.get_paths()) > 0
                and (offsets.size == 0 or (offsets.shape == (1, 2) and np.allclose(offsets, 0.0)))
            )
            if not is_data_path_coll:
                if offsets.ndim == 2 and offsets.shape[0] > 0 and offsets.shape[1] >= 2:
                    fin_mask = np.isfinite(offsets[:, 0]) & np.isfinite(offsets[:, 1])
                    if fin_mask.any():
                        if has_valid_limits and (
                            coll.get_offset_transform() == ax.transData or coll.get_transform() == ax.transData
                        ):
                            ox = offsets[fin_mask, 0]
                            oy = offsets[fin_mask, 1]
                            xpad = max(1e-9, 0.05 * abs(xhi - xlo))
                            ypad = max(1e-9, 0.05 * abs(yhi - ylo))
                            in_view = (ox >= xlo - xpad) & (ox <= xhi + xpad) & (oy >= ylo - ypad) & (oy <= yhi + ypad)
                            if not in_view.any():
                                continue
                        if not has_backdrop_fill and arr is None:
                            fc_arr = coll.get_facecolor()
                            lw_arr = coll.get_linewidth()
                            has_edge_lw = True
                            if lw_arr is not None:
                                try:
                                    lw_np = np.asarray(lw_arr, dtype=float)
                                    has_edge_lw = bool(lw_np.size == 0 or np.any(np.isfinite(lw_np) & (lw_np > 0.0)))
                                except (TypeError, ValueError):
                                    has_edge_lw = True
                            color_rows: list = []
                            if fc_arr is not None and len(fc_arr) > 0:
                                color_rows.extend(fc_arr)
                            if has_edge_lw:
                                ec_arr = coll.get_edgecolor()
                                if ec_arr is not None and len(ec_arr) > 0:
                                    color_rows.extend(ec_arr)
                            if not color_rows or not _color_rows_visible_against_bg(color_rows, mult_alpha=1.0):
                                continue
                        finite_artists += 1
                continue
        if isinstance(coll, mcollections.QuadMesh):
            if arr is not None and _array_has_finite_values(arr):
                finite_artists += 1
            continue
        if _collection_has_in_view_path(coll):
            if isinstance(coll, mcollections.PolyCollection):
                if not has_image_backdrop and not _poly_has_visible_color(coll):
                    continue
            elif not has_backdrop_fill and not _collection_has_visible_color(coll):
                continue
            finite_artists += 1

    for patch in ax.patches:
        if patch is ax.patch or not patch.get_visible() or _is_reference_transform(patch, ax):
            continue
        total_artists += 1
        if _artist_effective_alpha(patch) <= 0.01:
            continue
        if not has_image_backdrop:
            patch_colors: list = []
            if getattr(patch, "get_fill", lambda: True)():
                patch_colors.append(patch.get_facecolor())
            try:
                p_lw = float(patch.get_linewidth() or 0.0)
            except (TypeError, ValueError):
                p_lw = 1.0
            if p_lw > 0.0:
                patch_colors.append(patch.get_edgecolor())
            if not patch_colors or not _color_rows_visible_against_bg(patch_colors, mult_alpha=1.0):
                continue
        ext = None
        try:
            ext = patch.get_window_extent(renderer=renderer) if renderer is not None else patch.get_extents()
        except (AttributeError, TypeError, ValueError, RuntimeError):
            ext = None
        if ext is not None:
            try:
                x0, y0, x1, y1 = float(ext.x0), float(ext.y0), float(ext.x1), float(ext.y1)
                w_val, h_val = abs(x1 - x0), abs(y1 - y0)
            except (TypeError, ValueError):
                continue
            if (
                np.isfinite(x0)
                and np.isfinite(y0)
                and np.isfinite(x1)
                and np.isfinite(y1)
                and (w_val > 0.0 or h_val > 0.0)
            ):
                if ax_bb is None or ext.overlaps(ax_bb):
                    finite_artists += 1
            continue
        try:
            verts = np.asarray(patch.get_path().vertices, dtype=float)
        except (AttributeError, TypeError, ValueError):
            continue
        if verts.ndim == 2 and verts.shape[0] >= 2 and np.isfinite(verts).all():
            finite_artists += 1

    is_data_panel = bool(ax.axison or getattr(ax, "_brainplot_is_topomap", False) or total_artists > 0)
    if not is_data_panel:
        return False, total_artists, finite_artists, None

    if finite_artists == 0:
        reason = "no_data_artists" if total_artists == 0 else "all_non_finite_or_invisible_artists"
        return True, total_artists, finite_artists, reason

    # Raster interior check: catch invisible (e.g. white-on-white), out-of-range, or constant-fill renders.
    # Scale border inset with probe DPI so thick spines at high DPI never fool blank detection.
    if check_raster and rgba_buf is not None:
        bb = ax_bb if ax_bb is not None else ax.get_window_extent(renderer=renderer)
        if _rgba_interior_is_uniform(rgba_buf, bb, probe_dpi):
            return True, total_artists, finite_artists, "zero_visual_content_in_axes"

    return True, total_artists, finite_artists, None


def _visible_legend_texts(leg) -> list[str]:
    if leg is None or not leg.get_visible():
        return []
    return [t.get_text().strip() for t in leg.get_texts() if t.get_visible() and (t.get_text() or "").strip()]


def _normalize_legend_label(text: str) -> str:
    return " ".join(text.replace("/", ", ").lower().split())  # "Face/Intact" is written "Face, Intact"


def _legend_entry_matches_required(req_norm: str, leg_norm: str) -> bool:
    """Return True if a single legend entry legitimately covers ``req_norm`` (exact or parenthetical suffix)."""
    if leg_norm == req_norm:
        return True
    if leg_norm.startswith(req_norm + " (") or leg_norm.startswith(req_norm + " ["):
        return True
    return False


def _legend_covers_labels(required_labels: list[str], legend_labels: set[str]) -> bool:
    """Return True iff every required label is covered by a distinct visible legend entry."""
    reqs = [_normalize_legend_label(req) for req in required_labels if _normalize_legend_label(req)]
    if not reqs or not legend_labels:
        return False
    norm_leg = [_normalize_legend_label(s) for s in legend_labels if _normalize_legend_label(s)]
    if len(norm_leg) < len(reqs):
        return False
    used: set[int] = set()
    # First pass: exact matches so short labels don't steal longer entries
    unmatched: list[str] = []
    for r in reqs:
        matched_idx = None
        for idx, lg in enumerate(norm_leg):
            if idx not in used and lg == r:
                matched_idx = idx
                break
        if matched_idx is not None:
            used.add(matched_idx)
        else:
            unmatched.append(r)
    # Second pass: parenthetical/bracketed suffix matches (e.g. "Left (n=12)" covering "Left")
    for r in unmatched:
        matched_idx = None
        for idx, lg in enumerate(norm_leg):
            if idx not in used and _legend_entry_matches_required(r, lg):
                matched_idx = idx
                break
        if matched_idx is None:
            return False
        used.add(matched_idx)
    return True


def _slanted_overlap(a, b, renderer, tol: float = 1.5) -> bool:
    """Whether two texts overlap as drawn; the upright boxes around slanted names overlap long before the names do."""
    corners, axes = [], []
    for text in (a, b):
        box, angle = text.get_window_extent(renderer), text.get_rotation()
        text.set_rotation(0)
        flat = text.get_window_extent(renderer)
        text.set_rotation(angle)
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        along, across = np.array([c, s]), np.array([-s, c])
        half = 0.5 * flat.width * along, 0.5 * flat.height * across
        middle = np.array([box.x0 + box.x1, box.y0 + box.y1]) / 2
        corners.append(np.array([middle + i * half[0] + j * half[1] for i in (-1, 1) for j in (-1, 1)]))
        axes += [along, across]
    spans = [(corners[0] @ axis, corners[1] @ axis) for axis in axes]
    return all(min(p.max(), q.max()) - max(p.min(), q.min()) > tol for p, q in spans)


def _distinct_colored_data_curves(ax, bg_hex: str) -> int:
    """Count distinct non-neutral colored multi-point data curves on an axis."""
    if getattr(ax, "_brainplot_is_topomap", False):
        return 0
    bg_rgb = mcolors.to_rgb(bg_hex)
    data_lines = [
        line
        for line in ax.lines
        if line.get_visible()
        and not _is_reference_transform(line, ax)
        and _artist_effective_alpha(line) > 0.01
        and getattr(line, "_brainplot_part", None) != "density"  # half violins are named on the axis
    ]
    if len(data_lines) < 2:
        return 0
    colors: set[str] = set()
    for line in data_lines:
        try:
            xy = np.asarray(line.get_xydata(), dtype=float)
        except (TypeError, ValueError):
            continue
        if xy.ndim != 2 or xy.shape[0] < 3:
            continue
        if int((np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])).sum()) < 3:
            continue
        try:
            rgba = mcolors.to_rgba(line.get_color())
        except (TypeError, ValueError):
            continue
        if rgba[3] < 0.05:
            continue
        rgb = rgba[:3] if rgba[3] >= 0.3 else _blend_rgb(rgba, bg_rgb)
        # Skip near-neutral/grayscale reference traces and background-matching lines
        chroma = max(rgb) - min(rgb)
        hx = mcolors.to_hex(rgb).lower()
        if chroma < 0.08 or hx == bg_hex.lower():
            continue
        colors.add(hx)
    # Multi-channel colored butterfly/spaghetti overlays (e.g. 16-32 channel EEG) are exempt from missing_legend,
    # whereas >12 traces grouped into 2-3 condition colors still require a legend.
    if len(data_lines) > 12 and len(colors) >= 4:
        return 0
    return len(colors)


def _extract_panel_series_palettes(
    fig, cbar_ids: set[int], bg_hex: str, ax_index_map: dict[int, int]
) -> list[tuple[str, list[str], bool]]:
    """Extract per-panel distinct categorical series hex colors and redundant-encoding status."""
    bg_rgb = mcolors.to_rgb(bg_hex)
    panel_palettes: list[tuple[str, list[str], bool]] = []

    for ax in _iter_all_axes(fig):
        if not ax.get_visible() or id(ax) in cbar_ids:
            continue
        seen_hex: list[str] = []
        style_sigs: list[tuple[str, str]] = []

        def _record(color_obj, ls: str = "-", marker: str = "None") -> None:
            if color_obj is None:
                return
            try:
                rgba = mcolors.to_rgba(color_obj)
            except (TypeError, ValueError):
                return
            if rgba[3] < 0.05:
                return
            rgb = rgba[:3] if rgba[3] >= 0.3 else _blend_rgb(rgba, bg_rgb)
            hx = mcolors.to_hex(rgb).lower()
            if hx == bg_hex.lower():
                return
            if hx not in seen_hex:
                seen_hex.append(hx)
                style_sigs.append((str(ls or "-"), str(marker or "None")))

        handles, labels = ax.get_legend_handles_labels()
        for h, lbl in zip(handles, labels):
            if not lbl or str(lbl).startswith("_"):
                continue
            if hasattr(h, "get_color"):
                ls = h.get_linestyle() if hasattr(h, "get_linestyle") else "-"
                mk = h.get_marker() if hasattr(h, "get_marker") else "None"
                _record(h.get_color(), ls=ls, marker=mk)
            elif hasattr(h, "get_facecolor"):
                fc = h.get_facecolor()
                if hasattr(fc, "ndim") and fc.ndim == 2 and len(fc) > 0:
                    fc = fc[0]
                elif isinstance(fc, list) and fc:
                    fc = fc[0]
                try:
                    fc_rgba = mcolors.to_rgba(fc)
                except (TypeError, ValueError):
                    continue
                if isinstance(h, mcollections.PolyCollection) and fc_rgba[3] < 0.35:
                    continue
                _record(fc)
            elif hasattr(h, "patches") and h.patches:
                _record(h.patches[0].get_facecolor())

        if len(seen_hex) >= 2:
            has_redundant = len(set(style_sigs)) == len(seen_hex) and any(
                ls not in ("-", "solid", "None", "") or mk not in ("None", "", " ") for ls, mk in style_sigs
            )
            panel_palettes.append((_panel_id_for_axis(ax, ax_index_map), seen_hex, has_redundant))

    return panel_palettes


def _resolve_qa_mode_and_aspect(
    fig,
    spec: dict,
    *,
    mode: str | None = None,
    free_aspect: bool | None = None,
) -> tuple[str, bool, bool]:
    """Resolve ``(resolved_mode, is_fidelity, is_free_aspect)`` for QA evaluation."""
    raw_mode = mode if mode is not None else spec.get("mode") or getattr(fig, "_brainplot_qa_mode", None)
    norm_mode = str(raw_mode).strip().lower() if raw_mode is not None else "house"
    is_fidelity = norm_mode == "fidelity" or str(spec.get("qa_mode", "")).strip().lower() == "fidelity"
    resolved_mode = "fidelity" if is_fidelity else ("ppt" if norm_mode == "ppt" else "house")
    if free_aspect is not None:
        is_free_aspect = bool(free_aspect)
    else:
        is_free_aspect = bool(
            (norm_mode == "ppt")
            or spec.get("free_aspect")
            or (str(spec.get("mode", "")).strip().lower() == "ppt")
            or getattr(fig, "_brainplot_ppt_free_aspect", False)
        )
    return resolved_mode, is_fidelity, is_free_aspect


_MIN_RASTER_EXPORT_PX = 32


def _inspect_raster_artifact(path: Path) -> tuple[int, int, float, dict]:
    """Open a saved PNG/TIFF once and return ``(width, height, non_bg_ratio, info)`` without redrawing."""
    from PIL import Image

    with Image.open(path) as im:
        obs_w, obs_h = im.size
        info = dict(im.info)
        if obs_w <= 0 or obs_h <= 0:
            return obs_w, obs_h, 0.0, info
        if im.mode in ("RGBA", "LA") or "transparency" in im.info:
            rgba = im.convert("RGBA")
            if rgba.getextrema()[3][1] == 0:
                return obs_w, obs_h, 0.0, info
            rgb = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), rgba).convert("RGB")
        else:
            rgb = im.convert("RGB")
        extrema = rgb.getextrema()
        if all(lo == hi for lo, hi in extrema):
            return obs_w, obs_h, 0.0, info
        arr = np.asarray(rgb)
        bg = arr[0, 0]
        non_bg = (arr[..., 0] != bg[0]) | (arr[..., 1] != bg[1]) | (arr[..., 2] != bg[2])
        non_bg_ratio = float(np.count_nonzero(non_bg)) / float(obs_w * obs_h)
        return obs_w, obs_h, non_bg_ratio, info


def _build_export_artifact_checks(
    fig,
    *,
    spec: dict | None = None,
    png_path: Path | None = None,
    svg_path: Path | None = None,
    pdf_path: Path | None = None,
    eps_path: Path | None = None,
    tiff_path: Path | None = None,
    dpi: float | None = None,
    free_aspect: bool | None = None,
    mode: str | None = None,
    needs_text: bool | None = None,
) -> list[QACheck]:
    """Run exported file artifact checks without calling ``fig.canvas.draw()``."""
    spec = spec or {}
    _, is_fidelity, is_free_aspect = _resolve_qa_mode_and_aspect(fig, spec, mode=mode, free_aspect=free_aspect)
    orig_dpi = float(fig.dpi)
    tight_export = bool(spec.get("tight_export", False))
    w_mm = float(spec.get("width_mm", fig.get_figwidth() / MM))
    h_mm = float(spec.get("height_mm", fig.get_figheight() / MM))
    checks: list[QACheck] = []

    if png_path is not None:
        if not Path(png_path).exists():
            checks.append(
                QACheck(
                    check_id="physical_png_size",
                    panel_id="export",
                    severity="FAIL",
                    observed=f"missing {png_path}",
                    expected="exported PNG file",
                    fix="save PNG before running artifact QA",
                    status="needs_fix",
                )
            )
        else:
            obs_w, obs_h, non_bg_ratio, file_info = _inspect_raster_artifact(Path(png_path))
            file_dpi = file_info.get("dpi")
            export_dpi = float(dpi) if dpi is not None else orig_dpi
            if dpi is None and is_free_aspect and isinstance(file_dpi, (tuple, list)) and len(file_dpi) >= 2:
                try:
                    fd_x, fd_y = float(file_dpi[0]), float(file_dpi[1])
                    if np.isfinite(fd_x) and np.isfinite(fd_y) and fd_x > 10.0 and fd_y > 10.0:
                        export_dpi = fd_x
                except (TypeError, ValueError):
                    pass
            exp_w = round(w_mm * MM * export_dpi)
            exp_h = round(h_mm * MM * export_dpi)
            size_tol = max(4, round(0.01 * export_dpi))
            too_small = obs_w < _MIN_RASTER_EXPORT_PX or obs_h < _MIN_RASTER_EXPORT_PX
            is_blank = non_bg_ratio <= 0.0
            if too_small or is_blank:
                reasons = []
                if too_small:
                    reasons.append(f"below minimum {_MIN_RASTER_EXPORT_PX}x{_MIN_RASTER_EXPORT_PX} px")
                if is_blank:
                    reasons.append("blank/uniform image (non-background ink ratio = 0.0)")
                checks.append(
                    QACheck(
                        check_id="physical_png_size",
                        panel_id="export",
                        severity="FAIL",
                        observed=f"{obs_w}x{obs_h} px ({'; '.join(reasons)})",
                        expected=(
                            f">={_MIN_RASTER_EXPORT_PX}x{_MIN_RASTER_EXPORT_PX} px non-blank PNG"
                            if tight_export
                            else f"~{exp_w}x{exp_h} px non-blank PNG"
                        ),
                        fix="verify figure content and export pipeline produced a non-blank image",
                        status="needs_fix",
                    )
                )
            elif not tight_export and (abs(obs_w - exp_w) > size_tol or abs(obs_h - exp_h) > size_tol):
                checks.append(
                    QACheck(
                        check_id="physical_png_size",
                        panel_id="export",
                        severity="WARN" if is_fidelity else "FAIL",
                        observed=f"{obs_w}x{obs_h} px",
                        expected=f"~{exp_w}x{exp_h} px ({w_mm:.1f}x{h_mm:.1f} mm @ {export_dpi:g} dpi)",
                        fix="check savefig bbox_inches=None",
                        status="ok" if is_fidelity else "needs_fix",
                    )
                )
            else:
                checks.append(
                    QACheck(
                        check_id="physical_png_size",
                        panel_id="export",
                        severity="PASS",
                        observed=f"{obs_w}x{obs_h} px" + (" (tight bbox)" if tight_export else ""),
                        expected=f"~{exp_w}x{exp_h} px" if not tight_export else "valid tight-cropped PNG",
                        fix="none",
                        status="ok",
                    )
                )
    if svg_path is not None:
        if not Path(svg_path).exists():
            checks.append(
                QACheck(
                    check_id="svg_editable_text",
                    panel_id="export",
                    severity="FAIL",
                    observed=f"missing {svg_path}",
                    expected="exported SVG file",
                    fix="save SVG before running artifact QA",
                    status="needs_fix",
                )
            )
        else:
            svg_txt = Path(svg_path).read_text(encoding="utf8", errors="ignore")
            has_text = bool(re.search(r"<text\b", svg_txt))
            resolved_needs_text = len(_visible_texts(fig)) > 0 if needs_text is None else bool(needs_text)
            ok_svg = has_text or not resolved_needs_text
            checks.append(
                QACheck(
                    check_id="svg_editable_text",
                    panel_id="export",
                    severity="PASS" if ok_svg else "FAIL",
                    observed="editable <text> present"
                    if has_text
                    else ("no visible text in figure" if not resolved_needs_text else "no <text> elements found"),
                    expected="editable SVG text (svg.fonttype='none')",
                    fix="none" if ok_svg else "set svg.fonttype='none'",
                    status="ok" if ok_svg else "needs_fix",
                )
            )
    if pdf_path is not None:
        p = Path(pdf_path)
        if not p.exists():
            checks.append(
                QACheck(
                    check_id="pdf_artifact",
                    panel_id="export",
                    severity="FAIL",
                    observed=f"missing {p}",
                    expected="exported PDF file with TrueType fonts",
                    fix="save PDF before running artifact QA",
                    status="needs_fix",
                )
            )
        else:
            raw = p.read_bytes()
            ok_pdf = raw.startswith(b"%PDF-") and len(raw) > 100
            checks.append(
                QACheck(
                    check_id="pdf_artifact",
                    panel_id="export",
                    severity="PASS" if ok_pdf else "FAIL",
                    observed=f"valid PDF ({len(raw)} bytes)" if ok_pdf else "invalid PDF header",
                    expected="valid PDF with editable TrueType fonts (pdf.fonttype=42)",
                    fix="none" if ok_pdf else "re-export PDF with pdf.fonttype=42",
                    status="ok" if ok_pdf else "needs_fix",
                )
            )
    if eps_path is not None:
        p = Path(eps_path)
        if not p.exists():
            checks.append(
                QACheck(
                    check_id="eps_artifact",
                    panel_id="export",
                    severity="FAIL",
                    observed=f"missing {p}",
                    expected="exported EPS file with TrueType fonts",
                    fix="save EPS before running artifact QA",
                    status="needs_fix",
                )
            )
        else:
            head = p.read_bytes()[:128]
            ok_eps = head.startswith(b"%!PS-Adobe-") and b"EPSF" in head
            checks.append(
                QACheck(
                    check_id="eps_artifact",
                    panel_id="export",
                    severity="PASS" if ok_eps else "FAIL",
                    observed="valid EPS header" if ok_eps else "invalid EPS header",
                    expected="valid EPS with editable TrueType fonts (ps.fonttype=42)",
                    fix="none" if ok_eps else "re-export EPS with ps.fonttype=42",
                    status="ok" if ok_eps else "needs_fix",
                )
            )
    if tiff_path is not None:
        p = Path(tiff_path)
        if not p.exists():
            checks.append(
                QACheck(
                    check_id="tiff_artifact",
                    panel_id="export",
                    severity="FAIL",
                    observed=f"missing {p}",
                    expected="exported LZW-compressed TIFF file",
                    fix="save TIFF before running artifact QA",
                    status="needs_fix",
                )
            )
        else:
            obs_w, obs_h, non_bg_ratio, file_info = _inspect_raster_artifact(p)
            comp = str(file_info.get("compression", ""))
            file_dpi = file_info.get("dpi")
            export_dpi = float(dpi) if dpi is not None else orig_dpi
            if dpi is None and is_free_aspect and isinstance(file_dpi, (tuple, list)) and len(file_dpi) >= 2:
                try:
                    fd_x, fd_y = float(file_dpi[0]), float(file_dpi[1])
                    if np.isfinite(fd_x) and np.isfinite(fd_y) and fd_x > 10.0 and fd_y > 10.0:
                        export_dpi = fd_x
                except (TypeError, ValueError):
                    pass
            exp_w = round(w_mm * MM * export_dpi)
            exp_h = round(h_mm * MM * export_dpi)
            size_tol = max(4, round(0.01 * export_dpi))
            ok_min_size = obs_w >= _MIN_RASTER_EXPORT_PX and obs_h >= _MIN_RASTER_EXPORT_PX
            ok_size = ok_min_size and (
                tight_export or (abs(obs_w - exp_w) <= size_tol and abs(obs_h - exp_h) <= size_tol)
            )
            ok_ink = non_bg_ratio > 0.0
            ok_comp = comp == "tiff_lzw"
            ok_tiff = ok_size and ok_ink and ok_comp
            fail_reasons = []
            if not ok_min_size:
                fail_reasons.append(f"below minimum {_MIN_RASTER_EXPORT_PX}x{_MIN_RASTER_EXPORT_PX} px")
            elif not ok_size:
                fail_reasons.append(f"expected ~{exp_w}x{exp_h} px")
            if not ok_ink:
                fail_reasons.append("blank/uniform image (non-background ink ratio = 0.0)")
            if not ok_comp:
                fail_reasons.append(f"compression={comp!r} != 'tiff_lzw'")
            observed_str = f"{obs_w}x{obs_h} px ({comp})"
            if fail_reasons:
                observed_str = f"{observed_str}: {'; '.join(fail_reasons)}"
            checks.append(
                QACheck(
                    check_id="tiff_artifact",
                    panel_id="export",
                    severity="PASS" if ok_tiff else "FAIL",
                    observed=observed_str,
                    expected=(
                        f"~{exp_w}x{exp_h} px (tiff_lzw, non-blank)"
                        if not tight_export
                        else f">={_MIN_RASTER_EXPORT_PX}x{_MIN_RASTER_EXPORT_PX} px tight-cropped TIFF (tiff_lzw, non-blank)"
                    ),
                    fix="none" if ok_tiff else "export non-blank LZW-compressed TIFF (compression='tiff_lzw')",
                    status="ok" if ok_tiff else "needs_fix",
                )
            )

    return checks


def evaluate_exported_artifacts(
    fig,
    *,
    spec: dict | None = None,
    png_path: Path | None = None,
    svg_path: Path | None = None,
    pdf_path: Path | None = None,
    eps_path: Path | None = None,
    tiff_path: Path | None = None,
    dpi: float | None = None,
    free_aspect: bool | None = None,
    mode: str | None = None,
    base_qa: dict | None = None,
) -> dict:
    """Validate exported figure artifacts without triggering ``fig.canvas.draw()``.

    When ``base_qa`` is supplied, returns a new QA report merging the export artifact
    checks into ``base_qa`` (preserving extra fields such as ``repairs_applied``) and
    recalculating ``fail_count``, ``warn_count``, and ``overall``.
    """
    spec_dict = spec or {}
    effective_mode = mode if mode is not None else (base_qa.get("mode") if base_qa is not None else None)
    resolved_mode, _, _ = _resolve_qa_mode_and_aspect(fig, spec_dict, mode=effective_mode, free_aspect=free_aspect)
    artifact_checks = _build_export_artifact_checks(
        fig,
        spec=spec_dict,
        png_path=png_path,
        svg_path=svg_path,
        pdf_path=pdf_path,
        eps_path=eps_path,
        tiff_path=tiff_path,
        dpi=dpi,
        free_aspect=free_aspect,
        mode=effective_mode,
    )
    artifact_dicts = [c.to_dict() for c in artifact_checks]

    if base_qa is None:
        n_fail = sum(1 for c in artifact_dicts if c["severity"] == "FAIL")
        n_warn = sum(1 for c in artifact_dicts if c["severity"] == "WARN")
        overall = "FAIL" if n_fail else ("WARN" if n_warn else "PASS")
        return {
            "overall": overall,
            "mode": resolved_mode,
            "fail_count": n_fail,
            "warn_count": n_warn,
            "checks": artifact_dicts,
        }

    new_ids = {c["check_id"] for c in artifact_dicts}
    merged_checks = [dict(c) for c in base_qa.get("checks", []) if c.get("check_id") not in new_ids]
    insert_at = len(merged_checks)
    for idx, chk in enumerate(merged_checks):
        if chk.get("check_id") in ("palette_accessibility", "provenance_metadata"):
            insert_at = idx
            break
    merged_checks[insert_at:insert_at] = artifact_dicts

    n_fail = sum(1 for c in merged_checks if c.get("severity") == "FAIL")
    n_warn = sum(1 for c in merged_checks if c.get("severity") == "WARN")
    overall = "FAIL" if n_fail else ("WARN" if n_warn else "PASS")
    merged = dict(base_qa)
    merged["overall"] = overall
    merged["mode"] = resolved_mode
    merged["fail_count"] = n_fail
    merged["warn_count"] = n_warn
    merged["checks"] = merged_checks
    return merged


def evaluate_figure(
    fig,
    spec: dict | None = None,
    preset_name: str = "brain-paper",
    png_path: Path | None = None,
    svg_path: Path | None = None,
    pdf_path: Path | None = None,
    eps_path: Path | None = None,
    tiff_path: Path | None = None,
    *,
    dpi: float | None = None,
    plugin: str | None = None,
    free_aspect: bool | None = None,
    mode: str | None = None,
) -> dict:
    """Run geometric, legend, artifact, palette, plugin, and provenance QA checks with locatable diagnostics."""
    spec_was_none = spec is None
    spec = spec or {}
    preset = get_preset(preset_name)
    resolved_mode, is_fidelity, is_free_aspect = _resolve_qa_mode_and_aspect(
        fig, spec, mode=mode, free_aspect=free_aspect
    )
    resolved_plugin_name = plugin or getattr(fig, "_brainplot_plugin", None)

    orig_dpi = float(fig.dpi)
    dpi_downgraded = orig_dpi > _QA_PROBE_MAX_DPI
    checks: list[QACheck] = []
    fig_bg_rgb = _canvas_base_rgb(fig, spec)
    all_axes = _iter_all_axes(fig)
    ax_index_map = {id(ax): i for i, ax in enumerate(all_axes)}
    cbar_ids = _colorbar_axis_ids(fig)
    inset_ids = _inset_axis_ids(fig)

    try:
        if dpi_downgraded:
            fig.set_dpi(_QA_PROBE_MAX_DPI)
        probe_dpi = float(fig.dpi)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fig_box = mtransforms.Bbox.from_bounds(0, 0, fig.get_figwidth() * probe_dpi, fig.get_figheight() * probe_dpi)
        rgba_buf = None
        buf_fn = getattr(fig.canvas, "buffer_rgba", None) or getattr(renderer, "buffer_rgba", None)
        if callable(buf_fn):
            try:
                rgba_buf = np.asarray(buf_fn())
            except (AttributeError, RuntimeError, ValueError):
                rgba_buf = None

        # 1. Canvas clipping & text overlap across ALL axes (including inset / manual-mm / topo axes)
        texts = _visible_texts(fig)
        boxes = []
        clipped = []
        clip_diags: list[dict] = []
        for t, owner, role in texts:
            bb = t.get_window_extent(renderer=renderer)
            if bb.width <= 0 or bb.height <= 0:
                continue
            pid = _panel_id_for_axis(owner, ax_index_map)
            snippet = t.get_text().strip()[:32]
            edges, ov_px = _bbox_overflow(bb, fig_box, tol=1.5)
            if edges:
                clipped.append(f"{pid}.{role}:{snippet!r}")
                clip_diags.append(
                    {
                        "panel_id": pid,
                        "role": role,
                        "text": snippet,
                        "edges": edges,
                        "overflow_px": ov_px,
                    }
                )
            boxes.append((snippet, bb, t, owner, pid, role))

        if clipped:
            checks.append(
                QACheck(
                    check_id="canvas_clip",
                    panel_id=clip_diags[0]["panel_id"] if len({d["panel_id"] for d in clip_diags}) == 1 else "figure",
                    severity="FAIL",
                    observed=f"{len(clipped)} clipped text(s): {clipped[:3]}",
                    expected="all text inside figure canvas",
                    fix="widen margins, wrap long titles/labels, or adjust panel label offset",
                    status="needs_fix",
                    diagnostics=clip_diags[:12],
                )
            )
        else:
            checks.append(
                QACheck(
                    check_id="canvas_clip",
                    panel_id="figure",
                    severity="PASS",
                    observed="0 clipped texts",
                    expected="0 clipped texts",
                    fix="none",
                    status="ok",
                )
            )

        # 1b. Legend bounding-box clipping check (includes inset axes)
        legend_clips: list[dict] = []
        for ax in all_axes:
            if not ax.get_visible():
                continue
            leg = ax.get_legend()
            if leg is not None and leg.get_visible():
                lbb = leg.get_window_extent(renderer=renderer)
                edges, ov_px = _bbox_overflow(lbb, fig_box, tol=1.5)
                if edges:
                    legend_clips.append(
                        {
                            "panel_id": _panel_id_for_axis(ax, ax_index_map),
                            "role": "legend_box",
                            "edges": edges,
                            "overflow_px": ov_px,
                        }
                    )
        for leg in getattr(fig, "legends", []):
            if leg.get_visible():
                lbb = leg.get_window_extent(renderer=renderer)
                edges, ov_px = _bbox_overflow(lbb, fig_box, tol=1.5)
                if edges:
                    legend_clips.append(
                        {
                            "panel_id": "figure",
                            "role": "legend_box",
                            "edges": edges,
                            "overflow_px": ov_px,
                        }
                    )
        if legend_clips:
            checks.append(
                QACheck(
                    check_id="legend_clip",
                    panel_id=legend_clips[0]["panel_id"],
                    severity="FAIL",
                    observed=f"{len(legend_clips)} clipped legend(s): {[d['panel_id'] for d in legend_clips[:3]]}",
                    expected="all legends inside figure canvas",
                    fix="use shared_legend or adjust legend placement/margins",
                    status="needs_fix",
                    diagnostics=legend_clips,
                )
            )
        else:
            checks.append(
                QACheck(
                    check_id="legend_clip",
                    panel_id="figure",
                    severity="PASS",
                    observed="0 clipped legends",
                    expected="0 clipped legends",
                    fix="none",
                    status="ok",
                )
            )

        coords = [(float(b[1].x0), float(b[1].y0), float(b[1].x1), float(b[1].y1)) for b in boxes]
        order = sorted(range(len(boxes)), key=lambda idx: coords[idx][0])
        raw_pairs: list[tuple[int, int, float, float]] = []
        n_boxes = len(order)
        for pos_a in range(n_boxes):
            idx_a = order[pos_a]
            ax0, ay0, ax1, ay1 = coords[idx_a]
            x_limit = ax1 - 1.5
            for pos_b in range(pos_a + 1, n_boxes):
                idx_b = order[pos_b]
                bx0, by0, bx1, by1 = coords[idx_b]
                if bx0 >= x_limit:
                    break
                ow = (ax1 if ax1 < bx1 else bx1) - (ax0 if ax0 > bx0 else bx0)
                if ow <= 1.5:
                    continue
                oh = (ay1 if ay1 < by1 else by1) - (ay0 if ay0 > by0 else by0)
                if oh <= 1.5:
                    continue
                i, j = (idx_a, idx_b) if idx_a < idx_b else (idx_b, idx_a)
                raw_pairs.append((i, j, ow, oh))
        raw_pairs.sort(key=lambda item: (item[0], item[1]))

        overlaps = []
        overlap_diags: list[dict] = []
        for i, j, ow, oh in raw_pairs:
            name_a, _ba, ta, oa, pid_a, role_a = boxes[i]
            name_b, _bb, tb, ob, pid_b, role_b = boxes[j]
            if (ta.get_rotation() % 90 or tb.get_rotation() % 90) and not _slanted_overlap(ta, tb, renderer):
                continue
            # Only exempt diagonal x-tick labels separated along x; never exempt overlapping rotated texts at same anchor
            ra, rb = abs(ta.get_rotation() % 90), abs(tb.get_rotation() % 90)
            if oa is not None and oa is ob and 15 < ra < 75 and 15 < rb < 75:
                pa, pb = oa.transData.transform(ta.get_position()), ob.transData.transform(tb.get_position())
                if abs(pa[0] - pb[0]) > 22.0 and abs(pa[1] - pb[1]) < 4.0:
                    continue
            overlaps.append(f"{pid_a}.{role_a}:{name_a!r} <-> {pid_b}.{role_b}:{name_b!r}")
            overlap_diags.append(
                {
                    "panel_a": pid_a,
                    "role_a": role_a,
                    "text_a": name_a,
                    "panel_b": pid_b,
                    "role_b": role_b,
                    "text_b": name_b,
                    "overlap_w_px": round(float(ow), 1),
                    "overlap_h_px": round(float(oh), 1),
                }
            )
        if overlaps:
            panels_involved = {d["panel_a"] for d in overlap_diags} | {d["panel_b"] for d in overlap_diags}
            checks.append(
                QACheck(
                    check_id="text_overlap",
                    panel_id=next(iter(panels_involved)) if len(panels_involved) == 1 else "figure",
                    severity="FAIL",
                    observed=f"{len(overlaps)} overlap(s): {overlaps[:3]}",
                    expected="0 text overlaps",
                    fix="increase wspace/hspace, wrap titles, rotate crowded x-ticks, or relocate legend",
                    status="needs_fix",
                    diagnostics=overlap_diags[:12],
                )
            )
        else:
            checks.append(
                QACheck(
                    check_id="text_overlap",
                    panel_id="figure",
                    severity="PASS",
                    observed="0 text overlaps",
                    expected="0 text overlaps",
                    fix="none",
                    status="ok",
                )
            )

        # 1b-2. Overlapping non-inset subplot bounding boxes check (Tier-1 hard gate)
        non_inset_axes = [
            ax
            for ax in all_axes
            if ax.get_visible()
            and id(ax) not in cbar_ids
            and id(ax) not in inset_ids
            and not _is_empty_container_axis(ax)
        ]
        ax_overlap_diags: list[dict] = []
        ax_extents = []
        for ax in non_inset_axes:
            bb = ax.get_window_extent(renderer=renderer)
            if bb.width > 1.0 and bb.height > 1.0:
                ax_extents.append((ax, _panel_id_for_axis(ax, ax_index_map), bb))
        ax_tol = max(2.5, 2.0 * probe_dpi / 100.0)
        for i in range(len(ax_extents)):
            ax_a, pid_a, bb_a = ax_extents[i]
            area_a = float(bb_a.width * bb_a.height)
            for j in range(i + 1, len(ax_extents)):
                ax_b, pid_b, bb_b = ax_extents[j]
                if _axes_are_twinned(ax_a, ax_b):
                    continue
                a_bg = bool(getattr(ax_a, "_brainplot_is_background", False))
                b_bg = bool(getattr(ax_b, "_brainplot_is_background", False))
                a_topo = bool(
                    getattr(ax_a, "_brainplot_topo_inset", False) or getattr(ax_a, "_brainplot_topo_scale", False)
                )
                b_topo = bool(
                    getattr(ax_b, "_brainplot_topo_inset", False) or getattr(ax_b, "_brainplot_topo_scale", False)
                )
                if (a_bg and b_topo) or (b_bg and a_topo):
                    continue
                ow = min(float(bb_a.x1), float(bb_b.x1)) - max(float(bb_a.x0), float(bb_b.x0))
                if ow <= ax_tol:
                    continue
                oh = min(float(bb_a.y1), float(bb_b.y1)) - max(float(bb_a.y0), float(bb_b.y0))
                if oh <= ax_tol:
                    continue
                area_b = float(bb_b.width * bb_b.height)
                min_area = min(area_a, area_b)
                if min_area > 0.0 and (ow * oh) / min_area > 0.01:
                    ax_overlap_diags.append(
                        {
                            "panel_a": pid_a,
                            "panel_b": pid_b,
                            "overlap_w_px": round(ow, 1),
                            "overlap_h_px": round(oh, 1),
                            "overlap_fraction": round((ow * oh) / min_area, 3),
                        }
                    )
        if ax_overlap_diags:
            checks.append(
                QACheck(
                    check_id="axes_overlap",
                    panel_id="figure",
                    severity="FAIL",
                    observed=f"{len(ax_overlap_diags)} overlapping non-inset axes pair(s): {[(d['panel_a'], d['panel_b']) for d in ax_overlap_diags[:3]]}",
                    expected="0 overlapping non-inset subplot bounding boxes",
                    fix="increase GridSpec wspace/hspace, adjust subplot positions, or mark intentional insets with inset_axes()",
                    status="needs_fix",
                    diagnostics=ax_overlap_diags[:12],
                )
            )
        else:
            checks.append(
                QACheck(
                    check_id="axes_overlap",
                    panel_id="figure",
                    severity="PASS",
                    observed="0 overlapping non-inset axes",
                    expected="0 overlapping non-inset subplot bounding boxes",
                    fix="none",
                    status="ok",
                )
            )

        # 1c. Topomap circularity check (Tier-1 hard gate, exempt when free_aspect=True)
        topo_axes = [ax for ax in all_axes if ax.get_visible() and getattr(ax, "_brainplot_is_topomap", False)]
        if topo_axes:
            if is_free_aspect:
                checks.append(
                    QACheck(
                        check_id="topomap_circularity",
                        panel_id="figure",
                        severity="PASS",
                        observed=f"{len(topo_axes)} topomap(s) exempt (free_aspect=True)",
                        expected="topomap aspect unconstrained when free_aspect=True",
                        fix="none",
                        status="ok",
                    )
                )
            else:
                distorted: list[dict] = []
                for ax in topo_axes:
                    bb = ax.get_window_extent(renderer=renderer)
                    if bb.width <= 0 or bb.height <= 0:
                        continue
                    x0, x1 = ax.get_xlim()
                    y0, y1 = ax.get_ylim()
                    dx, dy = abs(float(x1 - x0)), abs(float(y1 - y0))
                    if dx <= 0 or dy <= 0:
                        continue
                    # Compare pixel-per-data-unit along x vs y (1.0 == perfectly circular head)
                    px_per_x = float(bb.width) / dx
                    px_per_y = float(bb.height) / dy
                    ratio = px_per_x / px_per_y if px_per_y > 0 else 0.0
                    if abs(ratio - 1.0) > 0.05:
                        distorted.append(
                            {
                                "panel_id": _panel_id_for_axis(ax, ax_index_map),
                                "aspect_ratio": round(ratio, 4),
                            }
                        )
                if distorted:
                    checks.append(
                        QACheck(
                            check_id="topomap_circularity",
                            panel_id=distorted[0]["panel_id"] if len(distorted) == 1 else "figure",
                            severity="FAIL",
                            observed=f"{len(distorted)} distorted topomap(s): {distorted[:3]}",
                            expected="topomap pixel aspect ratio within 1.00 +/- 0.05",
                            fix="lock topomap axes with ax.set_aspect('equal', adjustable='box')",
                            status="needs_fix",
                            diagnostics=distorted,
                        )
                    )
                else:
                    checks.append(
                        QACheck(
                            check_id="topomap_circularity",
                            panel_id="figure",
                            severity="PASS",
                            observed=f"{len(topo_axes)} topomap(s) circular",
                            expected="topomap pixel aspect ratio within 1.00 +/- 0.05",
                            fix="none",
                            status="ok",
                        )
                    )

        # 1c-2. Blank / empty / all-NaN data-panel check (Tier-1 hard gate, includes inset axes)
        visible_non_cbar_axes = [ax for ax in all_axes if ax.get_visible() and id(ax) not in cbar_ids]
        data_panel_axes = []
        empty_data_diags: list[dict] = []
        if not visible_non_cbar_axes:
            empty_data_diags.append({"panel_id": "figure", "reason": "no_visible_axes"})
        else:
            # First run structural data-artist inspection so non-data axes and axes that already
            # fail with finite_artists == 0 skip raster probing completely.
            structural_results: list[tuple[object, bool, int, int, str | None]] = []
            for ax in visible_non_cbar_axes:
                is_dp, n_tot, n_fin, reason = _inspect_axis_data_content(
                    ax,
                    renderer,
                    None,
                    fig_bg_rgb=fig_bg_rgb,
                    probe_dpi=probe_dpi,
                    check_raster=False,
                )
                structural_results.append((ax, is_dp, n_tot, n_fin, reason))

            # A flat electrode among many is data too: its trace lies on the zero line.
            raster_candidates = [
                ax
                for ax, is_dp, _nt, _nf, reason in structural_results
                if is_dp and reason is None and not getattr(ax, "_brainplot_topo_inset", False)
            ]
            ref_axes_with_refs: set[int] = set()
            if rgba_buf is not None and raster_candidates:
                for ax in visible_non_cbar_axes:
                    if _iter_visible_reference_artists([ax]):
                        ref_axes_with_refs.add(id(ax))

            def _axis_affected_by_refs(ax) -> bool:
                if id(ax) in ref_axes_with_refs:
                    return True
                for ref_ax in visible_non_cbar_axes:
                    if id(ref_ax) in ref_axes_with_refs and _axes_are_twinned(ax, ref_ax):
                        return True
                return False

            ref_probe_axes = [ax for ax in raster_candidates if _axis_affected_by_refs(ax)]
            raster_blank_ids: set[int] = set()

            if rgba_buf is not None and raster_candidates:
                # Non-reference axes can be checked directly against Draw #1 rgba_buf.
                ref_probe_id_set = {id(ax) for ax in ref_probe_axes}
                for ax in raster_candidates:
                    if id(ax) not in ref_probe_id_set:
                        bb = ax.get_window_extent(renderer=renderer)
                        if _rgba_interior_is_uniform(rgba_buf, bb, probe_dpi):
                            raster_blank_ids.add(id(ax))

                if ref_probe_axes:
                    can_agg_probe = (
                        callable(buf_fn)
                        and callable(getattr(fig.canvas, "copy_from_bbox", None))
                        and callable(getattr(fig.canvas, "restore_region", None))
                    )
                    fallback_axes: list = []
                    if can_agg_probe:
                        # Preserve full-figure Draw #1 rgba_buf for text_contrast before modifying Agg buffer.
                        if dpi_downgraded:
                            rgba_buf = rgba_buf.copy()
                        for ax in ref_probe_axes:
                            bb = ax.get_window_extent(renderer=renderer)
                            probed = _probe_axis_data_raster_agg(
                                fig,
                                ax,
                                renderer,
                                buf_fn,
                                bb,
                                fig_bg_rgb,
                                probe_dpi,
                                restore_canvas=not dpi_downgraded,
                            )
                            if probed is None:
                                fallback_axes.append(ax)
                            elif probed:
                                raster_blank_ids.add(id(ax))
                    else:
                        fallback_axes = ref_probe_axes

                    # Clean fallback for non-Agg canvases lacking copy_from_bbox / restore_region.
                    if fallback_axes and callable(buf_fn):
                        ref_artists = _iter_visible_reference_artists(visible_non_cbar_axes)
                        if ref_artists:
                            rgba_buf = rgba_buf.copy()
                            saved_vis = [(artist, artist.get_visible()) for artist in ref_artists]
                            saved_layout = fig.get_layout_engine()
                            if saved_layout is not None:
                                fig.set_layout_engine("none")
                            try:
                                for artist, _ in saved_vis:
                                    artist.set_visible(False)
                                fig.canvas.draw()
                                try:
                                    data_only_rgba_buf = np.asarray(buf_fn()).copy()
                                except (AttributeError, RuntimeError, ValueError):
                                    data_only_rgba_buf = rgba_buf
                            finally:
                                try:
                                    for artist, orig_vis in saved_vis:
                                        artist.set_visible(orig_vis)
                                    if not dpi_downgraded:
                                        fig.canvas.draw()
                                finally:
                                    if saved_layout is not None:
                                        fig.set_layout_engine(saved_layout)
                            for ax in fallback_axes:
                                bb = ax.get_window_extent(renderer=renderer)
                                if _rgba_interior_is_uniform(data_only_rgba_buf, bb, probe_dpi):
                                    raster_blank_ids.add(id(ax))

            for ax, is_dp, n_tot, n_fin, reason in structural_results:
                if is_dp:
                    data_panel_axes.append(ax)
                    final_reason = (
                        reason
                        if reason is not None
                        else ("zero_visual_content_in_axes" if id(ax) in raster_blank_ids else None)
                    )
                    if final_reason is not None:
                        empty_data_diags.append(
                            {
                                "panel_id": _panel_id_for_axis(ax, ax_index_map),
                                "reason": final_reason,
                                "total_data_artists": n_tot,
                                "finite_data_artists": n_fin,
                            }
                        )
            if not data_panel_axes:
                empty_data_diags.append({"panel_id": "figure", "reason": "no_data_panels"})

        if empty_data_diags:
            checks.append(
                QACheck(
                    check_id="empty_data_panel",
                    panel_id=empty_data_diags[0]["panel_id"]
                    if len({d["panel_id"] for d in empty_data_diags}) == 1
                    else "figure",
                    severity="FAIL",
                    observed=f"{len(empty_data_diags)} blank/empty/non-finite data panel(s): {[d['panel_id'] + ':' + d['reason'] for d in empty_data_diags[:3]]}",
                    expected="every data panel contains finite, visible plotted data",
                    fix="ensure input arrays contain finite values and data artists render visibly inside axis limits",
                    status="needs_fix",
                    diagnostics=empty_data_diags[:12],
                )
            )
        else:
            checks.append(
                QACheck(
                    check_id="empty_data_panel",
                    panel_id="figure",
                    severity="PASS",
                    observed=f"{len(data_panel_axes)} data panel(s) contain finite visible data",
                    expected="every data panel contains finite, visible plotted data",
                    fix="none",
                    status="ok",
                )
            )

        # 1d. Required legend check across single-panel, multi-panel, inset, and multi-condition figures
        fig_legend_labels: set[str] = set()
        for leg in getattr(fig, "legends", []):
            fig_legend_labels.update(_visible_legend_texts(leg))
        ax_legend_labels: dict[int, list[str]] = {}
        for ax in all_axes:
            if ax.get_visible():
                entries = _visible_legend_texts(ax.get_legend())
                if entries:
                    ax_legend_labels[id(ax)] = entries
        all_visible_legend_labels: set[str] = set(fig_legend_labels)
        for entries in ax_legend_labels.values():
            all_visible_legend_labels.update(entries)
        has_any_visible_legend = len(all_visible_legend_labels) > 0

        bg_hex_for_leg = mcolors.to_hex(fig_bg_rgb)
        visible_text_set = {
            _normalize_legend_label(snippet) for snippet, *_ in boxes if _normalize_legend_label(snippet)
        }
        fig_legend_norm = {_normalize_legend_label(s) for s in fig_legend_labels if _normalize_legend_label(s)}
        missing_leg_panels: list[dict] = []
        for ax in visible_non_cbar_axes:
            _handles, labels = ax.get_legend_handles_labels()
            clean_labels = list(dict.fromkeys(lbl for lbl in labels if lbl and not str(lbl).startswith("_")))
            if len(clean_labels) >= 2:
                own_entries = ax_legend_labels.get(id(ax), [])
                own_ok = len(own_entries) >= len(clean_labels) and _legend_covers_labels(clean_labels, set(own_entries))
                shared_ok = _legend_covers_labels(clean_labels, all_visible_legend_labels)
                inline_labels = [
                    str(s).strip() for s in getattr(ax, "_brainplot_inline_legend_labels", ()) if str(s).strip()
                ]
                inline_ok = (
                    len(inline_labels) >= len(clean_labels)
                    and all(_normalize_legend_label(lbl) in visible_text_set for lbl in inline_labels)
                    and _legend_covers_labels(clean_labels, set(inline_labels))
                )
                if not own_ok and not shared_ok and not inline_ok:
                    missing_leg_panels.append(
                        {
                            "panel_id": _panel_id_for_axis(ax, ax_index_map),
                            "reason": "unexplained_labeled_series",
                            "n_labeled_series": len(clean_labels),
                            "labels": clean_labels[:6],
                        }
                    )
            else:
                n_colored = _distinct_colored_data_curves(ax, bg_hex_for_leg)
                if n_colored >= 2:
                    own_entries = {
                        _normalize_legend_label(s)
                        for s in ax_legend_labels.get(id(ax), [])
                        if _normalize_legend_label(s)
                    }
                    own_ok = len(own_entries) >= n_colored
                    fig_shared_ok = len(fig_legend_norm) >= n_colored
                    inline_labels = {
                        _normalize_legend_label(str(s))
                        for s in getattr(ax, "_brainplot_inline_legend_labels", ())
                        if _normalize_legend_label(str(s))
                    }
                    inline_ok = len(inline_labels) >= n_colored and all(
                        lbl in visible_text_set for lbl in inline_labels
                    )

                    def _has_rendered_spatial_sensors(child) -> bool:
                        if not (getattr(child, "_brainplot_spatial_inset", False) and child.get_visible()):
                            return False
                        for coll in getattr(child, "collections", ()):
                            if not coll.get_visible():
                                continue
                            try:
                                offsets = np.asarray(coll.get_offsets(), dtype=float)
                            except (AttributeError, TypeError, ValueError):
                                continue
                            if offsets.ndim == 2 and offsets.shape[0] >= 2 and offsets.shape[1] >= 2:
                                if int(np.isfinite(offsets[:, :2]).all(axis=1).sum()) >= 2:
                                    return True
                        return False

                    spatial_key_ok = any(
                        _has_rendered_spatial_sensors(child) for child in getattr(ax, "child_axes", ())
                    )
                    if not (own_ok or fig_shared_ok or inline_ok or spatial_key_ok):
                        missing_leg_panels.append(
                            {
                                "panel_id": _panel_id_for_axis(ax, ax_index_map),
                                "reason": "unlabeled_multi_series_missing_legend",
                                "n_distinct_colored_curves": n_colored,
                            }
                        )

        spec_conds = spec.get("conditions")
        if isinstance(spec_conds, (dict, list, tuple)) and len(spec_conds) >= 2 and not has_any_visible_legend:
            if not any(d.get("panel_id") == "figure" for d in missing_leg_panels):
                missing_leg_panels.append(
                    {
                        "panel_id": "figure",
                        "reason": "multi_condition_spec_missing_legend",
                        "n_conditions": len(spec_conds),
                    }
                )

        if missing_leg_panels:
            checks.append(
                QACheck(
                    check_id="missing_legend",
                    panel_id=missing_leg_panels[0]["panel_id"] if len(missing_leg_panels) == 1 else "figure",
                    severity="FAIL",
                    observed=f"{len(missing_leg_panels)} multi-series/multi-condition panel(s) without covering legend",
                    expected="visible non-empty legend covering multi-series/multi-condition plots",
                    fix="add ax.legend() or fig.legend() covering all plotted conditions/series",
                    status="needs_fix",
                    diagnostics=missing_leg_panels[:12],
                )
            )
        else:
            checks.append(
                QACheck(
                    check_id="missing_legend",
                    panel_id="figure",
                    severity="PASS",
                    observed="all multi-series panels have covering legends (or single-series)",
                    expected="visible non-empty legend covering multi-series/multi-condition plots",
                    fix="none",
                    status="ok",
                )
            )

        # 1e. Per-panel required colorbar check for scalar-mappable axes (QuadMesh, 2D AxesImage, ContourSet)
        missing_cbar_panels: list[dict] = []
        for ax in visible_non_cbar_axes:
            if getattr(ax, "_brainplot_colorbar_optional", False):
                continue
            if _axis_has_scalar_mappable(ax) and not _axis_has_covering_colorbar(ax, all_axes, cbar_ids):
                missing_cbar_panels.append({"panel_id": _panel_id_for_axis(ax, ax_index_map)})
        if missing_cbar_panels:
            checks.append(
                QACheck(
                    check_id="missing_colorbar",
                    panel_id=missing_cbar_panels[0]["panel_id"] if len(missing_cbar_panels) == 1 else "figure",
                    severity="FAIL",
                    observed=f"{len(missing_cbar_panels)} scalar-mapped panel(s) without colorbar",
                    expected="colorbar present for every scalar-mapped QuadMesh/AxesImage/ContourSet panel",
                    fix="attach a colorbar via fig.colorbar(...) or colorbar=True",
                    status="needs_fix",
                    diagnostics=missing_cbar_panels[:12],
                )
            )
        else:
            checks.append(
                QACheck(
                    check_id="missing_colorbar",
                    panel_id="figure",
                    severity="PASS",
                    observed="all scalar-mapped panels have a colorbar (or none present)",
                    expected="colorbar present for every scalar-mapped QuadMesh/AxesImage/ContourSet panel",
                    fix="none",
                    status="ok",
                )
            )

        # 1f. Text-vs-background WCAG contrast check (Tier-1 hard gate < 3.0 in BOTH house and fidelity modes)
        low_contrast_texts: list[dict] = []
        for snippet, bb, t, owner, pid, role in boxes:
            try:
                fg_rgba = mcolors.to_rgba(t.get_color())
            except (TypeError, ValueError):
                continue
            t_alpha = t.get_alpha()
            eff_alpha = fg_rgba[3] * (float(t_alpha) if t_alpha is not None else 1.0)
            if eff_alpha <= 0.01:
                continue
            bg_hex = _effective_text_bg_hex(fig, owner, t, bb, renderer, spec, rgba_buf=rgba_buf)
            fg_hex = mcolors.to_hex(_blend_rgb((fg_rgba[0], fg_rgba[1], fg_rgba[2], eff_alpha), mcolors.to_rgb(bg_hex)))
            ratio = contrast_ratio(fg_hex, bg_hex)
            if ratio < 3.0:
                low_contrast_texts.append(
                    {
                        "panel_id": pid,
                        "role": role,
                        "text": snippet,
                        "fg": fg_hex,
                        "bg": bg_hex,
                        "contrast_ratio": round(ratio, 2),
                    }
                )
        if low_contrast_texts:
            checks.append(
                QACheck(
                    check_id="text_contrast",
                    panel_id=low_contrast_texts[0]["panel_id"]
                    if len({d["panel_id"] for d in low_contrast_texts}) == 1
                    else "figure",
                    severity="FAIL",
                    observed=f"{len(low_contrast_texts)} low-contrast text(s) (< 3.0:1)",
                    expected="all visible text WCAG contrast ratio >= 3.0",
                    fix="use darker ink on light backgrounds or light ink (dark_slide=True) on dark backgrounds",
                    status="needs_fix",
                    diagnostics=low_contrast_texts[:12],
                )
            )
        else:
            checks.append(
                QACheck(
                    check_id="text_contrast",
                    panel_id="figure",
                    severity="PASS",
                    observed="all visible text contrast >= 3.0:1",
                    expected="all visible text WCAG contrast ratio >= 3.0",
                    fix="none",
                    status="ok",
                )
            )
    finally:
        if dpi_downgraded:
            fig.set_dpi(orig_dpi)

    # 2. Physical size & SVG editable text verification (if artifacts already written)
    w_mm = float(spec.get("width_mm", fig.get_figwidth() / MM))
    h_mm = float(spec.get("height_mm", fig.get_figheight() / MM))
    if is_free_aspect:
        checks.append(
            QACheck(
                check_id="canvas_free_aspect",
                panel_id="figure",
                severity="PASS",
                observed=f"{w_mm:.1f}x{h_mm:.1f} mm (free-aspect PPT mode)",
                expected="unconstrained PPT width/height/aspect ratio",
                fix="none",
                status="ok",
            )
        )
    else:
        if w_mm > preset["width_mm"] + 0.5:
            checks.append(
                QACheck(
                    check_id="canvas_width_limit",
                    panel_id="figure",
                    severity="WARN",
                    observed=f"{w_mm:.1f} mm",
                    expected=f"<= {preset['width_mm']:.1f} mm ({preset_name})",
                    fix="reduce width_mm to journal double-column or single-column width",
                    status="needs_fix",
                )
            )
        if h_mm > preset["max_height_mm"] + 0.5:
            checks.append(
                QACheck(
                    check_id="canvas_height_limit",
                    panel_id="figure",
                    severity="WARN",
                    observed=f"{h_mm:.1f} mm",
                    expected=f"<= {preset['max_height_mm']:.1f} mm ({preset_name})",
                    fix="split into multiple figures or reduce rows",
                    status="needs_fix",
                )
            )
    checks.extend(
        _build_export_artifact_checks(
            fig,
            spec=spec,
            png_path=png_path,
            svg_path=svg_path,
            pdf_path=pdf_path,
            eps_path=eps_path,
            tiff_path=tiff_path,
            dpi=dpi,
            free_aspect=free_aspect,
            mode=mode,
            needs_text=len(texts) > 0,
        )
    )

    # 2b. Default CVD / grayscale palette accessibility check (Tier 2: FAIL in house, WARN in fidelity)
    if spec.get("check_palette", True):
        bg_hex = mcolors.to_hex(fig_bg_rgb)
        tier2_fail_sev = "WARN" if is_fidelity else "FAIL"
        tier2_fail_status = "ok" if is_fidelity else "needs_fix"
        explicit_pal = spec.get("palette")
        if explicit_pal is not None and (spec.get("check_palette") is True or not isinstance(explicit_pal, str)):
            audit = audit_palette(
                explicit_pal,
                n_colors=int(spec.get("n_series_hint", 4)),
                background=bg_hex,
                redundant_encoding=bool(preset.get("redundant_series", False)),
            )
            checks.append(
                QACheck(
                    check_id="palette_accessibility",
                    panel_id="figure",
                    severity="PASS" if audit["passed"] else tier2_fail_sev,
                    observed=f"palette={audit['palette']} cvd_safe={audit['cvd_safe']} gray_safe={audit['grayscale_safe']}",
                    expected="CVD-safe palette or redundant linestyle/marker encoding",
                    fix="; ".join(audit["recommendations"]) if audit["recommendations"] else "none",
                    status="ok" if audit["passed"] else tier2_fail_status,
                    diagnostics=[
                        {"min_delta_e": audit["min_delta_e"], "min_grayscale_diff": audit["min_grayscale_diff"]}
                    ],
                )
            )
        else:
            strict_palette = spec.get("check_palette") is True
            panel_palettes = _extract_panel_series_palettes(fig, cbar_ids, bg_hex, ax_index_map)
            if panel_palettes:
                failed_panels: list[dict] = []
                warn_panels: list[dict] = []
                last_audit = None
                total_series = 0
                for pid, colors, has_redundant in panel_palettes:
                    total_series = max(total_series, len(colors))
                    redundant = bool(preset.get("redundant_series", False) or has_redundant)
                    audit = audit_palette(
                        colors,
                        background=bg_hex,
                        redundant_encoding=redundant,
                    )
                    last_audit = audit
                    if not audit["passed"]:
                        entry = {
                            "panel_id": pid,
                            "colors": colors,
                            "cvd_safe": audit["cvd_safe"],
                            "grayscale_safe": audit["grayscale_safe"],
                            "min_delta_e": audit["min_delta_e"],
                            "min_grayscale_diff": audit["min_grayscale_diff"],
                            "recommendations": audit["recommendations"],
                        }
                        # pale on purpose: tints of a second factor, and most published palettes (Okabe-Ito: 2.25)
                        low_bg = any(c < 1.25 for c in audit.get("background_contrasts", []))
                        severe_rg = (
                            not redundant
                            and min(
                                audit["min_delta_e"].get("deuteranopia", 99.0),
                                audit["min_delta_e"].get("protanopia", 99.0),
                            )
                            < 7.4
                            and not any(set(colors) <= {c.lower() for c in theme[0]} for theme in COLOR_THEMES.values())
                        )
                        if strict_palette or low_bg or severe_rg:
                            failed_panels.append(entry)
                        else:
                            warn_panels.append(entry)
                if failed_panels:
                    recs = []
                    for fp in failed_panels:
                        recs.extend(fp["recommendations"])
                    checks.append(
                        QACheck(
                            check_id="palette_accessibility",
                            panel_id=failed_panels[0]["panel_id"] if len(failed_panels) == 1 else "figure",
                            severity=tier2_fail_sev,
                            observed=f"{len(failed_panels)} panel(s) failed palette accessibility (max {total_series} series)",
                            expected="CVD-safe palette or redundant linestyle/marker encoding",
                            fix="; ".join(dict.fromkeys(recs)) if recs else "use a CVD-safe palette",
                            status=tier2_fail_status,
                            diagnostics=failed_panels[:8],
                        )
                    )
                elif warn_panels:
                    recs = []
                    for wp in warn_panels:
                        recs.extend(wp["recommendations"])
                    checks.append(
                        QACheck(
                            check_id="palette_accessibility",
                            panel_id=warn_panels[0]["panel_id"] if len(warn_panels) == 1 else "figure",
                            severity="WARN",
                            observed=f"{len(warn_panels)} panel(s) have mild CVD/grayscale similarity (max {total_series} series)",
                            expected="CVD-safe palette or redundant linestyle/marker encoding",
                            fix="; ".join(dict.fromkeys(recs)) if recs else "enable redundant_series=True",
                            status="ok",
                            diagnostics=warn_panels[:8],
                        )
                    )
                else:
                    checks.append(
                        QACheck(
                            check_id="palette_accessibility",
                            panel_id="figure",
                            severity="PASS",
                            observed=f"checked {len(panel_palettes)} panel(s) cvd_safe=True gray_safe=True",
                            expected="CVD-safe palette or redundant linestyle/marker encoding",
                            fix="none",
                            status="ok",
                            diagnostics=[
                                {
                                    "min_delta_e": last_audit["min_delta_e"],
                                    "min_grayscale_diff": last_audit["min_grayscale_diff"],
                                }
                            ]
                            if last_audit
                            else [],
                        )
                    )
            elif spec.get("check_palette") is True:
                pal_name = preset.get("palette", "lancet")
                audit = audit_palette(
                    pal_name,
                    n_colors=int(spec.get("n_series_hint", 4)),
                    background=bg_hex,
                    redundant_encoding=bool(preset.get("redundant_series", False)),
                )
                checks.append(
                    QACheck(
                        check_id="palette_accessibility",
                        panel_id="figure",
                        severity="PASS" if audit["passed"] else tier2_fail_sev,
                        observed=f"palette={audit['palette']} cvd_safe={audit['cvd_safe']} gray_safe={audit['grayscale_safe']}",
                        expected="CVD-safe palette or redundant linestyle/marker encoding",
                        fix="; ".join(audit["recommendations"]) if audit["recommendations"] else "none",
                        status="ok" if audit["passed"] else tier2_fail_status,
                        diagnostics=[
                            {"min_delta_e": audit["min_delta_e"], "min_grayscale_diff": audit["min_grayscale_diff"]}
                        ],
                    )
                )
            else:
                checks.append(
                    QACheck(
                        check_id="palette_accessibility",
                        panel_id="figure",
                        severity="PASS",
                        observed="< 2 categorical series (N/A)",
                        expected="CVD-safe palette or redundant linestyle/marker encoding",
                        fix="none",
                        status="ok",
                    )
                )

    # 3. Provenance / scientific metadata check (advisory WARN if omitted in journal spec mode)
    missing_prov = [k for k in ("claim", "time_locked_to") if not spec.get(k)]
    if missing_prov and (is_free_aspect or resolved_plugin_name is not None) and spec_was_none:
        checks.append(
            QACheck(
                check_id="provenance_metadata",
                panel_id="caption",
                severity="PASS",
                observed="standalone PPT/plugin figure (spec omitted)",
                expected="claim & time_locked_to documented when journal spec is supplied",
                fix="none",
                status="ok",
            )
        )
    elif missing_prov:
        checks.append(
            QACheck(
                check_id="provenance_metadata",
                panel_id="caption",
                severity="WARN",
                observed=f"missing {missing_prov}",
                expected="claim & time_locked_to documented when applicable",
                fix="add claim / time_locked_to to spec for complete caption",
                status="ok",
            )
        )
    else:
        checks.append(
            QACheck(
                check_id="provenance_metadata",
                panel_id="caption",
                severity="PASS",
                observed="claim and time_locked_to present",
                expected="present",
                fix="none",
                status="ok",
            )
        )

    # 4. Plugin-specific QA checks (explicit plugin= arg or fig._brainplot_plugin)
    if resolved_plugin_name is not None:
        try:
            from brainplot.plugins import run_plugin_qa_checks

            plugin_records = run_plugin_qa_checks(fig, plugin=resolved_plugin_name, spec=spec)
            for rec in plugin_records:
                checks.append(
                    QACheck(
                        check_id=str(rec["check_id"]),
                        panel_id=str(rec["panel_id"]),
                        severity=str(rec["severity"]),
                        observed=str(rec["observed"]),
                        expected=str(rec["expected"]),
                        fix=str(rec["fix"]),
                        status=str(rec["status"]),
                        diagnostics=list(rec.get("diagnostics", [])),
                    )
                )
        except KeyError:
            if plugin is not None:
                raise

    n_fail = sum(1 for c in checks if c.severity == "FAIL")
    n_warn = sum(1 for c in checks if c.severity == "WARN")
    overall = "FAIL" if n_fail else ("WARN" if n_warn else "PASS")
    return {
        "overall": overall,
        "mode": resolved_mode,
        "fail_count": n_fail,
        "warn_count": n_warn,
        "checks": [c.to_dict() for c in checks],
    }


def _apply_targeted_figure_repairs(fig, qa: dict) -> list[str]:
    """Apply non-destructive presentation-only fixes for stubborn x-tick overlaps or clipped long titles."""
    actions: list[str] = []
    by_id = {c["check_id"]: c for c in qa.get("checks", [])}
    ax_by_pid = {
        (getattr(ax, "_brainplot_panel_id", None) or f"panel_{i}"): ax for i, ax in enumerate(_iter_all_axes(fig))
    }

    ov = by_id.get("text_overlap")
    if ov and ov["severity"] == "FAIL":
        xtick_panels = {
            d["panel_a"]
            for d in ov.get("diagnostics", [])
            if d.get("role_a") == "xtick" and d.get("role_b") == "xtick" and d.get("panel_a") == d.get("panel_b")
        }
        for pid in sorted(xtick_panels):
            ax = ax_by_pid.get(pid)
            if ax is not None:
                for lbl in ax.get_xticklabels():
                    lbl.set_rotation(30)
                    lbl.set_ha("right")
                actions.append(f"rotated crowded x-tick labels on {pid}")

    cl = by_id.get("canvas_clip")
    if cl and cl["severity"] == "FAIL":
        for d in cl.get("diagnostics", []):
            if d.get("role") == "title":
                ax = ax_by_pid.get(d.get("panel_id", ""))
                if ax is not None:
                    cur = ax.get_title(loc="left") or ax.get_title()
                    if cur and "\n" not in cur and len(cur) > 22:
                        wrapped = textwrap.fill(cur, width=max(16, len(cur) // 2 + 2))
                        if ax.get_title(loc="left"):
                            ax.set_title(wrapped, loc="left")
                        else:
                            ax.set_title(wrapped)
                        actions.append(f"wrapped long title on {d['panel_id']}")
    return actions


def auto_repair_layout(
    render_fn,
    spec: dict,
    preset_name: str = "brain-paper",
    max_rounds: int = 3,
    *,
    mode: str | None = None,
    free_aspect: bool | None = None,
    plugin: str | None = None,
):
    """Run render_fn(layout_overrides) and adjust presentation spacing/padding and stubborn text collisions."""
    overrides = {"w_pad": 0.04, "h_pad": 0.04, "wspace": 0.06, "hspace": 0.08}
    repairs = []
    fig = None
    qa = None
    for rnd in range(max_rounds):
        if fig is not None:
            import matplotlib.pyplot as plt

            plt.close(fig)
        fig = render_fn(overrides)
        qa = evaluate_figure(
            fig,
            spec=spec,
            preset_name=preset_name,
            mode=mode,
            free_aspect=free_aspect,
            plugin=plugin,
        )
        if qa["fail_count"] == 0:
            break

        # First try targeted in-place presentation fixes (e.g., rotating overlapping x-ticks, wrapping clipped titles)
        targeted = _apply_targeted_figure_repairs(fig, qa)
        if targeted:
            qa = evaluate_figure(
                fig,
                spec=spec,
                preset_name=preset_name,
                mode=mode,
                free_aspect=free_aspect,
                plugin=plugin,
            )
            repairs.append({"round": rnd + 1, "actions": targeted, "overrides": dict(overrides)})
            if qa["fail_count"] == 0:
                break

        failed_ids = {c["check_id"] for c in qa["checks"] if c["severity"] == "FAIL"}
        step_actions = []
        if {"canvas_clip", "text_overlap", "legend_clip", "axes_overlap"} & failed_ids:
            overrides["w_pad"] = min(0.16, overrides["w_pad"] + 0.03)
            overrides["h_pad"] = min(0.16, overrides["h_pad"] + 0.03)
            overrides["wspace"] = min(0.24, overrides["wspace"] + 0.04)
            overrides["hspace"] = min(0.24, overrides["hspace"] + 0.04)
            step_actions.append("increased constrained layout padding/spacing")
        if not step_actions:
            break
        repairs.append({"round": rnd + 1, "actions": step_actions, "overrides": dict(overrides)})
    qa["repairs_applied"] = repairs
    return fig, qa
