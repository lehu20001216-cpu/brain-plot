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

from brainplot._preset_style import audit_palette, contrast_ratio, get_preset, MM

#: Hard-gate QA checks whose violations produce ``severity="FAIL"`` (publication/presentation-breaking).
HARD_GATE_CHECKS: frozenset[str] = frozenset(
    {
        "canvas_clip",
        "legend_clip",
        "text_overlap",
        "text_contrast",
        "topomap_circularity",
        "empty_data_panel",
        "missing_legend",
        "missing_colorbar",
        "physical_png_size",
        "svg_editable_text",
        "pdf_artifact",
        "eps_artifact",
        "tiff_artifact",
        "palette_accessibility",
    }
)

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


def _visible_texts(fig):
    out = [(t, None, "figure_text") for t in fig.texts]
    for ax in fig.axes:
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
    for ax in sorted(fig.axes, key=lambda a: a.get_zorder()):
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
    all_axes = list(fig.axes)
    for ax in list(fig.axes):
        all_axes.extend(getattr(ax, "child_axes", ()))
    for ax in all_axes:
        if ax.get_label() == "<colorbar>" or getattr(ax, "_colorbar", None) is not None:
            cbar_ids.add(id(ax))
        for m in (*ax.collections, *ax.images):
            cb = getattr(m, "colorbar", None)
            if cb is not None and getattr(cb, "ax", None) is not None:
                cbar_ids.add(id(cb.ax))
    return cbar_ids


def _axis_has_scalar_mappable(ax) -> bool:
    for coll in ax.collections:
        if not coll.get_visible():
            continue
        if isinstance(coll, (mcollections.QuadMesh, mcontour.ContourSet)):
            return True
    for im in ax.images:
        if not im.get_visible():
            continue
        arr = im.get_array()
        # Exclude 3D RGB/RGBA raster images (e.g. 3D brain screenshots) that are not scalar-mapped
        if arr is not None and getattr(arr, "ndim", 0) == 2:
            return True
    return False


def _is_reference_transform(artist, ax) -> bool:
    """Return True if artist uses an axis-span/axes-fraction transform (e.g. axvline/axhline/axvspan)."""
    tr = artist.get_transform()
    return tr == ax.get_xaxis_transform() or tr == ax.get_yaxis_transform() or tr == ax.transAxes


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


def _inspect_axis_data_content(ax, renderer, rgba_buf: np.ndarray | None) -> tuple[bool, int, int, str | None]:
    """Inspect a visible non-colorbar axis for plotted finite data and visible rendered content.

    Returns ``(is_data_panel, total_data_artists, finite_data_artists, failure_reason)``.
    """
    total_artists = 0
    finite_artists = 0

    for line in ax.lines:
        if not line.get_visible() or _is_reference_transform(line, ax):
            continue
        total_artists += 1
        if _artist_effective_alpha(line) <= 0.01:
            continue
        try:
            xy = np.asarray(line.get_xydata(), dtype=float)
        except (TypeError, ValueError):
            xy = np.empty((0, 2), dtype=float)
        if xy.ndim == 2 and xy.shape[0] > 0 and xy.shape[1] >= 2:
            n_fin = int((np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])).sum())
            marker = str(line.get_marker() or "None")
            if n_fin >= 2 or (n_fin == 1 and marker not in ("None", "", " ")):
                finite_artists += 1

    for im in ax.images:
        if not im.get_visible():
            continue
        total_artists += 1
        if _artist_effective_alpha(im) <= 0.01:
            continue
        if _array_has_finite_values(im.get_array()):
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
            try:
                offsets = np.asarray(coll.get_offsets(), dtype=float)
            except (TypeError, ValueError):
                offsets = np.empty((0, 2), dtype=float)
            if offsets.ndim == 2 and offsets.shape[0] > 0 and offsets.shape[1] >= 2:
                if (np.isfinite(offsets[:, 0]) & np.isfinite(offsets[:, 1])).any():
                    finite_artists += 1
            continue
        if isinstance(coll, mcollections.QuadMesh):
            if arr is not None and _array_has_finite_values(arr):
                finite_artists += 1
            continue
        paths = coll.get_paths()
        if any(len(p.vertices) >= 2 and np.isfinite(p.vertices).all(axis=1).any() for p in paths):
            finite_artists += 1

    for patch in ax.patches:
        if patch is ax.patch or not patch.get_visible() or _is_reference_transform(patch, ax):
            continue
        total_artists += 1
        if _artist_effective_alpha(patch) <= 0.01:
            continue
        if hasattr(patch, "get_width") and hasattr(patch, "get_height"):
            try:
                w_val = float(patch.get_width())
                h_val = float(patch.get_height())
                x_val = float(patch.get_x())
                y_val = float(patch.get_y())
            except (TypeError, ValueError):
                continue
            if (
                np.isfinite(w_val)
                and np.isfinite(h_val)
                and np.isfinite(x_val)
                and np.isfinite(y_val)
                and (abs(w_val) > 0.0 or abs(h_val) > 0.0)
            ):
                finite_artists += 1
        else:
            verts = np.asarray(patch.get_path().vertices, dtype=float)
            if verts.ndim == 2 and verts.shape[0] >= 2 and np.isfinite(verts).all():
                finite_artists += 1

    is_data_panel = bool(ax.axison or getattr(ax, "_brainplot_is_topomap", False) or total_artists > 0)
    if not is_data_panel:
        return False, total_artists, finite_artists, None

    if finite_artists == 0:
        reason = "no_data_artists" if total_artists == 0 else "all_non_finite_or_invisible_artists"
        return True, total_artists, finite_artists, reason

    # Raster interior check: catch invisible (e.g. white-on-white), out-of-range, or constant-fill renders.
    if rgba_buf is not None and rgba_buf.ndim == 3 and rgba_buf.shape[0] > 10 and rgba_buf.shape[1] > 10:
        h_px, w_px = rgba_buf.shape[:2]
        bb = ax.get_window_extent(renderer=renderer)
        x0 = max(0, min(w_px, int(np.ceil(bb.x0)) + 2))
        x1 = max(0, min(w_px, int(np.floor(bb.x1)) - 2))
        y_top = max(0, min(h_px, h_px - int(np.floor(bb.y1)) + 2))
        y_bot = max(0, min(h_px, h_px - int(np.ceil(bb.y0)) - 2))
        if (x1 - x0) >= 8 and (y_bot - y_top) >= 8:
            interior = rgba_buf[y_top:y_bot, x0:x1, :]
            if interior.size > 0 and bool(np.all(interior == interior[0, 0])):
                return True, total_artists, finite_artists, "zero_visual_content_in_axes"

    return True, total_artists, finite_artists, None


def _visible_legend_texts(leg) -> list[str]:
    if leg is None or not leg.get_visible():
        return []
    return [t.get_text().strip() for t in leg.get_texts() if t.get_visible() and (t.get_text() or "").strip()]


def _legend_covers_labels(required_labels: list[str], legend_labels: set[str]) -> bool:
    if not legend_labels:
        return False
    lowered_leg = [s.lower() for s in legend_labels]
    for req in required_labels:
        r = req.strip().lower()
        if not r:
            continue
        if not any(r == lg or r in lg or lg in r for lg in lowered_leg):
            return False
    return True


def _distinct_colored_data_curves(ax, bg_hex: str) -> int:
    """Count distinct non-neutral colored multi-point data curves on an axis (excluding butterfly plots)."""
    if getattr(ax, "_brainplot_is_topomap", False):
        return 0
    bg_rgb = mcolors.to_rgb(bg_hex)
    data_lines = [
        line
        for line in ax.lines
        if line.get_visible() and not _is_reference_transform(line, ax) and _artist_effective_alpha(line) > 0.01
    ]
    # Butterfly / dense spaghetti plots (> 12 traces) are not expected to carry per-trace legends.
    if len(data_lines) < 2 or len(data_lines) > 12:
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
    return len(colors)


def _extract_panel_series_palettes(
    fig, cbar_ids: set[int], bg_hex: str, ax_index_map: dict[int, str]
) -> list[tuple[str, list[str], bool]]:
    """Extract per-panel distinct categorical series hex colors and redundant-encoding status."""
    bg_rgb = mcolors.to_rgb(bg_hex)
    panel_palettes: list[tuple[str, list[str], bool]] = []

    for ax in fig.axes:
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
    is_free_aspect = bool(
        free_aspect
        or (mode == "ppt")
        or spec.get("free_aspect")
        or (spec.get("mode") == "ppt")
        or getattr(fig, "_brainplot_ppt_free_aspect", False)
    )
    resolved_plugin_name = plugin or getattr(fig, "_brainplot_plugin", None)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_box = mtransforms.Bbox.from_bounds(0, 0, fig.get_figwidth() * fig.dpi, fig.get_figheight() * fig.dpi)
    ax_index_map = {id(ax): i for i, ax in enumerate(fig.axes)}
    cbar_ids = _colorbar_axis_ids(fig)
    rgba_buf = None
    buf_fn = getattr(fig.canvas, "buffer_rgba", None) or getattr(renderer, "buffer_rgba", None)
    if callable(buf_fn):
        try:
            rgba_buf = np.asarray(buf_fn())
        except (AttributeError, RuntimeError, ValueError):
            rgba_buf = None
    checks: list[QACheck] = []

    # 1. Canvas clipping & text overlap across ALL axes (including manual-mm inset/topo axes)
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

    # 1b. Legend bounding-box clipping check
    legend_clips: list[dict] = []
    for ax in fig.axes:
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

    # 1c. Topomap circularity check (hard gate across all entrypoints)
    topo_axes = [ax for ax in fig.axes if ax.get_visible() and getattr(ax, "_brainplot_is_topomap", False)]
    if topo_axes:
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

    # 1c-2. Blank / empty / all-NaN data-panel check (hard gate)
    visible_non_cbar_axes = [ax for ax in fig.axes if ax.get_visible() and id(ax) not in cbar_ids]
    data_panel_axes = []
    empty_data_diags: list[dict] = []
    if not visible_non_cbar_axes:
        empty_data_diags.append({"panel_id": "figure", "reason": "no_visible_axes"})
    else:
        for ax in visible_non_cbar_axes:
            is_dp, n_tot, n_fin, reason = _inspect_axis_data_content(ax, renderer, rgba_buf)
            if is_dp:
                data_panel_axes.append(ax)
                if reason is not None:
                    empty_data_diags.append(
                        {
                            "panel_id": _panel_id_for_axis(ax, ax_index_map),
                            "reason": reason,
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

    # 1d. Required legend check across single-panel, multi-panel, and multi-condition figures
    fig_legend_labels: set[str] = set()
    for leg in getattr(fig, "legends", []):
        fig_legend_labels.update(_visible_legend_texts(leg))
    ax_legend_labels: dict[int, list[str]] = {}
    for ax in fig.axes:
        if ax.get_visible():
            entries = _visible_legend_texts(ax.get_legend())
            if entries:
                ax_legend_labels[id(ax)] = entries
    all_visible_legend_labels: set[str] = set(fig_legend_labels)
    for entries in ax_legend_labels.values():
        all_visible_legend_labels.update(entries)
    has_any_visible_legend = len(all_visible_legend_labels) > 0

    bg_hex_for_leg = mcolors.to_hex(_canvas_base_rgb(fig, spec))
    visible_text_set = {snippet.strip().lower() for snippet, *_ in boxes if snippet.strip()}
    missing_leg_panels: list[dict] = []
    for ax in visible_non_cbar_axes:
        _handles, labels = ax.get_legend_handles_labels()
        clean_labels = list(dict.fromkeys(lbl for lbl in labels if lbl and not str(lbl).startswith("_")))
        if len(clean_labels) >= 2:
            own_entries = ax_legend_labels.get(id(ax), [])
            own_ok = len(own_entries) >= 2 and (
                len(own_entries) >= len(clean_labels) or _legend_covers_labels(clean_labels, set(own_entries))
            )
            shared_ok = _legend_covers_labels(clean_labels, all_visible_legend_labels)
            inline_labels = [
                str(s).strip() for s in getattr(ax, "_brainplot_inline_legend_labels", ()) if str(s).strip()
            ]
            inline_ok = (
                len(inline_labels) >= len(clean_labels)
                and all(lbl.lower() in visible_text_set for lbl in inline_labels)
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
        elif len(data_panel_axes) >= 2 and not has_any_visible_legend:
            n_colored = _distinct_colored_data_curves(ax, bg_hex_for_leg)
            if n_colored >= 2:
                missing_leg_panels.append(
                    {
                        "panel_id": _panel_id_for_axis(ax, ax_index_map),
                        "reason": "unlabeled_multi_series_in_multipanel",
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

    # 1e. Required colorbar check for scalar-mappable axes (QuadMesh, 2D AxesImage, ContourSet)
    all_fig_axes = list(fig.axes)
    for ax in list(fig.axes):
        all_fig_axes.extend(getattr(ax, "child_axes", ()))
    has_figure_colorbar = any(ax.get_visible() and id(ax) in cbar_ids for ax in all_fig_axes)
    missing_cbar_panels: list[dict] = []
    if not has_figure_colorbar:
        for ax in fig.axes:
            if not ax.get_visible() or id(ax) in cbar_ids:
                continue
            if getattr(ax, "_brainplot_colorbar_optional", False):
                continue
            if _axis_has_scalar_mappable(ax):
                missing_cbar_panels.append({"panel_id": _panel_id_for_axis(ax, ax_index_map)})
    if missing_cbar_panels:
        checks.append(
            QACheck(
                check_id="missing_colorbar",
                panel_id=missing_cbar_panels[0]["panel_id"] if len(missing_cbar_panels) == 1 else "figure",
                severity="FAIL",
                observed=f"{len(missing_cbar_panels)} scalar-mapped panel(s) without colorbar",
                expected="colorbar present for scalar-mapped QuadMesh/AxesImage/ContourSet panels",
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
                expected="colorbar present for scalar-mapped QuadMesh/AxesImage/ContourSet panels",
                fix="none",
                status="ok",
            )
        )

    # 1f. Text-vs-background WCAG contrast check (hard gate < 3.0)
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

    # 2. Physical size & SVG editable text verification (if artifacts already written)
    tight_export = bool(spec.get("tight_export", False))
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
            import matplotlib.image as mpimg

            arr = mpimg.imread(png_path)
            export_dpi = float(dpi) if dpi is not None else float(fig.dpi)
            exp_w = round(w_mm * MM * export_dpi)
            exp_h = round(h_mm * MM * export_dpi)
            obs_h, obs_w = arr.shape[0], arr.shape[1]
            if not tight_export and (abs(obs_w - exp_w) > 4 or abs(obs_h - exp_h) > 4):
                checks.append(
                    QACheck(
                        check_id="physical_png_size",
                        panel_id="export",
                        severity="FAIL",
                        observed=f"{obs_w}x{obs_h} px",
                        expected=f"~{exp_w}x{exp_h} px ({w_mm:.1f}x{h_mm:.1f} mm @ {export_dpi:g} dpi)",
                        fix="check savefig bbox_inches=None",
                        status="needs_fix",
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
            needs_text = len(texts) > 0
            ok_svg = has_text or not needs_text
            checks.append(
                QACheck(
                    check_id="svg_editable_text",
                    panel_id="export",
                    severity="PASS" if ok_svg else "FAIL",
                    observed="editable <text> present"
                    if has_text
                    else ("no visible text in figure" if not needs_text else "no <text> elements found"),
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
            from PIL import Image

            with Image.open(p) as im:
                obs_w, obs_h = im.size
                comp = im.info.get("compression", "")
            exp_w = round(w_mm * MM * fig.dpi)
            exp_h = round(h_mm * MM * fig.dpi)
            ok_size = tight_export or (abs(obs_w - exp_w) <= 4 and abs(obs_h - exp_h) <= 4)
            checks.append(
                QACheck(
                    check_id="tiff_artifact",
                    panel_id="export",
                    severity="PASS" if ok_size else "FAIL",
                    observed=f"{obs_w}x{obs_h} px ({comp})",
                    expected=f"~{exp_w}x{exp_h} px (tiff_lzw)" if not tight_export else "valid tight-cropped TIFF",
                    fix="none" if ok_size else "check savefig bbox_inches=None",
                    status="ok" if ok_size else "needs_fix",
                )
            )

    # 2b. Default CVD / grayscale palette accessibility check (runs automatically unless disabled)
    if spec.get("check_palette", True):
        bg_hex = mcolors.to_hex(_canvas_base_rgb(fig, spec))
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
                    severity="PASS" if audit["passed"] else "FAIL",
                    observed=f"palette={audit['palette']} cvd_safe={audit['cvd_safe']} gray_safe={audit['grayscale_safe']}",
                    expected="CVD-safe palette or redundant linestyle/marker encoding",
                    fix="; ".join(audit["recommendations"]) if audit["recommendations"] else "none",
                    status="ok" if audit["passed"] else "needs_fix",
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
                        low_bg = any(c < 3.0 for c in audit.get("bg_contrasts", []))
                        severe_rg = (
                            not redundant
                            and min(
                                audit["min_delta_e"].get("deuteranopia", 99.0),
                                audit["min_delta_e"].get("protanopia", 99.0),
                            )
                            < 7.4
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
                            severity="FAIL",
                            observed=f"{len(failed_panels)} panel(s) failed palette accessibility (max {total_series} series)",
                            expected="CVD-safe palette or redundant linestyle/marker encoding",
                            fix="; ".join(dict.fromkeys(recs)) if recs else "use a CVD-safe palette",
                            status="needs_fix",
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
                        severity="PASS" if audit["passed"] else "FAIL",
                        observed=f"palette={audit['palette']} cvd_safe={audit['cvd_safe']} gray_safe={audit['grayscale_safe']}",
                        expected="CVD-safe palette or redundant linestyle/marker encoding",
                        fix="; ".join(audit["recommendations"]) if audit["recommendations"] else "none",
                        status="ok" if audit["passed"] else "needs_fix",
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
        "fail_count": n_fail,
        "warn_count": n_warn,
        "checks": [c.to_dict() for c in checks],
    }


def _apply_targeted_figure_repairs(fig, qa: dict) -> list[str]:
    """Apply non-destructive presentation-only fixes for stubborn x-tick overlaps or clipped long titles."""
    actions: list[str] = []
    by_id = {c["check_id"]: c for c in qa.get("checks", [])}
    ax_by_pid = {(getattr(ax, "_brainplot_panel_id", None) or f"panel_{i}"): ax for i, ax in enumerate(fig.axes)}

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


def auto_repair_layout(render_fn, spec: dict, preset_name: str = "brain-paper", max_rounds: int = 3):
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
        qa = evaluate_figure(fig, spec=spec, preset_name=preset_name)
        if qa["fail_count"] == 0:
            break

        # First try targeted in-place presentation fixes (e.g., rotating overlapping x-ticks, wrapping clipped titles)
        targeted = _apply_targeted_figure_repairs(fig, qa)
        if targeted:
            qa = evaluate_figure(fig, spec=spec, preset_name=preset_name)
            repairs.append({"round": rnd + 1, "actions": targeted, "overrides": dict(overrides)})
            if qa["fail_count"] == 0:
                break

        failed_ids = {c["check_id"] for c in qa["checks"] if c["severity"] == "FAIL"}
        step_actions = []
        if {"canvas_clip", "text_overlap", "legend_clip"} & failed_ids:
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
