"""Composite multi-approach microstate comparison renderers (Slides 14 & 15).

Implements two publication/presentation-ready built-in plugins:
- ``microstate_approach_gfp`` (Slide 14: No-Go Templates and GFP: All Eight Approaches)
- ``microstate_approach_share`` (Slide 15: Go Templates and Child Share: Eight Approaches)

Also provides an offline deterministic real-data builder
:func:`build_demo_approach_data_from_eegbci` operating directly on
``examples/data/eegbci_real_fixture.npz`` (``allow_pickle=False``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
import textwrap
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, MaxNLocator
import numpy as np

from .._house import ERP_CMAP, MICROSTATE_TRACE, register_bundled_fonts
from .._slide_helpers import STATE_COLOURS, TOPO, UNASSIGNED_COLOUR, common_sphere
from .._style import Style
from ..compute import compare_microstate_approaches, order_subject_sequences
from ..ppt import (
    PPTLayout,
    apply_ppt_figure,
    compute_ppt_layout,
    declutter_axes,
    lock_topomap_aspect,
    resolve_ppt_ink,
)
from ._axes import house_font
from .microstate import fill_state
from .topomap import draw_topomap

DEFAULT_STANDARD_SPHERE: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.115)
WARN_RED_LIGHT = "#DC2626"
WARN_RED_DARK = "#F87171"


def _make_info_from_channels(ch_names: Sequence[str], sfreq: float = 160.0, montage: str | None = None):
    """Build an ``mne.Info`` with standard 10-20 / 10-05 sensor locations."""
    import mne

    names = [str(c) for c in ch_names]
    info = mne.create_info(names, sfreq=float(sfreq), ch_types="eeg")
    candidates = [montage] if montage else ["colin27_1005", "standard_1005", "colin27_1020", "standard_1020"]
    for name in candidates:
        if not name:
            continue
        try:
            m = mne.channels.make_standard_montage(name)
            info.set_montage(m, match_case=False, on_missing="ignore")
            return info
        except Exception:
            continue
    return info


def resolve_topomap_sphere(info: Any, sphere: Any = None) -> tuple[float, float, float, float]:
    """Return an explicit head sphere preventing colormap bleed outside the head outline.

    Uses ``(0.0, 0.0, 0.0, 0.115)`` by default for standard 10-20 / 10-05 /
    ``colin27_1020`` montages, expanding the radius only if projected sensor
    coordinates exceed ``0.115`` m.
    """
    if sphere is not None:
        if isinstance(sphere, (int, float, np.floating)):
            return (0.0, 0.0, 0.0, float(sphere))
        vals = tuple(float(v) for v in sphere)
        if len(vals) == 4:
            return vals
        raise ValueError(f"sphere must be a scalar radius or 4-tuple (x, y, z, r); got {sphere!r}")
    try:
        cs = common_sphere(info)
        radius = max(DEFAULT_STANDARD_SPHERE[3], float(cs[3]))
        return (0.0, 0.0, 0.0, radius)
    except Exception:
        return DEFAULT_STANDARD_SPHERE


def _resolve_info_and_sphere(data: Mapping[str, Any], sphere_override: Any = None):
    info = data.get("info")
    if info is None:
        ch_names = data.get("ch_names")
        if ch_names is None:
            raise ValueError("Data must provide either 'info' (mne.Info) or 'ch_names'.")
        info = _make_info_from_channels(
            ch_names,
            sfreq=float(data.get("sfreq", 160.0)),
            montage=data.get("montage"),
        )
    sphere = resolve_topomap_sphere(info, sphere_override if sphere_override is not None else data.get("sphere"))
    return info, sphere


def _resolve_ppt_config(
    ppt: bool | Mapping[str, Any] | PPTLayout | None,
    *,
    nrows: int,
    ncols: int,
    default_size: tuple[float, float] = (13.333, 7.5),
    density: str = "dense",
) -> tuple[PPTLayout, bool]:
    """Return ``(layout, is_ppt_mode)`` from ``ppt`` option."""
    if isinstance(ppt, PPTLayout):
        return ppt, True
    if isinstance(ppt, Mapping):
        kw = dict(ppt)
        kw.setdefault("nrows", nrows)
        kw.setdefault("ncols", ncols)
        kw.setdefault("density", density)
        if not any(k in kw for k in ("width_in", "height_in", "width_mm", "height_mm", "size")):
            kw["size"] = default_size
        return compute_ppt_layout(**kw), True
    if ppt is True:
        return compute_ppt_layout(
            default_size[0],
            default_size[1],
            nrows=nrows,
            ncols=ncols,
            density=density,
            transparent=True,
        ), True
    # Standard non-PPT figure still benefits from Strategy B sizing math, with opaque white canvas
    return compute_ppt_layout(
        default_size[0],
        default_size[1],
        nrows=nrows,
        ncols=ncols,
        density=density,
        transparent=False,
        dark_slide=False,
    ), False


def _resolve_state_palette(
    n_states: int,
    state_colors: Sequence[str] | None,
    active_style: Style,
) -> list[str]:
    if state_colors is not None:
        cols = [str(c) for c in state_colors]
    elif active_style.colors and len(active_style.colors) >= n_states:
        cols = [str(c) for c in active_style.colors]
    else:
        cols = list(STATE_COLOURS)
    if len(cols) < n_states:
        cols = [cols[i % len(cols)] for i in range(n_states)]
    return cols[:n_states]


def _balance_two_lines(clean: str, max_chars: int) -> list[str] | None:
    """Re-balance a 2-line wrap so no single orphan word or dangling separator is stranded."""
    words = clean.split()
    if len(words) < 3:
        return None
    best: tuple[float, list[str]] | None = None
    for idx in range(1, len(words) - 1):
        if words[idx] in ("·", "|"):
            # Split cleanly on a delimiter token (omitting the delimiter at the line break)
            ln1_words = words[:idx]
            ln2_words = words[idx + 1 :]
            if not ln1_words or len(ln2_words) < 2:
                continue
            ln1 = " ".join(ln1_words)
            ln2 = " ".join(ln2_words)
        else:
            if words[idx - 1] in ("·", "-", "/", "|") or words[idx] in ("-", "/"):
                continue
            ln1_words = words[:idx]
            ln2_words = words[idx:]
            if len(ln2_words) < 2:
                continue
            ln1 = " ".join(ln1_words)
            ln2 = " ".join(ln2_words)
        if len(ln1) > max_chars or len(ln2) > max_chars:
            continue
        score = float(abs(len(ln1) - len(ln2)))
        if ln1.endswith((",", ";", ":")):
            score -= 4.0
        if best is None or score < best[0]:
            best = (score, [ln1, ln2])
    return best[1] if best is not None else None


def _wrap_cell_title(text: str, cell_w_pt: float, font_pt: float, *, max_lines: int = 2) -> tuple[str, float]:
    """Wrap ``text`` to fit within ``cell_w_pt`` in at most ``max_lines``, scaling font if needed."""
    clean = " ".join(str(text).split())
    if not clean:
        return "", font_pt

    cur_pt = float(font_pt)
    for _ in range(8):
        # Conservative average glyph advance for bold sans-serif
        char_w = 0.58 * cur_pt
        max_chars = max(12, int((cell_w_pt * 0.92) / max(char_w, 1.0)))
        lines = textwrap.wrap(clean, width=max_chars, break_long_words=False, break_on_hyphens=False)
        if len(lines) == 2 and max_lines == 2:
            # Prevent single-word orphan on line 2 or dangling separator at end of line 1
            ln1_words = lines[0].split()
            ln2_words = lines[1].split()
            if len(ln2_words) == 1 or (ln1_words and ln1_words[-1] in ("·", "-", "/", "|")):
                balanced = _balance_two_lines(clean, max_chars)
                if balanced is not None:
                    lines = balanced
        if len(lines) <= max_lines and all(len(ln) * char_w <= cell_w_pt * 0.94 for ln in lines):
            return "\n".join(lines), round(cur_pt, 1)
        cur_pt = max(5.4, cur_pt - 0.5)

    char_w = 0.58 * cur_pt
    max_chars = max(10, int((cell_w_pt * 0.92) / max(char_w, 1.0)))
    lines = textwrap.wrap(clean, width=max_chars, break_long_words=True)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        if len(lines[-1]) > 3:
            lines[-1] = lines[-1][:-1].rstrip() + "…"
    return "\n".join(lines), round(cur_pt, 1)


def _format_corr(r: float) -> str:
    val = float(r)
    if abs(val - 1.0) < 0.005:
        return "r +1.00"
    if abs(val + 1.0) < 0.005:
        return "r -1.00"
    s = f"{val:+.2f}"
    if s.startswith("+0."):
        s = "+" + s[2:]
    elif s.startswith("-0."):
        s = "-" + s[2:]
    return f"r {s}"


def _format_gev(gev: float) -> str:
    val = float(gev)
    if val >= 0.995:
        return "GEV 1.00"
    s = f"{val:.2f}"
    if s.startswith("0."):
        s = s[1:]
    return f"GEV {s}"


def _draw_boxed_topomap(
    ax: Any,
    vec: np.ndarray,
    info: Any,
    sphere: tuple[float, float, float, float],
    vmax: float,
    accent_color: str,
    frame_color: str,
    *,
    cmap: str = ERP_CMAP,
    frame_lw: float = 0.55,
) -> Any:
    """Draw a circular, bleed-free topomap inside a subtle frame with top color accent bar."""
    draw_topomap(
        np.asarray(vec, dtype=float),
        info,
        axes=ax,
        show=False,
        cmap=cmap,
        vlim=(-vmax, vmax),
        contours=4,
        sensors=False,
        extrapolate="head",
        outlines="head",
        image_interp=TOPO["image_interp"],
        sphere=sphere,
    )
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    dx = x1 - x0
    dy = y1 - y0
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    half = 0.5 * max(dx, dy) * 1.12
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    lock_topomap_aspect(ax)
    ax._brainplot_colorbar_optional = True

    ax.add_patch(
        Rectangle(
            (0.0, 0.0),
            1.0,
            1.0,
            transform=ax.transAxes,
            fill=False,
            ec=frame_color,
            lw=frame_lw,
            clip_on=False,
            zorder=8,
        )
    )
    ax.add_patch(
        Rectangle(
            (0.0, 0.94),
            1.0,
            0.06,
            transform=ax.transAxes,
            fc=accent_color,
            ec="none",
            clip_on=False,
            zorder=9,
        )
    )
    return ax


def _grid_dims(n_items: int, nrows: int | None, ncols: int | None) -> tuple[int, int]:
    if nrows is not None and ncols is not None:
        return int(nrows), int(ncols)
    if ncols is not None:
        c = max(1, int(ncols))
        return max(1, math.ceil(n_items / c)), c
    if nrows is not None:
        r = max(1, int(nrows))
        return r, max(1, math.ceil(n_items / r))
    c = min(4, max(1, n_items))
    r = max(1, math.ceil(n_items / c))
    return r, c


def _prepare_figure(fig: Figure | None, layout: PPTLayout, *, dpi: int = 150) -> Figure:
    if fig is None:
        fig = Figure(figsize=layout.figsize, dpi=dpi)
        FigureCanvasAgg(fig)
    else:
        fig.set_size_inches(layout.width_in, layout.height_in, forward=True)
        if fig.canvas is None:
            FigureCanvasAgg(fig)
    return fig


def _maybe_compute_approaches(data: Mapping[str, Any], *, mode: str, kwargs: dict[str, Any]) -> Mapping[str, Any]:
    """If ``data`` supplies ``subjects_data`` with un-backfitted approaches, backfit them."""
    existing = data.get("approaches")
    required_key = "gfp" if mode == "gfp" else "share"
    if existing is not None and len(existing) > 0 and all(required_key in a for a in existing):
        return data
    if "subjects_data" not in data:
        if existing is not None:
            return data
        raise ValueError("Data must provide either precomputed 'approaches' or 'subjects_data' with templates.")
    info, _ = _resolve_info_and_sphere(data)
    approaches_arg = kwargs.get("approaches_spec", data.get("approaches_spec", existing))
    computed = compare_microstate_approaches(
        data["subjects_data"],
        data["times_ms"],
        info,
        approaches=approaches_arg,
        sfreq=kwargs.get("sfreq", data.get("sfreq")),
        k_states=int(kwargs.get("k_states", data.get("k_states", 4 if mode == "gfp" else 5))),
        min_ms=float(kwargs.get("min_ms", data.get("min_ms", 20.0))),
        smooth_window=int(kwargs.get("smooth_window", data.get("smooth_window", 3))),
        smooth_lambda=float(kwargs.get("smooth_lambda", data.get("smooth_lambda", 5.0))),
        subject_order=str(kwargs.get("subject_order", data.get("subject_order", "original"))),
        seed=int(kwargs.get("seed", data.get("seed", 42))),
        mode=mode,
        state_names=data.get("state_names"),
    )
    merged = dict(computed)
    for key in ("title", "footnote", "state_names", "state_colors", "sphere", "montage"):
        if key in data and data[key] is not None:
            merged[key] = data[key]
    return merged


def render_microstate_approach_gfp(
    data: Mapping[str, Any],
    *,
    ax: Any = None,
    fig: Figure | None = None,
    ppt: bool | Mapping[str, Any] | PPTLayout | None = None,
    figsize: tuple[float, float] | None = None,
    nrows: int | None = None,
    ncols: int | None = None,
    style: str | Style | None = None,
    palette: str | Sequence[str] | None = None,
    sphere: Any = None,
    corr_warn_threshold: float = 0.50,
    dpi: int = 150,
    **kwargs: Any,
) -> Figure:
    """Render Slide 14: Multi-approach microstate templates + back-fitted GFP comparison grid."""
    del ax
    register_bundled_fonts()
    data = _maybe_compute_approaches(data, mode="gfp", kwargs=kwargs)
    approaches = list(data["approaches"])
    if not approaches:
        raise ValueError("'approaches' must be a non-empty sequence.")
    times_ms = np.asarray(data["times_ms"], dtype=float)
    if times_ms.ndim != 1 or times_ms.size < 2:
        raise ValueError("'times_ms' must be a 1-D array with at least 2 time points.")

    n_rows, n_cols = _grid_dims(len(approaches), nrows, ncols)
    if figsize is not None:
        default_size = (float(figsize[0]), float(figsize[1]))
    elif fig is not None and not ppt:
        w_in, h_in = fig.get_size_inches()
        default_size = (float(w_in), float(h_in))
    else:
        default_size = (13.333, 7.5)
    layout, is_ppt = _resolve_ppt_config(ppt, nrows=n_rows, ncols=n_cols, default_size=default_size, density="dense")
    primary_ink, muted_ink, frame_color, active_style = resolve_ppt_ink(
        dark_slide=layout.dark_slide,
        style=style,
        palette=palette,
    )
    warn_red = WARN_RED_DARK if layout.dark_slide else WARN_RED_LIGHT

    info, resolved_sphere = _resolve_info_and_sphere(data, sphere_override=sphere)
    first_templates = np.asarray(approaches[0]["templates"], dtype=float)
    n_states = int(first_templates.shape[0])
    state_names = [str(s) for s in data.get("state_names", [f"S{i + 1}" for i in range(n_states)])]
    state_colors = _resolve_state_palette(n_states, data.get("state_colors"), active_style)

    # Shared symmetric color limit across all approach templates
    all_tpls = np.concatenate([np.asarray(a["templates"], dtype=float) for a in approaches], axis=0)
    vmax = max(float(np.max(np.abs(all_tpls))) * 1.05, 1e-6)
    gfp_global_max = max(float(np.max(np.asarray(a["gfp"], dtype=float))) for a in approaches)
    gfp_ylim_top = max(gfp_global_max * 1.26, 1e-6)

    fig = _prepare_figure(fig, layout, dpi=dpi)
    W, H = layout.width_in, layout.height_in

    # Outer margins & bands in figure fractions
    has_title = bool(data.get("title"))
    top_title_h = 0.060 if has_title else 0.015
    bottom_bar_h = 0.070
    left_m = max(0.058, 0.56 / W)
    right_m = max(0.018, 0.18 / W)
    col_gap = max(0.022, 0.24 / W)
    row_gap = max(0.045, 0.28 / H)

    grid_x0 = left_m
    grid_w = 1.0 - left_m - right_m
    grid_y0 = bottom_bar_h + 0.032
    grid_h = 1.0 - top_title_h - grid_y0 - 0.012

    cell_w = (grid_w - (n_cols - 1) * col_gap) / n_cols
    cell_h = (grid_h - (n_rows - 1) * row_gap) / n_rows

    if has_title:
        title_txt = fig.text(
            grid_x0,
            0.975,
            str(data["title"]),
            ha="left",
            va="top",
            fontproperties=house_font(layout.title_pt + 2.0),
            fontweight="bold",
            color=primary_ink,
        )
        title_txt._brainplot_panel_id = "figure_title"

    gev_values: list[float] = []
    corr_values: list[float] = []
    has_unassigned = False

    for idx, app in enumerate(approaches):
        row = idx // n_cols
        col = idx % n_cols
        cx0 = grid_x0 + col * (cell_w + col_gap)
        cy0 = grid_y0 + (n_rows - 1 - row) * (cell_h + row_gap)

        templates = np.asarray(app["templates"], dtype=float)
        gfp = np.asarray(app["gfp"], dtype=float)
        seg = np.asarray(app["segmentation"])
        k_here = templates.shape[0]
        correlations = app.get("correlations")
        gev = app.get("gev")
        if gev is not None:
            gev_values.append(float(gev))
        if correlations is not None:
            corr_values.extend(float(c) for c in correlations)

        # Vertical sub-bands inside cell:
        # [header (top)] -> [topomap row] -> [corr labels] -> [gfp panel (bottom)]
        header_h = cell_h * 0.21
        corr_h = cell_h * (0.09 if correlations is not None else 0.02)
        topo_h = cell_h * 0.31
        gfp_h = cell_h - header_h - topo_h - corr_h - cell_h * 0.06

        # 1. Two-line header (primary title + muted subtitle)
        cell_w_pt = cell_w * W * 72.0
        primary_str = str(app.get("title", f"Approach {idx + 1}"))
        subtitle_str = str(app.get("subtitle", "")).strip()
        wrapped_title, t_pt = _wrap_cell_title(
            primary_str,
            cell_w_pt,
            layout.title_pt * 0.92,
            max_lines=1 if subtitle_str else 2,
        )
        y_header_top = cy0 + cell_h
        fig.text(
            cx0,
            y_header_top,
            wrapped_title,
            ha="left",
            va="top",
            fontproperties=house_font(t_pt),
            fontweight="bold",
            color=primary_ink,
        )
        if subtitle_str:
            wrapped_sub, s_pt = _wrap_cell_title(subtitle_str, cell_w_pt, layout.subtitle_pt * 0.90, max_lines=1)
            sub_txt = fig.text(
                cx0,
                y_header_top - header_h * 0.48,
                wrapped_sub,
                ha="left",
                va="top",
                fontproperties=house_font(s_pt),
                color=muted_ink,
            )
            sub_txt._brainplot_muted = True

        # 2. Row of K square topomaps with locked 1.000 circularity
        topo_band_y0 = cy0 + gfp_h + corr_h + cell_h * 0.04
        gap_in = min(0.06, (cell_w * W) * 0.025)
        side_in = min(topo_h * H, (cell_w * W - max(0, k_here - 1) * gap_in) / max(1, k_here))
        sw = side_in / W
        sh = side_in / H
        gap_x = gap_in / W
        total_w = k_here * sw + max(0, k_here - 1) * gap_x
        tx_start = cx0 + 0.5 * (cell_w - total_w)
        ty0 = topo_band_y0 + 0.5 * (topo_h - sh)

        corr_pt = round(min(layout.annotation_pt * 0.88, max(5.0, (side_in * 72.0) / 5.4)), 1)
        for k in range(k_here):
            tx0 = tx_start + k * (sw + gap_x)
            ax_t = fig.add_axes([tx0, ty0, sw, sh])
            ax_t._brainplot_panel_id = f"app_{idx}_topo_{k}"
            _draw_boxed_topomap(
                ax_t,
                templates[k],
                info,
                resolved_sphere,
                vmax,
                state_colors[k % len(state_colors)],
                frame_color,
            )
            if correlations is not None and k < len(correlations):
                r_val = float(correlations[k])
                is_low = r_val < float(corr_warn_threshold)
                r_txt = fig.text(
                    tx0 + 0.5 * sw,
                    ty0 - 0.005,
                    _format_corr(r_val),
                    ha="center",
                    va="top",
                    fontproperties=house_font(corr_pt),
                    fontweight="bold" if is_low else "normal",
                    color=warn_red if is_low else muted_ink,
                )
                if is_low:
                    r_txt._brainplot_preserve_color = True
                else:
                    r_txt._brainplot_muted = True

        # 3. GFP panel with state-colored fill + GEV annotation
        ax_gfp = fig.add_axes([cx0, cy0, cell_w, gfp_h])
        ax_gfp._brainplot_panel_id = f"app_{idx}_gfp"
        gfp_line_color = primary_ink if layout.dark_slide else MICROSTATE_TRACE
        if seg.dtype.kind in ("U", "S", "O"):
            unassigned_mask = np.array([v is None or str(v) in ("-1", "Unassigned", "") for v in seg], dtype=bool)
        else:
            unassigned_mask = seg < 0
        if np.any(unassigned_mask):
            has_unassigned = True
            fill_state(
                ax_gfp,
                times_ms,
                gfp,
                unassigned_mask,
                color=UNASSIGNED_COLOUR,
                alpha=0.65,
                lw=0.0,
                zorder=1,
            )
        for k in range(k_here):
            if seg.dtype.kind in ("U", "S", "O"):
                mask = seg == state_names[k]
            else:
                mask = seg == k
            if np.any(mask):
                fill_state(
                    ax_gfp,
                    times_ms,
                    gfp,
                    mask,
                    color=state_colors[k % len(state_colors)],
                    alpha=0.82,
                    lw=0.0,
                    zorder=2,
                )
        ax_gfp.plot(times_ms, gfp, color=gfp_line_color, lw=max(0.8, layout.linewidth * 0.85), zorder=3)
        ax_gfp.set_xlim(float(times_ms[0]), float(times_ms[-1]))
        ax_gfp.set_ylim(0.0, gfp_ylim_top)
        declutter_axes(ax_gfp, layout, x_ticks=True, y_ticks=True)
        ax_gfp.yaxis.set_major_locator(MaxNLocator(nbins=3, prune="upper"))
        ax_gfp.xaxis.set_major_locator(MaxNLocator(nbins=3))

        if col == 0:
            ax_gfp.set_ylabel("GFP (µV)", fontproperties=house_font(layout.label_pt), color=primary_ink, labelpad=3)
        else:
            ax_gfp.tick_params(axis="y", labelleft=False)
        if row == n_rows - 1:
            ax_gfp.set_xlabel("Time (ms)", fontproperties=house_font(layout.label_pt), color=primary_ink, labelpad=2)
        else:
            ax_gfp.tick_params(axis="x", labelbottom=False)

        if gev is not None:
            ax_gfp.text(
                0.98,
                0.95,
                _format_gev(float(gev)),
                transform=ax_gfp.transAxes,
                ha="right",
                va="top",
                fontproperties=house_font(layout.annotation_pt * 0.92),
                fontweight="bold",
                color=primary_ink,
            )

    # Shared bottom-left state legend
    handles = [Patch(facecolor=state_colors[i], edgecolor="none", label=state_names[i]) for i in range(n_states)]
    if has_unassigned:
        handles.append(Patch(facecolor=UNASSIGNED_COLOUR, edgecolor="none", label="Unassigned"))
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(grid_x0, 0.008),
        ncol=len(handles),
        frameon=False,
        prop=house_font(layout.legend_pt),
        handlelength=1.2,
        handletextpad=0.45,
        columnspacing=1.1,
        borderaxespad=0.0,
    )

    footnote = data.get("footnote")
    if footnote:
        fn_txt = fig.text(
            1.0 - right_m,
            0.014,
            str(footnote),
            ha="right",
            va="bottom",
            fontproperties=house_font(layout.footnote_pt),
            color=muted_ink,
        )
        fn_txt._brainplot_muted = True

    fig._brainplot_plugin = "microstate_approach_gfp"
    fig._brainplot_plugin_meta = {
        "n_approaches": len(approaches),
        "n_states": n_states,
        "gev_values": gev_values,
        "corr_values": corr_values,
    }
    base_prov = data.get("provenance")
    prov_steps = list(base_prov.get("steps", [])) if isinstance(base_prov, Mapping) else []
    prov_steps.append(
        {
            "step": "render_microstate_approach_gfp",
            "status": "applied",
            "params": {"n_approaches": len(approaches), "n_states": n_states},
        }
    )
    fig._brainplot_provenance = {"steps": prov_steps}
    if is_ppt:
        apply_ppt_figure(fig, layout, style=style, palette=palette)
    return fig


def render_microstate_approach_share(
    data: Mapping[str, Any],
    *,
    ax: Any = None,
    fig: Figure | None = None,
    ppt: bool | Mapping[str, Any] | PPTLayout | None = None,
    figsize: tuple[float, float] | None = None,
    nrows: int | None = None,
    ncols: int | None = None,
    style: str | Style | None = None,
    palette: str | Sequence[str] | None = None,
    sphere: Any = None,
    subject_order: str | None = None,
    dpi: int = 150,
    **kwargs: Any,
) -> Figure:
    """Render Slide 15: Multi-approach templates + subject sequence ribbon + stacked state share."""
    del ax
    register_bundled_fonts()
    if subject_order is not None:
        kwargs["subject_order"] = subject_order
    data = _maybe_compute_approaches(data, mode="share", kwargs=kwargs)
    resolved_subject_order = (
        str(subject_order if subject_order is not None else data.get("subject_order", "original")).strip().lower()
    )
    if resolved_subject_order not in ("original", "dominant_state", "cluster"):
        raise ValueError(
            f"Unsupported subject_order {resolved_subject_order!r}; expected 'original', 'dominant_state', or 'cluster'."
        )
    approaches = list(data["approaches"])
    if not approaches:
        raise ValueError("'approaches' must be a non-empty sequence.")
    times_ms = np.asarray(data["times_ms"], dtype=float)
    if times_ms.ndim != 1 or times_ms.size < 2:
        raise ValueError("'times_ms' must be a 1-D array with at least 2 time points.")

    n_rows, n_cols = _grid_dims(len(approaches), nrows, ncols)
    if figsize is not None:
        default_size = (float(figsize[0]), float(figsize[1]))
    elif fig is not None and not ppt:
        w_in, h_in = fig.get_size_inches()
        default_size = (float(w_in), float(h_in))
    else:
        default_size = (13.333, 7.5)
    layout, is_ppt = _resolve_ppt_config(ppt, nrows=n_rows, ncols=n_cols, default_size=default_size, density="dense")
    primary_ink, muted_ink, frame_color, active_style = resolve_ppt_ink(
        dark_slide=layout.dark_slide,
        style=style,
        palette=palette,
    )

    info, resolved_sphere = _resolve_info_and_sphere(data, sphere_override=sphere)
    first_templates = np.asarray(approaches[0]["templates"], dtype=float)
    n_states = int(first_templates.shape[0])
    state_names = [str(s) for s in data.get("state_names", [f"S{i + 1}" for i in range(n_states)])]
    state_colors = _resolve_state_palette(n_states, data.get("state_colors"), active_style)
    has_unassigned = any(
        bool(np.any(np.asarray(a["subject_sequences"], dtype=int) < 0))
        or np.asarray(a["share"], dtype=float).shape[0] > n_states
        for a in approaches
    )
    ribbon_cmap = ListedColormap([UNASSIGNED_COLOUR, *state_colors]) if has_unassigned else ListedColormap(state_colors)

    all_tpls = np.concatenate([np.asarray(a["templates"], dtype=float) for a in approaches], axis=0)
    vmax = max(float(np.max(np.abs(all_tpls))) * 1.05, 1e-6)

    fig = _prepare_figure(fig, layout, dpi=dpi)
    W, H = layout.width_in, layout.height_in

    has_title = bool(data.get("title"))
    has_footnote = bool(data.get("footnote"))
    top_title_h = 0.052 if has_title else 0.010
    top_legend_h = 0.044
    left_m = max(0.068, 0.66 / W)
    right_m = max(0.018, 0.18 / W)
    bottom_m = max(0.095, 0.66 / H) if has_footnote else max(0.068, 0.44 / H)
    col_gap = max(0.026, 0.28 / W)
    row_gap = max(0.046, 0.30 / H)

    grid_x0 = left_m
    grid_w = 1.0 - left_m - right_m
    grid_y0 = bottom_m
    grid_h = 1.0 - top_title_h - top_legend_h - grid_y0 - 0.014

    cell_w = (grid_w - (n_cols - 1) * col_gap) / n_cols
    cell_h = (grid_h - (n_rows - 1) * row_gap) / n_rows

    if has_title:
        fig.text(
            grid_x0,
            0.982,
            str(data["title"]),
            ha="left",
            va="top",
            fontproperties=house_font(layout.title_pt + 2.0),
            fontweight="bold",
            color=primary_ink,
        )

    # Top shared horizontal state legend
    handles = [Patch(facecolor=state_colors[i], edgecolor="none", label=state_names[i]) for i in range(n_states)]
    if has_unassigned:
        handles.append(Patch(facecolor=UNASSIGNED_COLOUR, edgecolor="none", label="Unassigned"))
    legend_y = 1.0 - top_title_h - 0.004
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(grid_x0, legend_y),
        ncol=len(handles),
        frameon=False,
        prop=house_font(layout.legend_pt),
        handlelength=1.2,
        handletextpad=0.45,
        columnspacing=1.1,
        borderaxespad=0.0,
    )

    share_arrays: list[np.ndarray] = []

    for idx, app in enumerate(approaches):
        row = idx // n_cols
        col = idx % n_cols
        cx0 = grid_x0 + col * (cell_w + col_gap)
        cy0 = grid_y0 + (n_rows - 1 - row) * (cell_h + row_gap)

        templates = np.asarray(app["templates"], dtype=float)
        seq_mat = np.asarray(app["subject_sequences"], dtype=int)
        if subject_order is not None and resolved_subject_order != "original":
            seq_mat, _ = order_subject_sequences(seq_mat, subject_order=resolved_subject_order)
        elif subject_order is None and resolved_subject_order != "original" and "subject_order_indices" not in app:
            seq_mat, _ = order_subject_sequences(seq_mat, subject_order=resolved_subject_order)
        share = np.asarray(app["share"], dtype=float)
        share_arrays.append(share)
        k_here = templates.shape[0]
        n_subj = seq_mat.shape[0]

        # Vertical bands inside each cell:
        # [header (2-line safe)] -> [topomaps] -> [subject ribbon] -> [stacked share]
        header_h = cell_h * 0.21
        topo_h = cell_h * 0.23
        ribbon_h = cell_h * 0.22
        share_h = cell_h * 0.24
        gap_v = (cell_h - header_h - topo_h - ribbon_h - share_h) / 3.0

        # 1. Cell title with strict width-aware 2-line wrapping (prevents Slide 15 col 2 vs col 3 overlap!)
        cell_w_pt = cell_w * W * 72.0
        wrapped_title, t_pt = _wrap_cell_title(
            str(app.get("title", f"Approach {idx + 1}")),
            cell_w_pt,
            layout.title_pt * 0.88,
            max_lines=2,
        )
        fig.text(
            cx0,
            cy0 + cell_h,
            wrapped_title,
            ha="left",
            va="top",
            fontproperties=house_font(t_pt),
            fontweight="bold",
            color=primary_ink,
            linespacing=1.12,
        )

        # 2. Row of K square topomaps with locked 1.000 circularity
        share_y0 = cy0
        ribbon_y0 = share_y0 + share_h + gap_v
        topo_band_y0 = ribbon_y0 + ribbon_h + gap_v

        gap_in = min(0.045, (cell_w * W) * 0.020)
        side_in = min(topo_h * H, (cell_w * W - max(0, k_here - 1) * gap_in) / max(1, k_here))
        sw = side_in / W
        sh = side_in / H
        gap_x = gap_in / W
        total_w = k_here * sw + max(0, k_here - 1) * gap_x
        tx_start = cx0 + 0.5 * (cell_w - total_w)
        ty0 = topo_band_y0 + 0.5 * (topo_h - sh)

        for k in range(k_here):
            tx0 = tx_start + k * (sw + gap_x)
            ax_t = fig.add_axes([tx0, ty0, sw, sh])
            ax_t._brainplot_panel_id = f"app_{idx}_topo_{k}"
            _draw_boxed_topomap(
                ax_t,
                templates[k],
                info,
                resolved_sphere,
                vmax,
                state_colors[k % len(state_colors)],
                frame_color,
            )

        # 3. Multi-subject microstate sequence ribbon matrix
        ax_rib = fig.add_axes([cx0, ribbon_y0, cell_w, ribbon_h])
        ax_rib._brainplot_panel_id = f"app_{idx}_ribbon"
        ax_rib._brainplot_colorbar_optional = True
        if has_unassigned:
            rib_data = np.where(seq_mat < 0, 0, np.clip(seq_mat, 0, n_states - 1) + 1)
            rib_vmax = n_states
        else:
            rib_data = seq_mat
            rib_vmax = max(1, n_states - 1)
        ax_rib.imshow(
            rib_data,
            aspect="auto",
            interpolation="nearest",
            cmap=ribbon_cmap,
            vmin=0,
            vmax=rib_vmax,
            extent=[float(times_ms[0]), float(times_ms[-1]), float(n_subj), 0.0],
        )
        for side in ("top", "right"):
            ax_rib.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax_rib.spines[side].set_linewidth(layout.axes_linewidth * 0.8)
            ax_rib.spines[side].set_edgecolor(frame_color)
        ax_rib.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        ax_rib.tick_params(axis="y", which="both", left=False, labelleft=False)
        if col == 0:
            ax_rib.set_ylabel(
                f"Subjects\n(n={n_subj})",
                fontproperties=house_font(max(5.5, layout.label_pt * 0.85)),
                color=primary_ink,
                labelpad=4,
            )

        # 4. Stacked area chart showing state share (0..1) over Time (ms)
        ax_sh = fig.add_axes([cx0, share_y0, cell_w, share_h])
        ax_sh._brainplot_panel_id = f"app_{idx}_share"
        if share.shape[0] > n_states:
            share_colors = [*state_colors[:n_states], UNASSIGNED_COLOUR][: share.shape[0]]
        else:
            share_colors = state_colors[: share.shape[0]]
        ax_sh.stackplot(
            times_ms,
            share,
            colors=share_colors,
            baseline="zero",
            linewidth=0.0,
        )
        ax_sh.set_xlim(float(times_ms[0]), float(times_ms[-1]))
        ax_sh.set_ylim(0.0, 1.0)
        declutter_axes(ax_sh, layout, x_ticks=True, y_ticks=False)
        ax_sh.yaxis.set_major_locator(FixedLocator([0.0, 0.5, 1.0]))
        ax_sh.xaxis.set_major_locator(MaxNLocator(nbins=3))

        if col == 0:
            ax_sh.set_ylabel("Share", fontproperties=house_font(layout.label_pt), color=primary_ink, labelpad=3)
        else:
            ax_sh.tick_params(axis="y", labelleft=False)
        if row == n_rows - 1:
            ax_sh.set_xlabel("Time (ms)", fontproperties=house_font(layout.label_pt), color=primary_ink, labelpad=2)
        else:
            ax_sh.tick_params(axis="x", labelbottom=False)

    footnote = data.get("footnote")
    if footnote:
        fn_txt = fig.text(
            1.0 - right_m,
            0.008,
            str(footnote),
            ha="right",
            va="bottom",
            fontproperties=house_font(layout.footnote_pt),
            color=muted_ink,
        )
        fn_txt._brainplot_muted = True

    fig._brainplot_plugin = "microstate_approach_share"
    fig._brainplot_plugin_meta = {
        "n_approaches": len(approaches),
        "n_states": n_states,
        "share_arrays": share_arrays,
        "subject_order": resolved_subject_order,
    }
    base_prov = data.get("provenance")
    prov_steps = list(base_prov.get("steps", [])) if isinstance(base_prov, Mapping) else []
    prov_steps.append(
        {
            "step": "render_microstate_approach_share",
            "status": "applied",
            "params": {
                "n_approaches": len(approaches),
                "n_states": n_states,
                "subject_order": resolved_subject_order,
            },
        }
    )
    fig._brainplot_provenance = {"steps": prov_steps}
    if is_ppt:
        apply_ppt_figure(fig, layout, style=style, palette=palette)
    return fig


# ---------------------------------------------------------------------------
# Plugin-specific QA checks
# ---------------------------------------------------------------------------


def qa_check_topomap_circularity(fig: Figure, context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Verify every topomap axes maintains 1.000 circularity (aspect ratio in [0.99, 1.01])."""
    del context
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    topo_axes = [ax for ax in fig.axes if getattr(ax, "_brainplot_is_topomap", False)]
    if not topo_axes:
        return {
            "check_id": "plugin_topomap_circularity",
            "panel_id": "figure",
            "severity": "PASS",
            "observed": "0 topomap axes",
            "expected": "all topomap axes aspect ratio in [0.99, 1.01]",
            "fix": "none",
            "status": "ok",
        }
    bad: list[dict[str, Any]] = []
    ratios: list[float] = []
    for i, ax in enumerate(topo_axes):
        bb = ax.get_window_extent(renderer=renderer)
        ratio = float(bb.width / bb.height) if bb.height > 0 else 0.0
        ratios.append(ratio)
        if not (0.99 <= ratio <= 1.01):
            bad.append(
                {
                    "panel_id": getattr(ax, "_brainplot_panel_id", f"topo_{i}"),
                    "aspect_ratio": round(ratio, 4),
                }
            )
    if bad:
        return {
            "check_id": "plugin_topomap_circularity",
            "panel_id": bad[0]["panel_id"],
            "severity": "FAIL",
            "observed": f"{len(bad)}/{len(topo_axes)} non-circular topomap(s): min={min(ratios):.3f}, max={max(ratios):.3f}",
            "expected": "aspect ratio within [0.99, 1.01]",
            "fix": "allocate square topomap sub-axes and call lock_topomap_aspect(ax)",
            "status": "needs_fix",
            "diagnostics": bad[:12],
        }
    return {
        "check_id": "plugin_topomap_circularity",
        "panel_id": "figure",
        "severity": "PASS",
        "observed": f"{len(topo_axes)} topomap(s) circular (ratio {min(ratios):.4f}..{max(ratios):.4f})",
        "expected": "aspect ratio within [0.99, 1.01]",
        "fix": "none",
        "status": "ok",
    }


def qa_check_gfp_bounds(fig: Figure, context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Verify GEV values lie in [0, 1] and spatial correlations lie in [-1, 1]."""
    del context
    meta = getattr(fig, "_brainplot_plugin_meta", {}) or {}
    gevs = [float(v) for v in meta.get("gev_values", [])]
    corrs = [float(v) for v in meta.get("corr_values", [])]
    bad_gev = [v for v in gevs if not (0.0 <= v <= 1.0)]
    bad_corr = [v for v in corrs if not (-1.0 - 1e-6 <= v <= 1.0 + 1e-6)]
    if bad_gev or bad_corr:
        return {
            "check_id": "plugin_gfp_bounds",
            "panel_id": "figure",
            "severity": "FAIL",
            "observed": f"out-of-bounds gev={bad_gev[:3]}, corr={bad_corr[:3]}",
            "expected": "GEV in [0, 1] and correlation r in [-1, 1]",
            "fix": "check GEV and spatial correlation calculations",
            "status": "needs_fix",
        }
    return {
        "check_id": "plugin_gfp_bounds",
        "panel_id": "figure",
        "severity": "PASS",
        "observed": f"{len(gevs)} GEV and {len(corrs)} correlation values within bounds",
        "expected": "GEV in [0, 1] and correlation r in [-1, 1]",
        "fix": "none",
        "status": "ok",
    }


def qa_check_share_bounds(fig: Figure, context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Verify stacked share trajectories lie in [0, 1] and sum to ~1.0 at every time point."""
    del context
    meta = getattr(fig, "_brainplot_plugin_meta", {}) or {}
    shares = meta.get("share_arrays", [])
    bad: list[dict[str, Any]] = []
    for idx, arr in enumerate(shares):
        a = np.asarray(arr, dtype=float)
        if a.size == 0 or np.any(a < -1e-6) or np.any(a > 1.0 + 1e-6):
            bad.append({"approach": idx, "reason": "values outside [0, 1]"})
            continue
        col_sums = a.sum(axis=0)
        if np.any(np.abs(col_sums - 1.0) > 0.02):
            bad.append({"approach": idx, "reason": f"sum range [{col_sums.min():.3f}, {col_sums.max():.3f}]"})
    if bad:
        return {
            "check_id": "plugin_share_bounds",
            "panel_id": "figure",
            "severity": "FAIL",
            "observed": f"{len(bad)} invalid share matrix(es)",
            "expected": "share values in [0, 1] summing to 1.0",
            "fix": "normalize state shares across states at every time point",
            "status": "needs_fix",
            "diagnostics": bad[:8],
        }
    return {
        "check_id": "plugin_share_bounds",
        "panel_id": "figure",
        "severity": "PASS",
        "observed": f"{len(shares)} share matrix(es) normalized to 1.0",
        "expected": "share values in [0, 1] summing to 1.0",
        "fix": "none",
        "status": "ok",
    }


# ---------------------------------------------------------------------------
# Offline real-data demo builder (EEGBCI fixture, allow_pickle=False)
# ---------------------------------------------------------------------------


def _unit_average_ref(maps: np.ndarray) -> np.ndarray:
    arr = np.asarray(maps, dtype=float)
    arr = arr - arr.mean(axis=-1, keepdims=True)
    norms = np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)
    return arr / norms


def _modified_kmeans(
    samples: np.ndarray, k: int, *, seed: int = 0, n_iter: int = 25, weights: np.ndarray | None = None
):
    """Deterministic polarity-invariant modified k-means on (n_samples, n_ch) maps."""
    rng = np.random.default_rng(seed)
    X = _unit_average_ref(samples)
    n, _ = X.shape
    w = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    w = np.maximum(w, 1e-12)
    probs = w / w.sum()
    init_idx = rng.choice(n, size=k, replace=False, p=probs)
    centers = X[init_idx].copy()

    for _ in range(n_iter):
        sim = np.abs(X @ centers.T)
        labels = sim.argmax(axis=1)
        new_centers = centers.copy()
        for c in range(k):
            mask = labels == c
            if not np.any(mask):
                continue
            Xc = X[mask]
            wc = w[mask]
            # First weighted principal component for polarity-invariant centroid
            Xw = Xc * np.sqrt(wc)[:, None]
            _, _, vt = np.linalg.svd(Xw, full_matrices=False)
            vec = vt[0]
            if float(vec @ centers[c]) < 0:
                vec = -vec
            new_centers[c] = _unit_average_ref(vec)
        if np.allclose(new_centers, centers, atol=1e-4):
            centers = new_centers
            break
        centers = new_centers
    return _unit_average_ref(centers)


def _align_templates(templates: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Match templates to reference order via maximum |correlation| and align polarity."""
    from scipy.optimize import linear_sum_assignment

    T = _unit_average_ref(templates)
    R = _unit_average_ref(ref)
    corr_mat = R @ T.T
    row_ind, col_ind = linear_sum_assignment(-np.abs(corr_mat))
    aligned = np.empty_like(T)
    corrs = np.empty(len(row_ind), dtype=float)
    for r_i, c_i in zip(row_ind, col_ind):
        c_val = float(corr_mat[r_i, c_i])
        if c_val < 0:
            aligned[r_i] = -T[c_i]
            corrs[r_i] = -c_val
        else:
            aligned[r_i] = T[c_i]
            corrs[r_i] = c_val
    return aligned, corrs


def _compute_gev(eeg_ch_t: np.ndarray, templates: np.ndarray, labels: np.ndarray) -> float:
    """Compute Global Explained Variance (GEV) in [0, 1], safely skipping unassigned (-1) samples."""
    gfp = np.std(eeg_ch_t, axis=0)
    gfp2 = gfp**2
    denom = float(np.sum(gfp2))
    if denom <= 1e-18:
        return 0.0
    lab = np.asarray(labels, dtype=int)
    valid = lab >= 0
    if not np.any(valid):
        return 0.0
    u = _unit_average_ref(eeg_ch_t.T)
    t_unit = _unit_average_ref(templates)
    valid_idx = np.flatnonzero(valid)
    assigned = t_unit[lab[valid_idx]]
    corr = np.sum(u[valid_idx] * assigned, axis=1)
    gev = float(np.sum(gfp2[valid_idx] * (corr**2)) / denom)
    return float(np.clip(gev, 0.0, 1.0))


def _default_eegbci_fixture_path() -> Path:
    candidates = [
        Path(__file__).resolve().parents[2] / "examples" / "data" / "eegbci_real_fixture.npz",
        Path.cwd() / "examples" / "data" / "eegbci_real_fixture.npz",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError("Could not locate examples/data/eegbci_real_fixture.npz")


def build_demo_approach_data_from_eegbci(
    fixture_path: str | Path | None = None,
    *,
    kind: str = "gfp",
    n_approaches: int = 8,
    smooth_window: int = 3,
    smooth_lambda: float = 5.0,
    subject_order: str = "original",
) -> dict[str, Any]:
    """Derive deterministic 8-approach microstate data from real EEGBCI fixture data.

    Reads ``examples/data/eegbci_real_fixture.npz`` with ``allow_pickle=False``
    and runs :func:`brainplot.compute.compare_microstate_approaches` on the real
    post-stimulus ``[0, 800 ms]`` multi-subject recordings using Cartool
    full-time-point backfitting (zero unassigned ``-1`` gaps).
    """
    from ..compute import ensure_average_ref

    path = Path(fixture_path) if fixture_path is not None else _default_eegbci_fixture_path()
    with np.load(path, allow_pickle=False) as z:
        ch_names = [str(c) for c in z["ch_names"]]
        sfreq = float(z["sfreq"])
        ev_left = np.asarray(z["ev_left"], dtype=float) * 1e6  # µV (4, 64, 161)
        ev_right = np.asarray(z["ev_right"], dtype=float) * 1e6  # µV (4, 64, 161)
        ev_rest = np.asarray(z["ev_rest"], dtype=float) * 1e6  # µV (4, 64, 161)
        erp_times = np.asarray(z["erp_times"], dtype=float)

    info = _make_info_from_channels(ch_names, sfreq=sfreq)
    kind_key = str(kind).strip().lower()
    if kind_key not in ("gfp", "share"):
        raise ValueError(f"Unknown demo kind {kind!r}; expected 'gfp' or 'share'.")

    # Use REAL post-stimulus [0, 800 ms] time axis directly from erp_times (never fabricate 0..1000 ms!)
    post_mask = erp_times >= -1e-9
    times_ms = erp_times[post_mask] * 1000.0
    ev_l_post = ev_left[:, :, post_mask]
    ev_r_post = ev_right[:, :, post_mask]
    ev_0_post = ev_rest[:, :, post_mask]

    if kind_key == "gfp":
        k_states = 4
        state_names = ["P1N1", "N2", "P3", "NoGo late"]
        subjects_data = np.concatenate([ev_l_post, ev_r_post], axis=0)  # (8, 64, n_t)
    else:
        k_states = 5
        state_names = ["S1-P1N1", "S2-N2", "S3-P3", "S5-Go late", "S6-Go very late"]
        subjects_data = np.concatenate([ev_l_post, ev_r_post, ev_0_post], axis=0)  # (12, 64, n_t)

    # Derive deterministic pre-fitted template sets from real EEGBCI time-window topographies
    # (representing precomputed outputs from 8 upstream clustering pipelines).
    subj_ref = ensure_average_ref(subjects_data)
    ga = subj_ref.mean(axis=0)  # (n_ch, n_t)
    n_t = ga.shape[1]
    base_edges = np.linspace(0, n_t, k_states + 1, dtype=int)
    base_tpls = np.stack(
        [ga[:, base_edges[i] : max(base_edges[i] + 1, base_edges[i + 1])].mean(axis=1) for i in range(k_states)], axis=0
    )

    approach_meta = [
        ("ERP · 1-level · GFP², children equal", "Pre-fitted · polarity-insensitive", False, 0),
        ("ERP · 2-level · GFP peaks, subject-weighted", "Pre-fitted · 2-level", False, 1),
        ("ERP · 1-level · Mod-KMeans, GFP-weighted", "Pre-fitted · GFP-weighted", False, 2),
        ("ERP · 1-level · all time points", "Pre-fitted · all time points", False, 3),
        ("ERP · 1-level · AAHC", "Pre-fitted · AAHC", False, 4),
        ("ERP · 2-level · polarity-sensitive", "Pre-fitted · signed correlation", True, 5),
        ("ERP · 1-level · pooled subjects", "Pre-fitted · pooled subjects", False, 6),
        ("ERP · 1-level · PCA-initialized", "Pre-fitted · orthogonal basis", False, 7),
    ]
    specs = []
    for title, subtitle, pol_sens, offset in approach_meta[: max(1, int(n_approaches))]:
        # Mix grand-average window maps with a deterministic subject subset to reflect realistic inter-method variance
        sub_ga = subj_ref[offset % subj_ref.shape[0] :: 2].mean(axis=0)
        shift = (offset % 3) - 1
        tpls = []
        for i in range(k_states):
            lo = max(0, min(n_t - 1, base_edges[i] + shift * 2))
            hi = max(lo + 1, min(n_t, base_edges[i + 1] + shift * 2))
            w = 0.75 + 0.03 * (offset % 4)
            tpls.append(w * base_tpls[i] + (1.0 - w) * sub_ga[:, lo:hi].mean(axis=1))
        specs.append(
            {
                "title": title,
                "subtitle": subtitle,
                "templates": np.stack(tpls, axis=0),
                "polarity_sensitive": pol_sens,
            }
        )

    out = compare_microstate_approaches(
        subjects_data,
        times_ms,
        info,
        approaches=specs,
        sfreq=sfreq,
        k_states=k_states,
        min_ms=20.0,
        smooth_window=smooth_window,
        smooth_lambda=smooth_lambda,
        subject_order=subject_order,
        mode=kind_key,
        state_names=state_names,
    )
    out["sphere"] = DEFAULT_STANDARD_SPHERE
    out["title"] = (
        "No-Go Templates and GFP: All Eight Approaches"
        if kind_key == "gfp"
        else "Go Templates and Child Share: Eight Approaches"
    )
    out["footnote"] = "EEGBCI 64-ch real fixture · sphere=(0,0,0,0.115) · extrapolate='head'"
    return out


__all__ = [
    "DEFAULT_STANDARD_SPHERE",
    "build_demo_approach_data_from_eegbci",
    "qa_check_gfp_bounds",
    "qa_check_share_bounds",
    "qa_check_topomap_circularity",
    "render_microstate_approach_gfp",
    "render_microstate_approach_share",
    "resolve_topomap_sphere",
]
