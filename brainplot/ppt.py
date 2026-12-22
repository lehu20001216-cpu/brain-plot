"""True free-aspect PPT presentation mode for brainplot.

Inherits any active ``brain-plot`` style preset and color palette rather than
inventing separate presentation themes, while scaling typography, strokes,
markers, and tick density dynamically (Strategy B) from both canvas area and
limiting (short) dimension.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any

from matplotlib.ticker import MaxNLocator

from ._house import MM, STYLE as HOUSE_STYLE, register_bundled_fonts
from ._style import Style, resolve_style

# Named convenience canvas sizes in inches (width_in, height_in).
PPT_ASPECT_PRESETS: dict[str, tuple[float, float]] = {
    "16:9": (13.333, 7.5),
    "4:3": (10.0, 7.5),
    "half_slide": (6.4, 7.2),
    "wide_banner": (13.0, 3.6),
    "square_card": (6.0, 6.0),
}

_DENSITY_FACTORS: dict[str, float] = {
    "sparse": 1.08,
    "normal": 1.00,
    "dense": 0.88,
}

DARK_SLIDE_INK = "#F1F5F9"
DARK_SLIDE_MUTED = "#CBD5E1"
DARK_SLIDE_SPINE = "#CBD5E1"
DARK_SLIDE_FRAME = "#64748B"

LIGHT_SLIDE_MUTED = "#5A626D"
LIGHT_SLIDE_FRAME = "#CBD5E1"


@dataclass(frozen=True)
class PPTLayout:
    """Resolved Strategy B layout metrics for a free-aspect PPT figure."""

    width_in: float
    height_in: float
    aspect_ratio: float
    nrows: int
    ncols: int
    density: str
    scale: float
    # Typography (pt)
    title_pt: float
    subtitle_pt: float
    label_pt: float
    tick_pt: float
    legend_pt: float
    annotation_pt: float
    footnote_pt: float
    # Strokes & markers
    linewidth: float
    axes_linewidth: float
    marker_size: float
    tick_length: float
    # Spacing & decluttering
    wspace: float
    hspace: float
    margin_left: float
    margin_right: float
    margin_top: float
    margin_bottom: float
    max_xticks: int
    max_yticks: int
    # Presentation options
    transparent: bool = True
    dark_slide: bool = False
    pad_inches: float = 0.04

    @property
    def figsize(self) -> tuple[float, float]:
        """Return ``(width_in, height_in)`` tuple suitable for Matplotlib."""
        return (self.width_in, self.height_in)

    @property
    def width_mm(self) -> float:
        """Canvas width in millimeters."""
        return self.width_in / MM

    @property
    def height_mm(self) -> float:
        """Canvas height in millimeters."""
        return self.height_in / MM


def resolve_ppt_size(
    width_in: float | None = None,
    height_in: float | None = None,
    *,
    size: str | tuple[float, float] | list[float] | None = None,
    width_mm: float | None = None,
    height_mm: float | None = None,
) -> tuple[float, float]:
    """Resolve free-aspect PPT canvas dimensions in inches.

    Supports named convenience presets (``"16:9"``, ``"4:3"``, ``"half_slide"``,
    ``"wide_banner"``, ``"square_card"``), custom ``(width_in, height_in)``
    tuples, explicit ``width_in``/``height_in``, or ``width_mm``/``height_mm``.
    """
    if width_mm is not None and width_in is not None:
        raise ValueError("Specify either width_in or width_mm, not both.")
    if height_mm is not None and height_in is not None:
        raise ValueError("Specify either height_in or height_mm, not both.")

    if width_mm is not None:
        width_in = float(width_mm) * MM
    if height_mm is not None:
        height_in = float(height_mm) * MM

    if size is not None:
        if isinstance(size, str):
            key = size.strip().lower()
            if key not in PPT_ASPECT_PRESETS:
                raise ValueError(f"Unknown PPT size preset {size!r}; choose from {sorted(PPT_ASPECT_PRESETS)}.")
            preset_w, preset_h = PPT_ASPECT_PRESETS[key]
            w = float(width_in) if width_in is not None else preset_w
            h = float(height_in) if height_in is not None else preset_h
        elif isinstance(size, (tuple, list)) and len(size) == 2:
            w = float(width_in) if width_in is not None else float(size[0])
            h = float(height_in) if height_in is not None else float(size[1])
        else:
            raise ValueError("size must be a preset name or a (width_in, height_in) pair.")
    else:
        if width_in is None and height_in is None:
            w, h = PPT_ASPECT_PRESETS["16:9"]
        elif width_in is not None and height_in is not None:
            w, h = float(width_in), float(height_in)
        elif width_in is not None:
            w = float(width_in)
            h = w * (9.0 / 16.0)
        else:
            h = float(height_in)
            w = h * (16.0 / 9.0)

    if not (math.isfinite(w) and math.isfinite(h) and w > 0.0 and h > 0.0):
        raise ValueError(f"PPT canvas dimensions must be finite positive numbers; got ({w!r}, {h!r}).")
    return (w, h)


def compute_ppt_layout(
    width_in: float | None = None,
    height_in: float | None = None,
    *,
    size: str | tuple[float, float] | list[float] | None = None,
    width_mm: float | None = None,
    height_mm: float | None = None,
    nrows: int = 1,
    ncols: int = 1,
    density: str = "normal",
    transparent: bool = True,
    dark_slide: bool = False,
    pad_inches: float = 0.04,
) -> PPTLayout:
    """Compute Strategy B dynamic scaling and decluttering parameters.

    Scales typography, line widths, marker sizes, and spacing smoothly from
    **both** canvas area and limiting (short) dimension, tempered by grid
    density, while enforcing readability floors so dense multi-panel slides
    stay crisp and legible without text overlap or clipping.
    """
    w, h = resolve_ppt_size(width_in, height_in, size=size, width_mm=width_mm, height_mm=height_mm)
    nrows = max(1, int(nrows))
    ncols = max(1, int(ncols))
    density_key = str(density).strip().lower()
    if density_key not in _DENSITY_FACTORS:
        raise ValueError(f"Unknown density {density!r}; choose from {sorted(_DENSITY_FACTORS)}.")

    # Reference 16:9 slide canvas: 10.0 x 5.625 in (area = 56.25 in^2, short = 5.625 in)
    ref_area = 10.0 * 5.625
    ref_short = 5.625
    area_scale = math.sqrt((w * h) / ref_area)
    short_scale = min(w, h) / ref_short

    # Cell-size moderation for multi-panel grids
    cell_w = w / ncols
    cell_h = h / nrows
    cell_area = cell_w * cell_h
    cell_scale = min(1.0, math.sqrt(cell_area / 10.5))

    raw_scale = (0.55 * area_scale + 0.45 * short_scale) * (0.62 + 0.38 * cell_scale)
    scale = max(0.55, min(1.85, raw_scale * _DENSITY_FACTORS[density_key]))

    # Typography with readability floors
    title_pt = round(max(7.2, 10.6 * scale), 1)
    subtitle_pt = round(max(6.0, 8.2 * scale), 1)
    label_pt = round(max(6.2, 8.6 * scale), 1)
    tick_pt = round(max(5.5, 7.2 * scale), 1)
    legend_pt = round(max(6.0, 8.0 * scale), 1)
    annotation_pt = round(max(5.5, 7.0 * scale), 1)
    footnote_pt = round(max(5.2, 6.5 * scale), 1)

    # Strokes & markers
    linewidth = round(max(0.8, 1.35 * scale), 2)
    axes_linewidth = round(max(0.5, 0.75 * scale), 2)
    marker_size = round(max(3.0, 4.6 * scale), 2)
    tick_length = round(max(2.0, 3.0 * scale), 2)

    # Tick decluttering based on per-cell physical width / height
    max_xticks = 3 if cell_w < 2.8 else (4 if cell_w < 4.5 else 5)
    max_yticks = 3 if cell_h < 2.2 else (4 if cell_h < 3.6 else 5)

    # Spacing adapts to grid density and aspect ratio
    wspace = round(min(0.42, max(0.16, 0.22 + 0.04 * (ncols - 1) / max(1.0, cell_w))), 3)
    hspace = round(min(0.45, max(0.18, 0.24 + 0.04 * (nrows - 1) / max(1.0, cell_h))), 3)

    # Tight but safe outer margins
    margin_left = round(min(0.12, max(0.045, 0.48 / w)), 4)
    margin_right = round(min(0.06, max(0.015, 0.16 / w)), 4)
    margin_top = round(min(0.14, max(0.05, 0.40 / h)), 4)
    margin_bottom = round(min(0.14, max(0.055, 0.44 / h)), 4)

    return PPTLayout(
        width_in=round(w, 4),
        height_in=round(h, 4),
        aspect_ratio=round(w / h, 4),
        nrows=nrows,
        ncols=ncols,
        density=density_key,
        scale=round(scale, 4),
        title_pt=title_pt,
        subtitle_pt=subtitle_pt,
        label_pt=label_pt,
        tick_pt=tick_pt,
        legend_pt=legend_pt,
        annotation_pt=annotation_pt,
        footnote_pt=footnote_pt,
        linewidth=linewidth,
        axes_linewidth=axes_linewidth,
        marker_size=marker_size,
        tick_length=tick_length,
        wspace=wspace,
        hspace=hspace,
        margin_left=margin_left,
        margin_right=margin_right,
        margin_top=margin_top,
        margin_bottom=margin_bottom,
        max_xticks=max_xticks,
        max_yticks=max_yticks,
        transparent=bool(transparent),
        dark_slide=bool(dark_slide),
        pad_inches=float(pad_inches),
    )


def lock_topomap_aspect(ax: Any) -> Any:
    """Enforce strict 1.000 circularity on a scalp topomap Axes."""
    ax.set_aspect("equal", adjustable="box")
    ax._brainplot_is_topomap = True
    return ax


def declutter_axes(
    ax: Any,
    layout: PPTLayout,
    *,
    x_ticks: bool = True,
    y_ticks: bool = True,
    hide_top_right: bool = True,
) -> Any:
    """Apply Strategy B tick pruning, crisp spines, and readable tick sizes."""
    if hide_top_right:
        if "top" in ax.spines:
            ax.spines["top"].set_visible(False)
        if "right" in ax.spines:
            ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        if side in ax.spines:
            ax.spines[side].set_linewidth(layout.axes_linewidth)
    if x_ticks:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=layout.max_xticks, prune=None))
    if y_ticks:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=layout.max_yticks, prune=None))
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=layout.tick_pt,
        length=layout.tick_length,
        width=layout.axes_linewidth,
        pad=2.0,
    )
    return ax


def resolve_ppt_ink(
    *,
    dark_slide: bool = False,
    style: str | Style | None = None,
    palette: str | tuple[str, ...] | list[str] | None = None,
) -> tuple[str, str, str, Style]:
    """Return ``(primary_ink, muted_ink, frame_color, active_style)`` inheriting brain-plot style."""
    active = resolve_style(style, palette)
    if dark_slide:
        return DARK_SLIDE_INK, DARK_SLIDE_MUTED, DARK_SLIDE_FRAME, active
    return active.ink, LIGHT_SLIDE_MUTED, LIGHT_SLIDE_FRAME, active


def apply_ppt_figure(
    fig: Any,
    layout: PPTLayout,
    *,
    style: str | Style | None = None,
    palette: str | tuple[str, ...] | list[str] | None = None,
) -> Any:
    """Stamp free-aspect PPT metadata and apply transparent / dark-slide styling to ``fig``."""
    primary_ink, muted_ink, _, _ = resolve_ppt_ink(
        dark_slide=layout.dark_slide,
        style=style,
        palette=palette,
    )
    fig._brainplot_ppt_free_aspect = True
    fig._brainplot_ppt_layout = layout
    fig._brainplot_ppt_dark_slide = bool(layout.dark_slide)
    if hasattr(fig, "set_size_inches"):
        fig.set_size_inches(layout.width_in, layout.height_in, forward=True)

    if layout.transparent:
        fig.patch.set_facecolor("none")
        fig.patch.set_alpha(0.0)
        for ax in fig.axes:
            ax.patch.set_facecolor("none")
            ax.patch.set_alpha(0.0)
    elif layout.dark_slide:
        for ax in fig.axes:
            ax.patch.set_facecolor("none")
            ax.patch.set_alpha(0.0)

    if layout.dark_slide:
        for txt in fig.texts:
            if getattr(txt, "_brainplot_preserve_color", False):
                continue
            txt.set_color(muted_ink if getattr(txt, "_brainplot_muted", False) else primary_ink)
        for leg in getattr(fig, "legends", []):
            for lt in leg.get_texts():
                lt.set_color(primary_ink)
            if leg.get_title() is not None:
                leg.get_title().set_color(primary_ink)
        for ax in fig.axes:
            for spine in ax.spines.values():
                if spine.get_visible():
                    spine.set_edgecolor(DARK_SLIDE_SPINE)
            ax.tick_params(axis="both", which="both", colors=primary_ink, labelcolor=primary_ink)
            ax.xaxis.label.set_color(primary_ink)
            ax.yaxis.label.set_color(primary_ink)
            ax.title.set_color(primary_ink)
            for item in (getattr(ax, "_left_title", None), getattr(ax, "_right_title", None)):
                if item is not None:
                    item.set_color(primary_ink)
            for txt in ax.texts:
                if getattr(txt, "_brainplot_preserve_color", False):
                    continue
                txt.set_color(muted_ink if getattr(txt, "_brainplot_muted", False) else primary_ink)
            leg = ax.get_legend()
            if leg is not None:
                for lt in leg.get_texts():
                    lt.set_color(primary_ink)
                if leg.get_title() is not None:
                    leg.get_title().set_color(primary_ink)
    return fig


@contextmanager
def ppt_context(
    width_in: float | None = None,
    height_in: float | None = None,
    *,
    size: str | tuple[float, float] | list[float] | None = None,
    width_mm: float | None = None,
    height_mm: float | None = None,
    nrows: int = 1,
    ncols: int = 1,
    density: str = "normal",
    transparent: bool = True,
    dark: bool | None = None,
    dark_slide: bool | None = None,
    pad_inches: float = 0.04,
    style: str | Style | None = None,
    palette: str | tuple[str, ...] | list[str] | None = None,
):
    """Context manager for free-aspect PPT rendering backed by ``_style.ppt_context`` and ``mpl.rc_context``.

    Accepts both ``dark=`` and ``dark_slide=`` (matching ``brainplot.ppt_context``),
    updates the thread-safe ``ContextVar`` style stack, and strictly restores both
    ``ContextVar`` and ``matplotlib.rcParams`` on exit or exception.
    """
    import matplotlib as mpl
    from cycler import cycler

    from ._style import ppt_context as _style_ppt_context

    if dark is not None and dark_slide is not None and bool(dark) != bool(dark_slide):
        raise ValueError("Conflicting values for dark and dark_slide")
    is_dark = bool(dark) if dark is not None else bool(dark_slide)

    register_bundled_fonts()
    layout = compute_ppt_layout(
        width_in,
        height_in,
        size=size,
        width_mm=width_mm,
        height_mm=height_mm,
        nrows=nrows,
        ncols=ncols,
        density=density,
        transparent=transparent,
        dark_slide=is_dark,
        pad_inches=pad_inches,
    )
    primary_ink, _, _, active = resolve_ppt_ink(dark_slide=is_dark, style=style, palette=palette)
    spine_color = DARK_SLIDE_SPINE if is_dark else primary_ink

    layout_rc: dict[str, Any] = {
        **HOUSE_STYLE,
        "figure.figsize": list(layout.figsize),
        "font.size": layout.label_pt,
        "axes.titlesize": layout.title_pt,
        "axes.labelsize": layout.label_pt,
        "xtick.labelsize": layout.tick_pt,
        "ytick.labelsize": layout.tick_pt,
        "legend.fontsize": layout.legend_pt,
        "lines.linewidth": layout.linewidth,
        "lines.markersize": layout.marker_size,
        "axes.linewidth": layout.axes_linewidth,
        "xtick.major.width": layout.axes_linewidth,
        "ytick.major.width": layout.axes_linewidth,
        "xtick.major.size": layout.tick_length,
        "ytick.major.size": layout.tick_length,
        "axes.edgecolor": spine_color,
        "axes.labelcolor": primary_ink,
        "axes.titlecolor": primary_ink,
        "xtick.color": primary_ink,
        "ytick.color": primary_ink,
        "text.color": primary_ink,
        "axes.prop_cycle": cycler(color=list(active.colors)),
    }
    if transparent:
        layout_rc["figure.facecolor"] = "none"
        layout_rc["axes.facecolor"] = "none"
        layout_rc["savefig.facecolor"] = "none"
        layout_rc["savefig.transparent"] = True

    with _style_ppt_context(
        dark=is_dark,
        transparent=transparent,
        style=style,
        palette=palette,
    ):
        with mpl.rc_context(layout_rc):
            yield layout


def save_ppt_figure(
    fig: Any,
    path: str | os.PathLike[str],
    *,
    transparent: bool = True,
    dpi: int = 300,
    tight: bool = True,
    pad_inches: float = 0.04,
    validate_qa: bool = True,
) -> Path:
    """Export a PPT figure with tight trim, optional transparent RGBA background, and QA check."""
    import shutil
    import tempfile

    out = Path(path)
    if not out.suffix:
        out = out.with_suffix(".png")
    if transparent:
        fig.patch.set_facecolor("none")
        fig.patch.set_alpha(0.0)
        for ax in fig.axes:
            ax.patch.set_facecolor("none")
            ax.patch.set_alpha(0.0)
    save_kw: dict[str, Any] = {
        "dpi": int(dpi),
        "transparent": bool(transparent),
    }
    if tight:
        save_kw["bbox_inches"] = "tight"
        save_kw["pad_inches"] = float(pad_inches)

    from ._qa import evaluate_figure
    from ._svg import named_groups

    suffix = out.suffix.lstrip(".").lower()

    if not validate_qa:
        out.parent.mkdir(parents=True, exist_ok=True)
        with named_groups(fig, out):
            fig.savefig(out, **save_kw)
        art_kw = {f"{suffix}_path": out} if suffix in ("png", "svg", "pdf", "eps", "tiff") else {}
        qa = evaluate_figure(
            fig,
            spec={"tight_export": bool(tight)},
            mode="ppt",
            free_aspect=True,
            **art_kw,
        )
        fig._brainplot_qa = qa
        return out

    stage_parent = out.parent if out.parent.exists() else None
    with tempfile.TemporaryDirectory(dir=stage_parent, prefix=".brainplot_stage_") as tmp_dir:
        staged = Path(tmp_dir) / out.name
        with named_groups(fig, staged):
            fig.savefig(staged, **save_kw)
        art_kw = {f"{suffix}_path": staged} if suffix in ("png", "svg", "pdf", "eps", "tiff") else {}
        qa = evaluate_figure(
            fig,
            spec={"tight_export": bool(tight)},
            mode="ppt",
            free_aspect=True,
            **art_kw,
        )
        fig._brainplot_qa = qa
        if qa["fail_count"] > 0:
            failed = [f"{c['check_id']}: {c['observed']}" for c in qa["checks"] if c["severity"] == "FAIL"]
            raise ValueError(f"PPT figure failed hard-gate QA: {'; '.join(failed)}")
        out.parent.mkdir(parents=True, exist_ok=True)
        if stage_parent is not None:
            os.replace(staged, out)
        else:
            shutil.move(str(staged), str(out))
    return out


__all__ = [
    "DARK_SLIDE_FRAME",
    "DARK_SLIDE_INK",
    "DARK_SLIDE_MUTED",
    "DARK_SLIDE_SPINE",
    "PPT_ASPECT_PRESETS",
    "PPTLayout",
    "apply_ppt_figure",
    "compute_ppt_layout",
    "declutter_axes",
    "lock_topomap_aspect",
    "ppt_context",
    "resolve_ppt_ink",
    "resolve_ppt_size",
    "save_ppt_figure",
]
