"""Keys and colour bars of a multi-panel figure: what a panel asks for, the scale maps share, and their size in mm."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._house import MM, common_sphere, row_major
from ._parts import tag
from ._slide_helpers import shared_vmax, without_bads
from ._style import resolve_style
from ._tokens import LAYOUT_TOKENS

_KEY_LOOK = {"frameon": False, "columnspacing": 1.2, "handlelength": 1.6, "labelspacing": 0.35, "borderaxespad": 0.0}


def canvas(width_mm: float, height_mm: float, facecolor: Any = "#FFFFFF") -> Any:
    """An empty figure of this size that pyplot does not know."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(width_mm * MM, height_mm * MM), dpi=300, facecolor=facecolor, layout="none")
    FigureCanvasAgg(fig)
    return fig


@dataclass(frozen=True)
class LegendGuide:
    """Declarative legend specification emitted by a single-plot function in compose mode."""

    entries: tuple[tuple[str, str, str, float, str], ...]
    scope: str | None = None


@dataclass(frozen=True)
class ColorGuide:
    """Declarative colorbar specification emitted by a single-plot function in compose mode."""

    cmap: Any
    norm: Any
    unit: str
    quantity: str = ""
    scope: str | None = None
    label: str | None = None

    @property
    def dedup_key(self) -> tuple[str, str, float, float, str | None]:
        cmap_name = self.cmap if isinstance(self.cmap, str) else getattr(self.cmap, "name", str(self.cmap))
        vmin = float(self.norm.vmin) if self.norm is not None else 0.0
        vmax = float(self.norm.vmax) if self.norm is not None else 1.0
        return (self.quantity or self.unit, cmap_name, round(vmin, 6), round(vmax, 6), self.label)


Guide = LegendGuide | ColorGuide


def peak_limit(val: float, digits: int) -> float:
    """``val`` rounded up to ``digits`` decimals; smaller values keep their own size, and no signal at all gives 1."""
    if not np.isfinite(val) or val == 0:
        return 1.0
    scale = 10**digits
    return float(val) if 0 < val * scale < 1 else float(np.ceil(val * scale) / scale)


def round_symmetric_limit(val: float) -> float:
    """Round a positive scalar up to a clean 1–2 significant-digit limit for symmetric colorbars."""
    v = float(val)
    if not np.isfinite(v) or v <= 0:
        return 1.0
    exp = np.floor(np.log10(v))
    base = 10.0**exp
    mant = v / base
    for nice in (1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.5, 2.8, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0):
        if mant <= nice + 1e-9:
            return float(nice * base)
    return float(10.0 * base)


def shared_rounded_vlim(
    values: Sequence[np.ndarray],
    info: Any = None,
    *,
    sphere: Any = None,
    round_limit: bool = True,
    least: float = 1e-6,
) -> tuple[float, float]:
    """Compute one symmetric (rounded) vlim across all maps of the same physical quantity.

    Values below ``least`` are rounding errors, not a field to show.
    """
    arrs = [np.asarray(v, dtype=float) for v in values]
    if info is not None and arrs:
        shown, info = without_bads(arrs, info)
        arrs = list(shown)
    raw = max(float(np.nanmax(np.abs(a))) for a in arrs) if arrs else 1.0
    if info is not None:
        use_sphere = common_sphere(info) if sphere is None else sphere
        raw = max(raw, float(shared_vmax(arrs, info, use_sphere)))
    raw = max(raw, least)
    vmax = round_symmetric_limit(raw) if round_limit else raw
    return (-vmax, vmax)


def shared_topo_scale(
    values: Sequence[np.ndarray],
    info: Any,
    cmap: Any = "brainplot_diverging",
    *,
    coverage: float = 1.0,
    steps: int | None = None,
    ch_type: str | None = None,
) -> tuple[tuple[float, float], Any]:
    """Symmetric limits and stepped colormap for many maps on one scale.

    The limit covers every value on show. A lower ``coverage`` (share of the displayed scalp area) brings out weak maps
    beside one strong patch; the patch then saturates, which the figure caption has to say.
    """
    from ._render.topomap import banded_cmap
    from ._slide_helpers import TopomapGridInterpolator

    values, info = without_bads(values, info)
    interp = TopomapGridInterpolator(info, common_sphere(info), ch_type=ch_type)
    shown = np.concatenate([np.abs(np.ma.compressed(interp.evaluate(v)[0])) for v in values])
    vmax = round_symmetric_limit(max(float(np.quantile(shown, coverage)), 1e-6))
    own = resolve_style(None).topo_steps
    return (-vmax, vmax), banded_cmap(cmap, steps or (own if own > 32 else 16))


def scale_for(
    maps: Sequence[np.ndarray], info: Any, cmap: Any = None, style: Any = None
) -> tuple[tuple[float, float], Any]:
    """Limits and colormap for one group of maps; from four maps on, one strong map no longer sets the scale."""
    if len(maps) < 4:
        return shared_rounded_vlim(maps, info), cmap
    return shared_topo_scale(maps, info, cmap or resolve_style(style).cmap)


def extract_legend_guide(ax: Any, *, scope: str | None = None) -> LegendGuide | None:
    """Extract a LegendGuide from plotted Line2D / Patch artists without drawing a legend."""
    from matplotlib import colors as mcolors

    entries: list[tuple[str, str, str, float, str]] = []
    for ln in getattr(ax, "lines", ()):
        lbl = str(ln.get_label() or "")
        if not lbl or lbl.startswith("_"):
            continue
        try:
            col = mcolors.to_hex(ln.get_color()).lower()
        except Exception:
            col = str(ln.get_color())
        ls = str(ln.get_linestyle())
        lw = float(ln.get_linewidth())
        mk = str(ln.get_marker() or "")
        if mk in ("None", "none"):
            mk = ""
        entries.append((lbl, col, ls, lw, mk))
    for box in getattr(ax, "containers", ()):  # errorbar series carry their label on the container
        lbl, ln = str(box.get_label() or ""), box[0] if len(box) else None
        if lbl and not lbl.startswith("_") and hasattr(ln, "get_linestyle") and hasattr(ln, "get_marker"):
            bare = (
                str(ln.get_linestyle()) in ("None", "none", "", " ") or not ln.get_linewidth()
            )  # unjoined points: the marker is the key
            entries.append(
                (
                    lbl,
                    mcolors.to_hex(ln.get_color()).lower(),
                    str(ln.get_linestyle()),
                    float(ln.get_linewidth()),
                    str(ln.get_marker()) if bare else "",
                )
            )
    from matplotlib.collections import PathCollection

    named = {e[0] for e in entries}
    for mark, lbl in zip(*ax.get_legend_handles_labels()):  # bars and dots without a line
        if lbl not in named and hasattr(mark, "get_facecolor"):
            face = np.atleast_2d(mark.get_facecolor())[0]
            entries.append(
                (lbl, mcolors.to_hex(face).lower(), "None", 0.0, "o" if isinstance(mark, PathCollection) else "s")
            )
    if not entries:
        return None
    return LegendGuide(entries=tuple(entries), scope=scope)


def mappable_guides(
    mappables: Sequence[Any], unit: str, quantity: str | None = None, *, label: str | None = None
) -> list[ColorGuide]:
    """ColorGuide for the first image/mesh on a panel, so any heat map can share the figure's colorbar logic."""
    from ._parts import colorbar_label_override

    if label is None:
        label = colorbar_label_override()
    return [
        ColorGuide(cmap=m.get_cmap(), norm=m.norm, unit=unit, quantity=quantity or unit, label=label)
        for m in list(mappables)[:1]
    ]


def name_width_mm(names: Sequence[str], size: float = 5.5) -> float:
    """Width of the longest name under a map."""
    from matplotlib.textpath import TextPath

    from ._render._axes import house_font

    widths = [TextPath((0, 0), n, prop=house_font(size), size=size).get_extents().width for n in names if n.strip()]
    return max(widths, default=0.0) * 0.3528


def measure_head_outline_bbox_px(ax: Any, renderer: Any) -> tuple[float, float, float, float] | None:
    """Measure the head outline circle bbox (x0, y0, x1, y1) in display pixels."""
    best = None
    best_n = 0
    if ax.get_aspect() == "auto":  # a curve may happen to be as wide as high in data units
        return None
    for ln in getattr(ax, "lines", ()):
        xd = np.asarray(ln.get_xdata(), dtype=float)
        yd = np.asarray(ln.get_ydata(), dtype=float)
        if xd.size < 40 or yd.size != xd.size:
            continue
        valid = np.isfinite(xd) & np.isfinite(yd)
        if valid.sum() < 40:
            continue
        x_lo, x_hi = float(xd[valid].min()), float(xd[valid].max())
        y_lo, y_hi = float(yd[valid].min()), float(yd[valid].max())
        # Head circle is approximately square in data coordinates.
        w_d, h_d = x_hi - x_lo, y_hi - y_lo
        if w_d <= 0 or h_d <= 0:
            continue
        if abs(w_d - h_d) / max(w_d, h_d) > 0.15:
            continue
        if valid.sum() >= best_n:
            best_n = int(valid.sum())
            p0 = ax.transData.transform((x_lo, y_lo))
            p1 = ax.transData.transform((x_hi, y_hi))
            best = (
                float(min(p0[0], p1[0])),
                float(min(p0[1], p1[1])),
                float(max(p0[0], p1[0])),
                float(max(p0[1], p1[1])),
            )
    return best


def head_center_frac(ax: Any) -> float | None:
    """Height of the head circle's centre as a fraction of the axes, which also hold the nose; None without a head."""
    ax.apply_aspect()
    bb = measure_head_outline_bbox_px(ax, None)
    return None if bb is None else float(ax.transAxes.inverted().transform((bb[0], 0.5 * (bb[1] + bb[3])))[1])


def deco_mm(axes: Sequence[Any], box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """What the axes draw outside ``box`` (left, bottom, width, height in mm): left, right, top, bottom."""
    fig = axes[0].figure
    renderer, mm = fig.canvas.get_renderer(), 25.4 / float(fig.dpi)
    x0, y0, w, h = box
    out = [0.0, 0.0, 0.0, 0.0]
    for ax in axes:
        around = ax.get_tightbbox(renderer) if ax.get_visible() else None
        if around is not None:
            sides = (x0 - around.x0 * mm, around.x1 * mm - (x0 + w), around.y1 * mm - (y0 + h), y0 - around.y0 * mm)
            out = [max(a, float(b)) for a, b in zip(out, sides)]
    return tuple(out)


def by_factor(guide: LegendGuide) -> LegendGuide:
    """One entry per level instead of one per curve, where colours stand for one factor and dashes for the other."""
    parts = [tuple(e[0].split(", ")) for e in guide.entries]
    if any(len(p) != 2 for p in parts):
        return guide
    first, second = (list(dict.fromkeys(f)) for f in zip(*parts))
    look = dict(zip(parts, guide.entries))
    crossed = len(look) == len(parts) == len(first) * len(second)
    if not crossed or len(first) + len(second) >= len(parts):
        return guide
    dashes = {b: {look[a, b][2:] for a in first} for b in second}
    if any(len(d) > 1 for d in dashes.values()) or len(set.union(*dashes.values())) < len(second):
        return guide
    colours = [(a, *look[a, second[0]][1:]) for a in first]
    return LegendGuide((*colours, *((b, "#6b6b6b", *look[first[0], b][2:]) for b in second)), guide.scope)


def key_handles(guide: LegendGuide) -> list[Any]:
    from matplotlib.lines import Line2D

    return [
        Line2D([], [], color=color, linestyle=dash, linewidth=width, marker=mark or None, markersize=4.5, label=name)
        for name, color, dash, width, mark in guide.entries
    ]


def draw_key(
    fig: Any, guide: LegendGuide, at: tuple[float, float], *, ncol: int, size: float, color: Any = None
) -> Any:
    """The key centred at ``at``, in parts of the figure."""
    from ._render._axes import house_font

    key = fig.legend(
        handles=row_major(key_handles(guide), ncol),
        loc="center",
        bbox_to_anchor=at,
        ncol=ncol,
        prop=house_font(size),
        labelcolor=color,
        **_KEY_LOOK,
    )
    tag("legend", key)
    return key


def measure_key_mm(guide: LegendGuide, *, style: Any, ncol: int, size: float) -> tuple[float, float]:
    """Width and height of a key."""
    fig = canvas(200.0, 40.0)
    key = draw_key(fig, guide, (0.5, 0.5), ncol=ncol, size=size)
    fig.canvas.draw()
    box, mm = key.get_window_extent(fig.canvas.get_renderer()), 25.4 / float(fig.dpi)
    return float(box.width) * mm + 1.0, float(box.height) * mm + 1.0


def draw_bar(fig: Any, cax: Any, guide: ColorGuide, title: str | None, active: Any) -> None:
    """The colour bar of a scale in ``cax``, with its limits at the ends and the unit above."""
    from matplotlib.cm import ScalarMappable

    from ._render._axes import style_colorbar

    shown = ScalarMappable(norm=guide.norm, cmap=guide.cmap)
    shown.set_array([])
    bar = fig.colorbar(shown, cax=cax)
    limits = (float(guide.norm.vmin), float(guide.norm.vmax))
    shown_label = (guide.label if guide.label is not None else guide.unit) if title is None else title
    style_colorbar(bar, size=active.tick_size, vlim=limits, label=shown_label or None)
    bar.ax.yaxis.label.set_color(active.ink)
    bar.ax.tick_params(labelsize=active.tick_size, width=0.4, length=2.0, colors=active.ink)
    bar.ax._brainplot_cbar_quantity = guide.quantity or guide.unit


def measure_bar_mm(
    guide: ColorGuide, *, bar_height_mm: float, title: str | None = None, style: Any = None
) -> tuple[float, float, float, float]:
    """Width of a bar, and what stands right of it, above it and below it."""
    width, height = 40.0, max(30.0, bar_height_mm + 20.0)
    box = (10.0, 10.0, float(LAYOUT_TOKENS.cbar_width_mm), bar_height_mm)
    fig = canvas(width, height)
    cax = fig.add_axes([box[0] / width, box[1] / height, box[2] / width, box[3] / height])
    draw_bar(fig, cax, guide, title, resolve_style(style))
    fig.canvas.draw()
    _, right, top, bottom = deco_mm([cax], box)
    return box[2], right, top, bottom
