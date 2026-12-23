"""Measure-then-place composition engine for brainplot (compose-layout-spec v1).

Pipeline:
0. Unified parameters (shared rounded symmetric vlim before drawing any panel).
1. Measure each panel at its natural data-box size on a temporary canvas to get
   exact decoration margins (left, right, top, bottom in mm) and emitted guides.
2. Place panels on a grid where each column aligns data-box left edges and each
   row aligns data-box top edges; panels are never stretched or squashed.
3. Measure and place deduplicated LegendGuide / ColorGuide objects in declared
   or default guide areas using fig.legend(Line2D proxy) and fig.colorbar(ScalarMappable).
4. Apply deterministic house rules (clear titles, bold lowercase 8 pt panel labels).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
import inspect
from typing import Any

import numpy as np

from ._design import key_columns
from ._display import Display
from ._house import MM, common_sphere, row_major
from ._parts import shared_colorbar, shared_legend, tag, trial
from ._slide_helpers import shared_vmax
from ._restyle import apply_look
from ._style import resolve_style
from ._tokens import LAYOUT_TOKENS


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

    @property
    def dedup_key(self) -> tuple[str, str, float, float]:
        cmap_name = self.cmap if isinstance(self.cmap, str) else getattr(self.cmap, "name", str(self.cmap))
        vmin = float(self.norm.vmin) if self.norm is not None else 0.0
        vmax = float(self.norm.vmax) if self.norm is not None else 1.0
        return (self.quantity or self.unit, cmap_name, round(vmin, 6), round(vmax, 6))


Guide = LegendGuide | ColorGuide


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
) -> tuple[float, float]:
    """Compute one symmetric (rounded) vlim across all maps of the same physical quantity."""
    arrs = [np.asarray(v, dtype=float) for v in values]
    raw = max(float(np.nanmax(np.abs(a))) for a in arrs) if arrs else 1.0
    if info is not None:
        use_sphere = common_sphere(info) if sphere is None else sphere
        raw = max(raw, float(shared_vmax(arrs, info, use_sphere)))
    raw = max(raw, 1e-6)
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

    interp = TopomapGridInterpolator(info, common_sphere(info), ch_type=ch_type)
    shown = np.concatenate([np.abs(np.ma.compressed(interp.evaluate(np.asarray(v, dtype=float))[0])) for v in values])
    vmax = round_symmetric_limit(max(float(np.quantile(shown, coverage)), 1e-6))
    own = resolve_style(None).topo_steps
    return (-vmax, vmax), banded_cmap(cmap, steps or (own if own > 32 else 16))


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


def mappable_guides(mappables: Sequence[Any], unit: str, quantity: str | None = None) -> list[ColorGuide]:
    """ColorGuide for the first image/mesh on a panel, so any heat map can share the figure's colorbar logic."""
    return [
        ColorGuide(cmap=m.get_cmap(), norm=m.norm, unit=unit, quantity=quantity or unit) for m in list(mappables)[:1]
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


def measure_head_diameter_mm(ax: Any, renderer: Any) -> float | None:
    """Return the head outline diameter (mm) on the root figure canvas."""
    bb = measure_head_outline_bbox_px(ax, renderer)
    if bb is None:
        return None
    dpi = float(ax.figure.dpi)
    px_to_mm = 25.4 / max(dpi, 1e-6)
    return 0.5 * ((bb[2] - bb[0]) + (bb[3] - bb[1])) * px_to_mm


def _tight_deco_mm(
    ax: Any, fig: Any, renderer: Any, data_rect_mm: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    """Return (left, right, top, bottom) decoration margins in mm outside data_rect_mm."""
    x0, y0, w, h = data_rect_mm
    dpi = float(fig.dpi)
    px_to_mm = 25.4 / max(dpi, 1e-6)
    try:
        tbb = ax.get_tightbbox(renderer)
    except Exception:
        return (0.0, 0.0, 0.0, 0.0)
    if tbb is None:
        return (0.0, 0.0, 0.0, 0.0)
    tx0 = float(tbb.x0) * px_to_mm
    ty0 = float(tbb.y0) * px_to_mm
    tx1 = float(tbb.x1) * px_to_mm
    ty1 = float(tbb.y1) * px_to_mm
    return (
        max(0.0, x0 - tx0),
        max(0.0, tx1 - (x0 + w)),
        max(0.0, ty1 - (y0 + h)),
        max(0.0, y0 - ty0),
    )


def _group_tight_deco_mm(
    axes_list: Sequence[Any],
    fig: Any,
    renderer: Any,
    box_rect_mm: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Return (left, right, top, bottom) decoration margins in mm outside a multi-axes group box."""
    x0, y0, w, h = box_rect_mm
    dpi = float(fig.dpi)
    px_to_mm = 25.4 / max(dpi, 1e-6)
    lx, rx, tx, bx = 0.0, 0.0, 0.0, 0.0
    for ax in axes_list:
        if not ax.get_visible():
            continue
        try:
            tbb = ax.get_tightbbox(renderer)
        except Exception:
            continue
        if tbb is None:
            continue
        tx0 = float(tbb.x0) * px_to_mm
        ty0 = float(tbb.y0) * px_to_mm
        tx1 = float(tbb.x1) * px_to_mm
        ty1 = float(tbb.y1) * px_to_mm
        lx = max(lx, x0 - tx0)
        rx = max(rx, tx1 - (x0 + w))
        tx = max(tx, ty1 - (y0 + h))
        bx = max(bx, y0 - ty0)
    return (lx, rx, tx, bx)


# Widest gap between maps of one row, in map diameters; templates have some room around the head already
_MAX_SPREAD = {"grid": 0.5, "templates": 0.25}
_NARROWEST = 0.45  # of its natural width, for a panel in a full row
_MUCH_ROOM = 0.2  # of the width: a panel alone in its row with more than this left goes to the middle


@dataclass
class MeasuredSlot:
    """Measured natural geometry of one panel slot before final placement."""

    key: Any
    data_w_mm: float
    data_h_mm: float
    left_mm: float
    right_mm: float
    top_mm: float
    bottom_mm: float
    guides: list[Guide] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PanelSpec:
    """Declarative specification for a panel inside :func:`compose_mosaic`."""

    draw: Callable[[Any], Any]
    natural_size_mm: tuple[float, float] | None = None
    group: str | None = None
    label_panel: bool = True
    panel_label: str | None = None
    kind: str = "single"  # 'single', 'grid', 'templates', 'stack', 'topo_single'
    meta: dict[str, Any] = field(default_factory=dict)


def wrong_arguments(draw: Callable[..., Any], args: Sequence[Any]) -> str:
    """What is wrong with the arguments given by place, or an empty string."""
    by_place = [p.name for p in inspect.signature(draw).parameters.values() if p.kind is p.POSITIONAL_OR_KEYWORD]
    if len(args) <= len(by_place) or any(
        p.kind is p.VAR_POSITIONAL for p in inspect.signature(draw).parameters.values()
    ):
        return ""
    return f" takes {len(by_place)} argument(s) by place ({', '.join(by_place)}); got {len(args)}. Name the others."


def _in_panel(draw: Callable[..., Any], target: str = "ax") -> Callable[[Any], Any]:
    """``draw(ax)`` as it is; a ``bp`` figure gets ``ax=`` and ``compose=True``, as does anything that takes ``compose``."""
    try:
        params = inspect.signature(draw).parameters.values()
    except ValueError:  # partial() with arguments the function does not take; its message prints all the data
        wrong = wrong_arguments(draw.func, draw.args)
        try:
            inspect.signature(draw.func).bind_partial(*draw.args, **draw.keywords)
        except TypeError as exc:
            wrong = wrong or f": {exc}"
        raise TypeError(f"{draw.func.__name__}{wrong}") from None
    named = (p.name == "compose" or p.kind is p.KEYWORD_ONLY and p.name == target for p in params)
    if any(named) or any(p.kind is p.VAR_KEYWORD for p in params):
        return lambda ax: draw(**{target: ax}, compose=True)
    return draw


def panel_spec(
    draw: Callable[..., Any],
    natural_size_mm: tuple[float, float] | None = None,
    *,
    group: str | None = None,
    label_panel: bool = True,
    panel_label: str | None = None,
    title: str | None = None,
) -> PanelSpec:
    """Create a declarative single-axes :class:`PanelSpec`; ``title`` names the panel beside its letter.

    ``draw`` is a function of one Axes, or a plot function with its data filled in:
    ``panel_spec(partial(bp.erp.plot, conditions, picks=["Pz"]), (66, 40))``.
    """
    draw = _in_panel(draw)
    meta: dict[str, Any] = {}

    def draw_titled(ax):
        from ._render._axes import wrapped_name

        out = draw(ax)
        active = resolve_style(None)
        meta["letter_up"] = wrapped_name(ax, title, size=active.title_size, color=active.ink)
        return out

    return PanelSpec(
        draw=draw_titled if title else draw,
        meta=meta,
        natural_size_mm=natural_size_mm,
        group=group,
        label_panel=label_panel,
        panel_label=panel_label,
        kind="single",
    )


def topo_panel_spec(
    draw: Callable[[Any], Any],
    *,
    diameter_mm: float | None = None,
    group: str | None = None,
    label_panel: bool = False,
    panel_label: str | None = None,
    quantity: str = "",
) -> PanelSpec:
    """Create a declarative single-topomap :class:`PanelSpec` sized by head outline diameter."""
    d = float(LAYOUT_TOKENS.topo_row_mm if diameter_mm is None else diameter_mm)
    return PanelSpec(
        draw=_in_panel(draw),
        natural_size_mm=(d, d),
        group=group,
        label_panel=label_panel,
        panel_label=panel_label,
        kind="topo_single",
        meta={"diameter_mm": d, "quantity": quantity},
    )


def topo_grid_panel_spec(
    draw_fns: Sequence[Callable[[Any], Any]],
    *,
    nrow: int,
    ncol: int,
    diameter_mm: float | None = None,
    col_gap_mm: float | None = None,
    row_gap_mm: float = 5.0,
    group_header: str | None = None,
    group: str | None = None,
    flush: bool = False,
    middle: bool = False,
    label_panel: bool = True,
    panel_label: str | None = None,
) -> PanelSpec:
    """Create a declarative grid of topomaps (e.g. 2x3 side maps in ERP combo).

    ``flush`` sets the outer heads, not their wider axes, on the panel edges; ``middle`` centres the grid in its row.
    Without ``col_gap_mm`` a single row spreads to the width of the panel above or below it.
    """
    d = float(LAYOUT_TOKENS.ts_panel_h_mm * LAYOUT_TOKENS.topo_to_wave_ratio if diameter_mm is None else diameter_mm)
    spread = col_gap_mm is None and nrow == 1
    col_gap_mm = 3.0 if col_gap_mm is None else col_gap_mm
    return PanelSpec(
        draw=lambda _ax: None,
        natural_size_mm=(
            ncol * d + max(0, ncol - 1) * col_gap_mm,
            nrow * d + max(0, nrow - 1) * row_gap_mm,
        ),
        group=group,
        label_panel=label_panel,
        panel_label=panel_label,
        kind="grid",
        meta={
            "draw_fns": [_in_panel(f) for f in draw_fns],
            "nrow": int(nrow),
            "ncol": int(ncol),
            "diameter_mm": d,
            "col_gap_mm": float(col_gap_mm),
            "row_gap_mm": float(row_gap_mm),
            "flush": flush,
            "spread": spread,
            "middle": middle,
            "group_header": group_header,
        },
    )


def scale_for(
    maps: Sequence[np.ndarray], info: Any, cmap: Any = None, style: Any = None
) -> tuple[tuple[float, float], Any]:
    """Limits and colormap for one group of maps; from four maps on, one strong map no longer sets the scale."""
    if len(maps) < 4:
        return shared_rounded_vlim(maps, info), cmap
    return shared_topo_scale(maps, info, cmap or resolve_style(style).cmap)


def topo_maps_panel_spec(
    maps: Sequence[np.ndarray],
    info: Any,
    *,
    labels: Sequence[str | None] | None = None,
    masks: Sequence[Any] | None = None,
    vlim: tuple[float, float] | None = None,
    cmap: Any = None,
    unit: str = "µV",
    quantity: str | None = None,
    nrow: int = 1,
    diameter_mm: float | None = None,
    name_size: float = 5.5,
    columns: Sequence[str] = (),
    style: Any = None,
    **grid: Any,
) -> PanelSpec:
    """Scalp maps on one shared colour scale, each named below; ``masks`` mark significant electrodes.

    Without ``vlim`` the maps set the scale themselves. To share it with other panels, take ``vlim, cmap`` from
    :func:`shared_topo_scale`. ``quantity`` tells scales with the same unit apart (``cbar:<quantity>`` in the layout).
    ``columns`` makes a table: these names stand above its columns, and ``labels`` name the rows.
    ``grid`` goes to :func:`topo_grid_panel_spec` (``group_header``, ``label_panel``, gaps).
    """
    from ._render.topomap import _factor, _picked_info
    from .topo import plot

    n = len(maps)
    bold = {"name_size": resolve_style(style).title_size, "name_weight": "bold"}
    if columns:
        looks = [
            {"label": column, "name_loc": "above"} if row == 0 else {}
            for row in range(n // len(columns))
            for column in columns
        ]
        for look, name in zip(looks[:: len(columns)], labels or ()):
            look |= {"row_label": name} if name else {}
        looks = [look | bold if look else look for look in looks]
        labels, nrow = None, n // len(columns)
    labels = [None] * n if labels is None else labels
    masks = [None] * n if masks is None else masks
    if not n or len(labels) != n or len(masks) != n:
        raise ValueError(f"Need one label and one mask for each map; got {n}, {len(labels)} and {len(masks)}.")
    if not columns:
        looks = [{} if name in (None, "") else {"label": name, "name_size": name_size} for name in labels]
    if vlim is None:
        shown = _factor(unit, _picked_info(info, None, None)[2], False)  # EEG arrays in V are drawn in µV
        vlim, cmap = scale_for([shown * np.asarray(v, dtype=float) for v in maps], info, cmap, style)
    common = dict(info=info, unit=unit, quantity=quantity, vlim=vlim, cmap=cmap, diameter_mm=diameter_mm, style=style)
    draw = [partial(plot, v, mask=m, **look, **common) for v, look, m in zip(maps, looks, masks)]
    spec = topo_grid_panel_spec(draw, nrow=nrow, ncol=-(-n // nrow), diameter_mm=diameter_mm, **grid)
    if columns and grid.get("flush"):  # the name of the first column starts left of the panel edge, where the letter is
        spec.meta["letter_up"] = 1.25 * max(c.count("\n") + 1 for c in columns) * bold["name_size"]
    return spec


def templates_panel_spec(
    draw_fn: Callable[[Sequence[Any]], Any],
    *,
    n_templates: int,
    diameter_mm: float | None = None,
    gap_mm: float | None = None,
    title: str | None = None,
    group: str | None = None,
    label_panel: bool = True,
    panel_label: str | None = None,
) -> PanelSpec:
    """Create a declarative row of microstate template topomaps (24 mm including colored frame).

    Without ``gap_mm`` the row spreads to the width of the panels above or below it. ``title`` stands above the names of
    the maps.
    """
    spread = gap_mm is None
    gap_mm = 3.5 if gap_mm is None else gap_mm
    d = float(LAYOUT_TOKENS.ms_template_mm if diameter_mm is None else diameter_mm)
    return PanelSpec(
        draw=_in_panel(draw_fn, "axes"),
        natural_size_mm=(n_templates * d + max(0, n_templates - 1) * gap_mm, d),
        group=group,
        label_panel=label_panel,
        panel_label=panel_label,
        kind="templates",
        meta={
            "n_templates": int(n_templates),
            "diameter_mm": d,
            "gap_mm": float(gap_mm),
            "spread": spread,
            "title": title,
        },
    )


def stack_panel_spec(
    top_draw: Callable[[Any], Any],
    bottom_draw: Callable[[Any], Any],
    *,
    top_size_mm: tuple[float, float] | None = None,
    bottom_size_mm: tuple[float, float] | None = None,
    gap_mm: float | None = None,
    title: str | None = None,
    group: str | None = None,
    label_panel: bool = True,
    panel_label: str | None = None,
) -> PanelSpec:
    """Create a declarative stacked panel (e.g. butterfly/GFP + tight ribbon sharing 1 letter)."""
    ts = top_size_mm or (LAYOUT_TOKENS.ts_panel_w_mm, LAYOUT_TOKENS.ts_panel_h_mm)
    bs = bottom_size_mm or (ts[0], LAYOUT_TOKENS.ms_ribbon_h_mm)
    g = float(LAYOUT_TOKENS.ms_ribbon_gap_mm if gap_mm is None else gap_mm)
    top_draw, bottom_draw = _in_panel(top_draw), _in_panel(bottom_draw)
    return PanelSpec(
        draw=top_draw,
        natural_size_mm=(max(ts[0], bs[0]), ts[1] + g + bs[1]),
        group=group,
        label_panel=label_panel,
        panel_label=panel_label,
        kind="stack",
        meta={
            "top_draw": top_draw,
            "bottom_draw": bottom_draw,
            "top_size_mm": ts,
            "bottom_size_mm": bs,
            "gap_mm": g,
            "title": title,
        },
    )


def _measure_topo_outline_ratio(draw_fn: Callable[[Any], Any], style: Any, dpi: int = 300) -> tuple[float, float]:
    """Return (outline_w / ax_w, outline_h / ax_h) for a topomap drawn on a temporary square axes."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(40.0 * MM, 40.0 * MM), dpi=dpi, facecolor="#FFFFFF")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.2, 0.2, 0.6, 0.6])
    with trial():
        draw_fn(ax)
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    ab = ax.get_window_extent(ren)
    bb = measure_head_outline_bbox_px(ax, ren)
    if bb is None or ab.width <= 0 or ab.height <= 0:
        return (0.83, 0.88)
    ratio = (bb[2] - bb[0]) / float(ab.width)
    # Also compute center offset of outline relative to axes box (normalized).
    return (max(0.5, min(1.0, ratio)), (bb[3] - bb[1]) / float(ab.height))


def _key_handles(guide: LegendGuide) -> list[Any]:
    from matplotlib.lines import Line2D

    return [
        Line2D([], [], color=color, linestyle=dash, linewidth=width, marker=mark or None, markersize=4.5, label=name)
        for name, color, dash, width, mark in guide.entries
    ]


def _measure_legend_guide_mm(
    guide: LegendGuide,
    *,
    style: Any,
    ncol: int | None = None,
    size: float | None = None,
    dpi: int = 300,
) -> tuple[float, float]:
    """Measure a LegendGuide on a temporary canvas and return (width_mm, height_mm)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from ._render._axes import house_font

    active = resolve_style(style)
    use_ncol = int(ncol) if ncol is not None else min(len(guide.entries), 6)
    handles = _key_handles(guide)
    fig = Figure(figsize=(200.0 * MM, 40.0 * MM), dpi=dpi, facecolor="#FFFFFF")
    FigureCanvasAgg(fig)
    fp = house_font(active.legend_size if size is None else size)
    leg = fig.legend(
        handles=row_major(handles, use_ncol),
        loc="center",
        ncol=use_ncol,
        frameon=False,
        prop=fp,
        columnspacing=1.2,
        handlelength=1.6,
        labelspacing=0.35,
        borderaxespad=0.0,
    )
    fig.canvas.draw()
    bb = leg.get_window_extent(fig.canvas.get_renderer())
    px_to_mm = 25.4 / float(dpi)
    return float(bb.width) * px_to_mm + 1.0, float(bb.height) * px_to_mm + 1.0


def _style_guide_bar(bar: Any, vlim: tuple[float, float], unit: str | None, active: Any) -> None:
    from ._render._axes import style_colorbar

    style_colorbar(bar, size=active.tick_size, vlim=vlim, label=unit or None)
    bar.ax.yaxis.label.set_color(active.ink)


def _measure_color_guide_mm(
    guide: ColorGuide,
    *,
    bar_height_mm: float,
    title: str | None = None,
    style: Any = None,
    dpi: int = 300,
) -> tuple[float, float, float, float]:
    """Measure a vertical ColorGuide colorbar and return (bar_w_mm, right_deco_mm, top_deco_mm, bot_deco_mm)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.cm import ScalarMappable
    from matplotlib.figure import Figure

    active = resolve_style(style)
    bar_w_mm = float(LAYOUT_TOKENS.cbar_width_mm)
    fig = Figure(figsize=(40.0 * MM, max(30.0, bar_height_mm + 20.0) * MM), dpi=dpi, facecolor="#FFFFFF")
    FigureCanvasAgg(fig)
    fw_mm, fh_mm = 40.0, max(30.0, bar_height_mm + 20.0)
    x0, y0 = 10.0, 10.0
    cax = fig.add_axes([x0 / fw_mm, y0 / fh_mm, bar_w_mm / fw_mm, bar_height_mm / fh_mm])
    sm = ScalarMappable(norm=guide.norm, cmap=guide.cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    vlim = (float(guide.norm.vmin), float(guide.norm.vmax))
    _style_guide_bar(cb, vlim, guide.unit if title is None else title, active)
    fig.canvas.draw()
    _, right_mm, top_mm, bot_mm = _tight_deco_mm(cax, fig, fig.canvas.get_renderer(), (x0, y0, bar_w_mm, bar_height_mm))
    return (bar_w_mm, right_mm, top_mm, bot_mm)


def _measure_spec(key: Any, spec: PanelSpec, *, style: Any, dpi: int = 300) -> MeasuredSlot:
    """Measure one PanelSpec on a temporary Figure canvas."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from ._render._axes import panel_name

    active = resolve_style(style)

    if spec.kind == "single":
        # Run once to obtain natural_size_mm if caller didn't supply it.
        nat = spec.natural_size_mm
        guides: list[Guide] = []
        if nat is None:
            tmp_f = Figure(figsize=(100.0 * MM, 70.0 * MM), dpi=dpi, facecolor="#FFFFFF")
            FigureCanvasAgg(tmp_f)
            tmp_ax = tmp_f.add_axes([0.15, 0.2, 0.7, 0.6])
            with trial():
                res = spec.draw(tmp_ax)
            nat = getattr(res, "natural_size_mm", None) or (LAYOUT_TOKENS.ts_panel_w_mm, LAYOUT_TOKENS.ts_panel_h_mm)
        dw, dh = float(nat[0]), float(nat[1])
        pad = 35.0
        fw_mm, fh_mm = dw + 2 * pad, dh + 2 * pad
        fig = Figure(figsize=(fw_mm * MM, fh_mm * MM), dpi=dpi, facecolor="#FFFFFF")
        FigureCanvasAgg(fig)
        ax = fig.add_axes([pad / fw_mm, pad / fh_mm, dw / fw_mm, dh / fh_mm])
        res = spec.draw(ax)
        if hasattr(res, "guides") and res.guides:
            guides = list(res.guides)
        fig.canvas.draw()
        l_mm, r_mm, t_mm, b_mm = _tight_deco_mm(ax, fig, fig.canvas.get_renderer(), (pad, pad, dw, dh))
        return MeasuredSlot(
            key=key,
            data_w_mm=dw,
            data_h_mm=dh,
            left_mm=l_mm,
            right_mm=r_mm,
            top_mm=t_mm,
            bottom_mm=b_mm,
            guides=guides,
            extra={"ax": ax},
        )

    if spec.kind == "topo_single":
        d = float(spec.meta["diameter_mm"])
        ow_ratio, oh_ratio = _measure_topo_outline_ratio(spec.draw, style, dpi=dpi)
        ax_side = d / max(min(ow_ratio, oh_ratio), 0.5)
        pad = 25.0
        fw_mm, fh_mm = ax_side + 2 * pad, ax_side + 2 * pad
        fig = Figure(figsize=(fw_mm * MM, fh_mm * MM), dpi=dpi, facecolor="#FFFFFF")
        FigureCanvasAgg(fig)
        ax = fig.add_axes([pad / fw_mm, pad / fh_mm, ax_side / fw_mm, ax_side / fh_mm])
        res = spec.draw(ax)
        guides = list(getattr(res, "guides", ()) or ())
        fig.canvas.draw()
        _rp = ax.get_position()
        nat_aw = float(_rp.width) * fw_mm
        nat_ah = float(_rp.height) * fh_mm
        l_mm, r_mm, t_mm, b_mm = _tight_deco_mm(ax, fig, fig.canvas.get_renderer(), (pad, pad, ax_side, ax_side))
        return MeasuredSlot(
            key=key,
            data_w_mm=ax_side,
            data_h_mm=ax_side,
            left_mm=l_mm,
            right_mm=r_mm,
            top_mm=t_mm,
            bottom_mm=b_mm,
            guides=guides,
            extra={"head_diameter_mm": d, "ax_side_mm": ax_side, "ax_nat_mm": (nat_aw, nat_ah)},
        )

    if spec.kind == "grid":
        draw_fns = spec.meta["draw_fns"]
        nrow, ncol = int(spec.meta["nrow"]), int(spec.meta["ncol"])
        d = float(spec.meta["diameter_mm"])
        col_gap = float(spec.meta["col_gap_mm"])
        row_gap = float(spec.meta["row_gap_mm"])
        group_header = spec.meta.get("group_header")
        ow_ratio, oh_ratio = _measure_topo_outline_ratio(draw_fns[0], style, dpi=dpi)
        ax_side = d / max(min(ow_ratio, oh_ratio), 0.5)
        # Compact cell pitch based on head outline diameter (not huge axes box).
        step_x = ax_side + max(0.0, col_gap - (ax_side - d))
        step_x = max(d + 1.5, step_x)
        step_y = max(d + row_gap, ax_side + 2.5)
        gw = (ncol - 1) * step_x + ax_side
        gh = (nrow - 1) * step_y + ax_side
        inset = 0.5 * (ax_side - d) if spec.meta["flush"] else 0.0  # from the axes edge to the head
        pad = 25.0
        fw_mm, fh_mm = gw + 2 * pad, gh + 2 * pad
        fig = Figure(figsize=(fw_mm * MM, fh_mm * MM), dpi=dpi, facecolor="#FFFFFF")
        FigureCanvasAgg(fig)
        guides = []
        created = []
        for j, fn in enumerate(draw_fns):
            rr, cc = divmod(j, ncol)
            mx = pad + cc * step_x
            my = pad + (nrow - 1 - rr) * step_y
            tax = fig.add_axes([mx / fw_mm, my / fh_mm, ax_side / fw_mm, ax_side / fh_mm])
            res = fn(tax)
            if hasattr(res, "guides") and res.guides:
                guides.extend(res.guides)
            if group_header and j == 0:
                panel_name(tax, group_header, size=active.title_size, color=active.ink)
            created.append(tax)
        fig.canvas.draw()
        _rp0 = created[0].get_position()
        nat_g = (float(_rp0.width) * fw_mm, float(_rp0.height) * fh_mm)
        l_mm, r_mm, t_mm, b_mm = _group_tight_deco_mm(created, fig, fig.canvas.get_renderer(), (pad, pad, gw, gh))
        return MeasuredSlot(
            key=key,
            data_w_mm=gw - 2 * inset,
            data_h_mm=gh,
            left_mm=l_mm + inset,
            right_mm=r_mm + inset,
            top_mm=t_mm,
            bottom_mm=b_mm,
            guides=guides,
            extra={
                "inset_mm": inset,
                "ax_side_mm": ax_side,
                "ncol": ncol,
                "step_x": step_x,
                "step_y": step_y,
                "head_diameter_mm": d,
                "ax_nat_mm": nat_g,
            },
        )

    if spec.kind == "templates":
        n_t = int(spec.meta["n_templates"])
        d = float(spec.meta["diameter_mm"])
        gap = float(spec.meta["gap_mm"])
        gw = n_t * d + max(0, n_t - 1) * gap
        gh = d
        pad = 20.0
        fw_mm, fh_mm = gw + 2 * pad, gh + 2 * pad
        fig = Figure(figsize=(fw_mm * MM, fh_mm * MM), dpi=dpi, facecolor="#FFFFFF")
        FigureCanvasAgg(fig)
        t_axes = [fig.add_axes([(pad + i * (d + gap)) / fw_mm, pad / fh_mm, d / fw_mm, d / fh_mm]) for i in range(n_t)]
        res = spec.draw(t_axes)
        if spec.meta["title"]:
            named = any(getattr(t, "_brainplot_part", None) == "name" for ax in t_axes for t in ax.texts)
            spec.meta["letter_up"] = 1.6 * active.title_size if named else 0.0  # above the names of the maps
            look = {"size": active.title_size, "color": active.ink}
            panel_name(t_axes[0], spec.meta["title"], up=spec.meta["letter_up"], **look)
        guides = list(getattr(res, "guides", ()) or ())
        fig.canvas.draw()
        _rp0 = t_axes[0].get_position()
        nat_t = (float(_rp0.width) * fw_mm, float(_rp0.height) * fh_mm)
        l_mm, r_mm, t_mm, b_mm = _group_tight_deco_mm(t_axes, fig, fig.canvas.get_renderer(), (pad, pad, gw, gh))
        return MeasuredSlot(
            key=key,
            data_w_mm=gw,
            data_h_mm=gh,
            left_mm=max(l_mm, 1.5) if spec.label_panel else l_mm,  # the letter stands left of the first map
            right_mm=r_mm,
            top_mm=t_mm,
            bottom_mm=b_mm,
            guides=guides,
            extra={"templates": True, "head_diameter_mm": d, "step_x": d + gap, "ncol": n_t, "ax_nat_mm": nat_t},
        )

    if spec.kind == "stack":
        tw, th = spec.meta["top_size_mm"]
        bw, bh = spec.meta["bottom_size_mm"]
        gap = float(spec.meta["gap_mm"])
        title = spec.meta.get("title")
        dw = max(float(tw), float(bw))
        dh = float(th) + gap + float(bh)
        pad = 28.0
        fw_mm, fh_mm = dw + 2 * pad, dh + 2 * pad
        fig = Figure(figsize=(fw_mm * MM, fh_mm * MM), dpi=dpi, facecolor="#FFFFFF")
        FigureCanvasAgg(fig)
        ax_top = fig.add_axes([pad / fw_mm, (pad + float(bh) + gap) / fh_mm, float(tw) / fw_mm, float(th) / fh_mm])
        ax_bot = fig.add_axes([pad / fw_mm, pad / fh_mm, float(bw) / fw_mm, float(bh) / fh_mm])
        res_t = spec.meta["top_draw"](ax_top)
        res_b = spec.meta["bottom_draw"](ax_bot)
        if title:
            panel_name(ax_top, title, size=active.title_size, color=active.ink)
        guides = list(getattr(res_t, "guides", ()) or ()) + list(getattr(res_b, "guides", ()) or ())
        fig.canvas.draw()
        l_mm, r_mm, t_mm, b_mm = _group_tight_deco_mm(
            [ax_top, ax_bot], fig, fig.canvas.get_renderer(), (pad, pad, dw, dh)
        )
        return MeasuredSlot(
            key=key, data_w_mm=dw, data_h_mm=dh, left_mm=l_mm, right_mm=r_mm, top_mm=t_mm, bottom_mm=b_mm, guides=guides
        )

    raise ValueError(f"Unknown PanelSpec kind: {spec.kind!r}")


def _deduplicate_guides(measured: Mapping[Any, MeasuredSlot]) -> tuple[list[LegendGuide], list[ColorGuide]]:
    """Deduplicate LegendGuide (by entries) and ColorGuide (by quantity, cmap, vmin, vmax)."""
    leg_seen: dict[tuple, LegendGuide] = {}
    col_seen: dict[tuple, ColorGuide] = {}
    for m in measured.values():
        for g in m.guides:
            if isinstance(g, LegendGuide):
                if g.entries not in leg_seen:
                    leg_seen[g.entries] = g
            elif isinstance(g, ColorGuide):
                k = g.dedup_key
                if k not in col_seen:
                    col_seen[k] = g
    return list(leg_seen.values()), list(col_seen.values())


def _outer_labels(
    specs: Mapping[Any, PanelSpec], spans: Mapping[Any, tuple[slice, slice]], axes: str
) -> dict[Any, PanelSpec]:
    """Drop the x labels of panels with another panel below them, and the y labels of panels with one to their left."""

    def inner(draw, x, y):
        def f(ax):
            out = draw(ax)
            if x:
                ax.set_xlabel("")
                ax.tick_params(labelbottom=False)
            if y:
                ax.set_ylabel("")
                ax.tick_params(labelleft=False)
            return out

        return f

    out = dict(specs)
    single = [k for k, s in specs.items() if s.kind == "single"]
    for k in single:
        rows, cols = spans[k]
        x = "x" in axes and any(spans[j][1] == cols and spans[j][0].start >= rows.stop for j in single)
        y = "y" in axes and any(spans[j][0] == rows and spans[j][1].stop <= cols.start for j in single)
        if x or y:
            out[k] = replace(specs[k], draw=inner(specs[k].draw, x, y))
    return out


def _justify_rows(
    grid: Sequence[Sequence[Any]],
    measured: dict[Any, MeasuredSlot],
    guides: Mapping[Any, tuple[float, ...]],
    flexible: Collection[Any],
    beside_bar: Mapping[Any, Any],
    margin: float,
    gap: float,
    max_w: float,
) -> tuple[float, dict[Any, float]]:
    """Give all rows the same left and right edge by widening the ``flexible`` panels; places go into ``measured``.

    A row without such a panel gets larger gaps instead, first between the heads of its scalp maps, then between its
    panels; a panel that is alone in its row stands in the middle when much room is left.

    Returns the width of the figure and the left edge of each colour bar. Rows with equally many cells line up too;
    a panel in ``beside_bar`` leaves as much room as that bar takes in another row.
    """
    rows = [[k for k in row if k in measured or k in guides and str(k).startswith("cbar")] for row in grid]
    rows = [[c for k in row for c in ([k, (beside_bar[k],)] if beside_bar.get(k) in guides else [k])] for row in rows]
    guides = {**guides, **{(bar,): guides[bar] for bar in beside_bar.values() if bar in guides}}
    rows = [r for r in rows if r]

    def sides(k: Any) -> tuple[float, float, float]:
        if k in measured:
            return measured[k].left_mm, measured[k].data_w_mm, measured[k].right_mm
        w, _, left, right, *_ = guides[k]
        return left, w, right

    left = {(r, i): sides(k)[0] for r, row in enumerate(rows) for i, k in enumerate(row)}
    right = {(r, i): sides(k)[2] for r, row in enumerate(rows) for i, k in enumerate(row)}
    for side, at in ((left, lambda row, i: i), (right, lambda row, i: i - len(row))):
        groups: dict[Any, list[tuple[int, int]]] = {}
        for r, i in side:
            outer = at(rows[r], i) == (0 if side is left else -1)
            groups.setdefault("edge" if outer else (len(rows[r]), i), []).append((r, i))
        for cells in groups.values():
            most = max(side[c] for c in cells)
            side.update(dict.fromkeys(cells, most))

    def before(row: Sequence[Any], i: int) -> float:
        return 0.0 if i == 0 else float(LAYOUT_TOKENS.cbar_gap_mm) if row[i] in guides else gap

    rest = [sum(left[r, i] + right[r, i] + before(row, i) for i in range(len(row))) for r, row in enumerate(rows)]
    widths = [sum(sides(k)[1] for k in row) for row in rows]
    natural = [2 * margin + rest[r] + widths[r] for r in range(len(rows))]
    width, bars = min(max_w, max(natural)), {}
    for r, row in enumerate(rows):
        spare, flex = width - natural[r], [k for k in row if k in flexible]
        room = sum(sides(k)[1] for k in flex)
        if flex and room + spare < _NARROWEST * room:
            raise ValueError(
                f"Row {r + 1} needs {natural[r]:.0f} mm and has {width:.0f}; put its panels on more rows, or give fewer."
            )
        between = (
            {} if flex else {k: n for k in row if k in measured and (n := measured[k].extra.get("ncol", 1) - 1) > 0}
        )
        for k, n in between.items():
            m = measured[k]
            step, d = m.extra["step_x"], m.extra["head_diameter_mm"]
            most = _MAX_SPREAD["templates" if "templates" in m.extra else "grid"]
            wider = max(0.0, min(spare / sum(between.values()), (1 + most) * d - step))
            measured[k] = replace(m, data_w_mm=m.data_w_mm + n * wider, extra={**m.extra, "step_x": step + wider})
        inner = [k for k in row[1:] if k not in guides]
        left_over = 0.0 if flex else width - natural[r] - sum(sides(k)[1] for k in row) + widths[r]
        x = margin
        for i, k in enumerate(row):
            x += before(row, i) + left[r, i] + (left_over / len(inner) if k in inner else 0.0)
            w = sides(k)[1]
            if k in flex:
                w += spare * w / room
            if k in guides:
                bars[k] = x
            else:
                m = measured[k]
                measured[k] = replace(m, data_w_mm=w, extra={**m.extra, "x0_mm": x})
            x += w + right[r, i]
        shown = [k for k in row if k not in guides]
        if len(shown) == 1 and not flex:
            m = measured[shown[0]]
            if "templates" in m.extra or left_over > _MUCH_ROOM * width:
                _centre(measured, shown[0], x, width - margin, with_letter="ax" in m.extra)
                bars |= {k: bars[k] + 0.5 * (width - margin - x) for k in row if k in bars}
    return width, bars


def _centre(measured: dict[Any, MeasuredSlot], key: Any, end: float, edge: float, with_letter: bool = False) -> None:
    """Set a row that ends at ``end`` in the middle of the room up to ``edge``; the letter of maps stays at the left."""
    m = measured[key]
    aside = 0.5 * (edge - end)
    letter = {} if with_letter else {"letter_mm": m.extra.get("inset_mm", 0.0) - aside}
    measured[key] = replace(m, extra={**m.extra, "x0_mm": m.extra["x0_mm"] + aside, **letter})


def _assign_colorbars(
    slots: Sequence[Any],
    guides: Sequence[ColorGuide],
    measured: Mapping[Any, MeasuredSlot],
    spans: Mapping[Any, tuple[slice, slice]],
) -> dict[Any, ColorGuide]:
    """The scale each colorbar slot shows: the one it names, else that of the panels in its rows, else by order."""
    out: dict[Any, ColorGuide] = {}
    for i, slot in enumerate(slots):
        _, _, name = slot.partition(":")
        rows = spans[slot][0]
        named = [g for g in guides if name and name in (g.quantity, g.unit)]
        beside = (
            g
            for k, m in measured.items()
            if spans[k][0].start < rows.stop and spans[k][0].stop > rows.start
            for g in m.guides
            if isinstance(g, ColorGuide)
        )
        guide = named[0] if named else next(beside, guides[i] if i < len(guides) else None)
        if guide is not None:
            out[slot] = guide
    return out


def compose_mosaic(
    layout: str | Sequence[Sequence[Any]],
    panels: Mapping[Any, PanelSpec | Callable[[Any], Any]],
    *,
    guide_areas: Mapping[str, Any] | None = None,
    panel_gap_mm: float | None = None,
    panel_label_extra_mm: float | None = None,
    outer_margin_mm: float | None = None,
    max_width_mm: float | None = None,
    legend_ncol: int | None = None,
    cbar_titles: Mapping[str, str] | None = None,
    cbar_height_by_group: Mapping[str, float] | None = None,
    inset_fn: Callable[[Any, dict[Any, Any]], None] | None = None,
    extra_guides: Sequence[Guide] | None = None,
    dpi: int = 300,
    style: Any = None,
    kind: str = "mosaic",
    label_panels: bool = True,
    clear_titles: bool = True,
    outer_labels: str = "",
    legend_inside: bool = False,
    keys: Mapping[str, tuple[LegendGuide, Sequence[Any]]] | None = None,
    justify: Collection[Any] | None = None,
    beside_bar: Mapping[Any, Any] | None = None,
) -> Display:
    """Measure, place, draw guides, and apply house rules for a multi-panel mosaic figure.

    Follows ``docs/review/compose-layout-spec.md`` strictly:
    - Panels are measured at their natural data-box sizes on temporary canvases.
    - Columns align data-box left edges; rows align data-box top edges.
    - Total figure width is driven by content (never padded to 88/120/180 mm).
    - If total width exceeds ``max_width_mm`` (180 mm), all geometry scales uniformly
      by ``s = max_width_mm / width`` without scaling fonts; raises ``ValueError`` if ``s < 0.8``.
    - Guides (legends and colorbars) are deduplicated, measured, and drawn into
      reserved slots after panels are placed.
    - ``outer_labels`` (``"x"``, ``"y"`` or ``"xy"``) names the axes the panels share: only the lowest panel of a
      column and the leftmost of a row then keep those labels.
    - ``legend_inside``: a key that one panel alone needs goes into a free corner of that panel and its slot is
      dropped; with no corner free it stays in its slot.
    - ``keys`` gives the key of each legend slot and the panels it is for, instead of one key per different look.
    - ``justify`` names the panels that may become wider or narrower so that all rows end at the same edges; rows then
      no longer share columns, and a bar ``cbar:<panel>`` belongs to the panel of that name (used by ``bp.compose``).
    """
    asked = dict(locals())
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.cm import ScalarMappable
    from matplotlib.figure import Figure

    from ._render._axes import KEY_CORNERS, house_font, key_inside, panel_name, shift_key
    from .mosaic import _extract_spans, _index_to_panel_label, _parse_layout

    active = resolve_style(style)

    gap = float(LAYOUT_TOKENS.combo_gap_mm if panel_gap_mm is None else panel_gap_mm)
    lbl_extra = float(LAYOUT_TOKENS.panel_label_extra_mm if panel_label_extra_mm is None else panel_label_extra_mm)
    margin = float(LAYOUT_TOKENS.outer_margin_mm if outer_margin_mm is None else outer_margin_mm)
    max_w = float(LAYOUT_TOKENS.max_fig_width_mm if max_width_mm is None else max_width_mm)
    min_s = float(LAYOUT_TOKENS.min_scale_factor)

    grid = _parse_layout(layout)
    nrows = len(grid)
    ncols = len(grid[0])
    spans = _extract_spans(grid)

    # Identify guide slot keys vs panel slot keys.
    def _is_legend_slot(k: Any) -> bool:
        return isinstance(k, str) and (k == "legend" or k.startswith("legend:"))

    def _only_legend(row: Sequence[Any]) -> bool:
        return any(map(_is_legend_slot, row)) and all(_is_legend_slot(k) or k in (".", None) for k in row)

    def _is_cbar_slot(k: Any) -> bool:
        return isinstance(k, str) and (k == "cbar" or k.startswith("cbar:"))

    panel_keys_in_order: list[Any] = []
    legend_slots: list[Any] = []
    cbar_slots: list[Any] = []
    for k in spans:
        if _is_legend_slot(k):
            legend_slots.append(k)
        elif _is_cbar_slot(k):
            cbar_slots.append(k)
        elif k in panels:
            panel_keys_in_order.append(k)

    specs = {k: panels[k] if isinstance(panels[k], PanelSpec) else panel_spec(panels[k]) for k in panel_keys_in_order}
    specs = _outer_labels(specs, spans, outer_labels)

    # Step 1: Measure every panel at its natural size.
    with trial():
        measured = {k: _measure_spec(k, spec, style=style, dpi=dpi) for k, spec in specs.items()}

    # Collect & deduplicate guides.
    leg_guides, col_guides = _deduplicate_guides(measured)
    if extra_guides:
        seen_leg = {g.entries for g in leg_guides}
        seen_col = {g.dedup_key for g in col_guides}
        for g in extra_guides:
            if isinstance(g, LegendGuide) and g.entries not in seen_leg:
                leg_guides.append(g)
                seen_leg.add(g.entries)
            elif isinstance(g, ColorGuide) and g.dedup_key not in seen_col:
                col_guides.append(g)
                seen_col.add(g.dedup_key)

    if keys is not None:
        leg_guides = [guide for guide, _ in keys.values()]

    # Match color guides to cbar slots.
    bar_look = shared_colorbar() if cbar_slots else {}
    cbar_assign = _assign_colorbars(cbar_slots, col_guides, measured, spans) if bar_look is not None else {}
    if justify is not None and bar_look is not None:
        owned = {s: measured[s.partition(":")[2]].guides for s in cbar_slots}
        cbar_assign = {s: next(g for g in gs if isinstance(g, ColorGuide)) for s, gs in owned.items()}

    # Match legend guides to legend slots.
    leg_assign: dict[Any, LegendGuide] = {}
    key_ncol: dict[Any, int] = {}
    key_look = shared_legend(active) if legend_slots and leg_guides else None
    key_loc = key_look.pop("loc") if key_look else None
    alone = {}  # panels that hold the only curves of a key
    for guide in leg_guides if legend_inside else ():
        holders = (
            [k for k, m in measured.items() if guide.entries in [getattr(g, "entries", None) for g in m.guides]]
            if keys is None
            else next(held for g, held in keys.values() if g is guide)
        )
        if len(holders) == 1 and "ax" in measured[holders[0]].extra:
            alone[holders[0]] = guide
    corners = [key_loc] if key_loc else KEY_CORNERS
    if key_loc not in ((None, "above", *KEY_CORNERS) if alone else (None,)):
        raise ValueError(
            f"the key of this figure has its own place; legend_loc={key_loc!r} has no effect here."
            + f" It can be one of {('above', *KEY_CORNERS)}." * bool(alone)
        )

    def draw_inside(ax, guide):
        look = {"prop": house_font(key_look["size"]), "labelcolor": key_look["color"]}
        return key_inside(
            ax, _key_handles(guide), [e[0] for e in guide.entries], ncol=key_look["ncol"], corners=corners, **look
        )

    wanted = key_look and key_loc != "above"
    inside = {k: g for k, g in alone.items() if wanted and draw_inside(measured[k].extra["ax"], g)}
    if inside:
        leg_guides = [g for g in leg_guides if g not in inside.values()]
        dropped, legend_slots = legend_slots[len(leg_guides) :], legend_slots[: len(leg_guides)]
        grid = [
            ["." if k in dropped else k for k in row]
            for row in grid
            if not (_only_legend(row) and all(k in (*dropped, ".", None) for k in row))
        ]
        spans, nrows = _extract_spans(grid), len(grid)
    if key_look is not None:
        legend_ncol = key_look["ncol"] or legend_ncol
        for idx, lk in enumerate(legend_slots):
            if idx < len(leg_guides):
                leg_assign[lk] = leg_guides[idx]

    # Measure guide boxes.
    measured_guides: dict[Any, tuple[float, float, float, float, float, float]] = {}
    # (data_w, data_h, left_deco, right_deco, top_deco, bot_deco)
    for lk, lg in leg_assign.items():
        cols = spans[lk][1]
        room = max(
            sum(
                m.data_w_mm
                for k, m in measured.items()
                if spans[k][0].start <= r < spans[k][0].stop and cols.start <= spans[k][1].start < cols.stop
            )
            for r in range(nrows)
        )
        for ncol in [legend_ncol] if legend_ncol else [c for c in key_columns(range(len(lg.entries))) if c <= 8]:
            lw_mm, lh_mm = _measure_legend_guide_mm(lg, style=style, ncol=ncol, size=key_look["size"], dpi=dpi)
            key_ncol[lk] = int(ncol)
            if lw_mm <= room:  # no wider than its panels
                break
        measured_guides[lk] = (lw_mm, lh_mm, 0.0, 0.0, 0.0, 0.0)

    cbar_meta: dict[Any, dict[str, Any]] = {}
    for ck, cg in cbar_assign.items():
        # Determine bar height from the topomap group height it serves.
        r_slice, _ = spans[ck]
        if cbar_height_by_group and ck in cbar_height_by_group:
            bh_mm = float(cbar_height_by_group[ck])
        else:
            # Find panels sharing rows with this cbar slot and matching this ColorGuide.
            serving = [
                measured[pk]
                for pk in panel_keys_in_order
                if spans[pk][0].start < r_slice.stop
                and spans[pk][0].stop > r_slice.start
                and any(isinstance(g, ColorGuide) and g.dedup_key == cg.dedup_key for g in measured[pk].guides)
            ]
            if serving:
                bh_mm = max(m.extra.get("head_diameter_mm", m.data_h_mm) for m in serving) * 0.9
                # If a single row has multiple stacked heads (e.g. grid 2x3), span that group's height.
                if serving[0].data_h_mm > serving[0].extra.get("head_diameter_mm", serving[0].data_h_mm) * 1.2:
                    bh_mm = serving[0].data_h_mm * 0.85
                elif len(serving) > 1 and (r_slice.stop - r_slice.start) > 1:
                    bh_mm = min(45.0, max(m.data_h_mm for m in serving) * 1.2)
            else:
                bh_mm = 20.0
        title = cbar_titles.get(ck) if cbar_titles else None
        bar_w, r_deco, t_deco, b_deco = _measure_color_guide_mm(
            cg, bar_height_mm=bh_mm, title=title, style=style, dpi=dpi
        )
        measured_guides[ck] = (bar_w, bh_mm, 0.0, r_deco, t_deco, b_deco)
        cbar_meta[ck] = {"title": title, "bar_h_mm": bh_mm}

    # Step 2: Solve column widths and row heights from single-cell slots first.
    col_left = [0.0] * ncols
    col_data_w = [0.0] * ncols
    col_right = [0.0] * ncols
    row_top = [0.0] * nrows
    row_data_h = [0.0] * nrows
    row_bot = [0.0] * nrows

    # Determine which panels receive a panel letter.
    labeled_keys: list[Any] = []
    if label_panels and len(specs) > 1:
        labeled_keys = [k for k, spec in specs.items() if spec.label_panel]

    for k in panel_keys_in_order:
        r_sl, c_sl = spans[k]
        m = measured[k]
        extra_top = lbl_extra if k in labeled_keys else 0.0
        if c_sl.stop - c_sl.start == 1:
            c = c_sl.start
            col_left[c] = max(col_left[c], m.left_mm)
            col_data_w[c] = max(col_data_w[c], m.data_w_mm)
            col_right[c] = max(col_right[c], m.right_mm)
        if r_sl.stop - r_sl.start == 1:
            r = r_sl.start
            row_top[r] = max(row_top[r], m.top_mm + extra_top)
            row_data_h[r] = max(row_data_h[r], m.data_h_mm)
            row_bot[r] = max(row_bot[r], m.bottom_mm)

    for gk, (gw, gh, gl, gr, gt, gb) in measured_guides.items():
        r_sl, c_sl = spans[gk]
        if c_sl.stop - c_sl.start == 1:
            c = c_sl.start
            if _is_legend_slot(gk):
                # A legend may use the whole column, axis labels included; widen only if it still does not fit.
                col_right[c] += max(0.0, gw - (col_left[c] + col_data_w[c] + col_right[c]))
            else:
                col_left[c] = max(col_left[c], gl)
                col_data_w[c] = max(col_data_w[c], gw)
                col_right[c] = max(col_right[c], gr)
        if r_sl.stop - r_sl.start == 1:
            r = r_sl.start
            row_top[r] = max(row_top[r], gt)
            row_data_h[r] = max(row_data_h[r], gh)
            row_bot[r] = max(row_bot[r], gb)

    col_total = [col_left[c] + col_data_w[c] + col_right[c] for c in range(ncols)]
    row_total = [row_top[r] + row_data_h[r] + row_bot[r] for r in range(nrows)]

    # Gap between consecutive columns/rows: cbar sits at 2.5 mm from adjacent panel;
    # keep legend column tightly glued (3.0 mm) to the panel group it serves (R4).
    def _is_legend_col(c: int) -> bool:
        cells = [grid[r][c] for r in range(nrows) if grid[r][c] != "."]
        return bool(cells) and all(_is_legend_slot(x) for x in cells)

    col_gaps: list[float] = []
    for c in range(ncols - 1):
        right_is_cbar = any(_is_cbar_slot(grid[r][c + 1]) for r in range(nrows) if grid[r][c + 1] != ".")
        left_is_leg = _is_legend_col(c)
        right_is_leg = _is_legend_col(c + 1)
        if right_is_cbar:
            col_gaps.append(float(LAYOUT_TOKENS.cbar_gap_mm))
        elif left_is_leg or right_is_leg:
            col_gaps.append(3.0)
        else:
            col_gaps.append(gap)
    row_gaps: list[float] = []
    for r in range(nrows - 1):
        row_gaps.append(3.0 if _only_legend(grid[r + 1]) else gap)

    total_w = 2.0 * margin + sum(col_total) + sum(col_gaps)
    total_h = 2.0 * margin + sum(row_total) + sum(row_gaps)

    # Check multi-column spanning panels (e.g. templates row spanning 2 cols).
    for k in panel_keys_in_order:
        r_sl, c_sl = spans[k]
        m = measured[k]
        if c_sl.stop - c_sl.start > 1:
            span_w = sum(col_total[c_sl]) + sum(col_gaps[c_sl.start : c_sl.stop - 1])
            need_w = m.left_mm + m.data_w_mm + m.right_mm
            if need_w > span_w:
                deficit = need_w - span_w
                # Distribute deficit to last spanned column.
                col_data_w[c_sl.stop - 1] += deficit
                col_total[c_sl.stop - 1] += deficit
                total_w += deficit
        if r_sl.stop - r_sl.start > 1:
            span_h = sum(row_total[r_sl]) + sum(row_gaps[r_sl.start : r_sl.stop - 1])
            extra_top = lbl_extra if k in labeled_keys else 0.0
            need_h = m.top_mm + extra_top + m.data_h_mm + m.bottom_mm
            if need_h > span_h:
                deficit = need_h - span_h
                row_data_h[r_sl.stop - 1] += deficit
                row_total[r_sl.stop - 1] += deficit
                total_h += deficit

    bar_x: dict[Any, float] = {}
    if justify is not None:
        total_w, bar_x = _justify_rows(grid, measured, measured_guides, justify, beside_bar or {}, margin, gap, max_w)

    # Scaling guard per compose-layout-spec §3.4.
    scale = 1.0
    if total_w > max_w + 1e-6:
        scale = max_w / total_w
        if scale < min_s:
            raise ValueError(
                f"Composed figure natural width ({total_w:.1f} mm) exceeds {max_w:.0f} mm "
                f"(scale s={scale:.2f} < {min_s:.2f}). Wrap panels onto more rows or reduce panel count."
            )

    def sc(v: float) -> float:
        return v * scale

    fig_w_mm = sc(total_w)
    fig_h_mm = sc(total_h)

    # Column x0 starts (mm from left).
    col_x0: list[float] = []
    cur_x = margin
    for c in range(ncols):
        col_x0.append(cur_x)
        cur_x += col_total[c] + (col_gaps[c] if c < ncols - 1 else 0.0)

    # Row y1 tops (mm from bottom, top row has largest y1).
    row_y1: list[float] = []
    cur_y = total_h - margin
    for r in range(nrows):
        row_y1.append(cur_y)
        cur_y -= row_total[r] + (row_gaps[r] if r < nrows - 1 else 0.0)

    def data_span(k: Any) -> tuple[float, float]:
        first, last = spans[k][1].start, spans[k][1].stop - 1
        return col_x0[first] + col_left[first], col_x0[last] + col_left[last] + col_data_w[last]

    def spread_row(k: Any) -> None:
        """Set the outer heads of a row of maps flush with the data boxes of the panels in the same columns.

        Beside another row of maps the heads keep half a gap at both ends, so the two rows stay two groups.
        """
        spec, m, (rows, cols) = specs[k], measured[k], spans[k]
        n = int(spec.meta.get("n_templates") or spec.meta.get("ncol") or 0)
        wide = [spans[j][1] for j in specs if specs[j].kind in ("single", "stack")]
        if n < 2 or not spec.meta.get("spread"):
            return
        if not any(c.start >= cols.start and c.stop <= cols.stop for c in wide):
            return
        x0, x1 = data_span(k)
        d = float(spec.meta["diameter_mm"])
        gap_new = (x1 - x0 - n * d) / (n - 1)
        beside = [data_span(j) for j in specs if j != k and spans[j][0] == rows and specs[j].meta.get("spread")]
        inset = 0.0
        if any(max(x0 - right, left - x1) < 1.5 * gap_new for left, right in beside):
            gap_new = (x1 - x0) / n - d
            inset = 0.5 * gap_new
        gap = float(spec.meta.get("gap_mm", spec.meta.get("col_gap_mm")))
        if spec.kind == "templates" and gap_new > _MAX_SPREAD["templates"] * d and not beside:
            measured[k] = replace(m, extra={**m.extra, "x0_mm": x0})
            _centre(measured, k, x0 + n * d + (n - 1) * gap, x1)
            return
        if not gap < gap_new <= _MAX_SPREAD[spec.kind] * d:
            return
        extra = {"step_x": d + gap_new, "x0_mm": x0 + inset}
        if spec.kind == "grid":
            extra["inset_mm"] = 0.5 * (m.extra["ax_side_mm"] - d)
        measured[k] = replace(m, extra={**m.extra, **extra})

    for k in specs:
        spread_row(k)

    # Create root Figure with layout_engine="none".
    fig = Figure(figsize=(fig_w_mm * MM, fig_h_mm * MM), dpi=dpi, facecolor=active.facecolor, layout="none")
    FigureCanvasAgg(fig)
    fig._brainplot_compose_scale = scale
    fig._brainplot_natural_sizes_mm = {}

    placed_axes: dict[Any, Any] = {}
    lead_axes: dict[Any, Any] = {}

    def letter_shift(k: Any) -> float:
        """Points from the axes edge to the panel edge, where letters and names line up."""
        return sc(measured[k].extra.get("letter_mm", measured[k].extra.get("inset_mm", 0.0))) * 72 / 25.4

    def letter_rise(k: Any) -> float:
        """Points from the top of a panel set in the middle of its row to the top of the row."""
        lower = 0.5 * (row_data_h[spans[k][0].start] - measured[k].data_h_mm) if specs[k].meta.get("middle") else 0.0
        return specs[k].meta.get("letter_up", 0.0) + sc(lower) * 72 / 25.4

    # Place panels at exact mm positions (aligned by data-box left edge & top edge).
    for k, spec in specs.items():
        m = measured[k]
        r_sl, c_sl = spans[k]
        r0, c0 = r_sl.start, c_sl.start

        if "x0_mm" in m.extra:
            dx0 = m.extra["x0_mm"]
        elif c_sl.stop - c_sl.start == 1:
            dx0 = col_x0[c0] + col_left[c0]
        else:
            span_w = sum(col_total[c_sl]) + sum(col_gaps[c_sl.start : c_sl.stop - 1])
            dx0 = col_x0[c0] + max(m.left_mm, 0.5 * (span_w - m.data_w_mm))

        dy1 = row_y1[r0] - row_top[r0]
        if spec.meta.get("middle"):
            dy1 -= 0.5 * (row_data_h[r0] - m.data_h_mm)
        dy0 = dy1 - m.data_h_mm

        if spec.kind == "single":
            ax = fig.add_axes(
                [sc(dx0) / fig_w_mm, sc(dy0) / fig_h_mm, sc(m.data_w_mm) / fig_w_mm, sc(m.data_h_mm) / fig_h_mm]
            )
            spec.draw(ax)
            placed_axes[k] = ax
            lead_axes[k] = ax
            fig._brainplot_natural_sizes_mm[id(ax)] = (m.data_w_mm, m.data_h_mm)

        elif spec.kind == "topo_single":
            ax_side = m.extra["ax_side_mm"]
            ax = fig.add_axes([sc(dx0) / fig_w_mm, sc(dy0) / fig_h_mm, sc(ax_side) / fig_w_mm, sc(ax_side) / fig_h_mm])
            spec.draw(ax)
            placed_axes[k] = ax
            lead_axes[k] = ax
            fig._brainplot_natural_sizes_mm[id(ax)] = m.extra.get("ax_nat_mm", (ax_side, ax_side))

        elif spec.kind == "grid":
            draw_fns = spec.meta["draw_fns"]
            ncol_g = int(spec.meta["ncol"])
            nrow_g = int(spec.meta["nrow"])
            ax_side = m.extra["ax_side_mm"]
            step_x = m.extra["step_x"]
            step_y = m.extra["step_y"]
            group_header = spec.meta.get("group_header")
            g_axes = []
            for j, fn in enumerate(draw_fns):
                rr, cc = divmod(j, ncol_g)
                mx = dx0 - m.extra["inset_mm"] + cc * step_x
                my = dy0 + (nrow_g - 1 - rr) * step_y
                tax = fig.add_axes(
                    [sc(mx) / fig_w_mm, sc(my) / fig_h_mm, sc(ax_side) / fig_w_mm, sc(ax_side) / fig_h_mm]
                )
                fn(tax)
                if group_header and j == 0:
                    look = {"size": active.title_size, "color": active.ink}
                    panel_name(tax, group_header, right=letter_shift(k), up=letter_rise(k), **look)
                g_axes.append(tax)
                fig._brainplot_natural_sizes_mm[id(tax)] = m.extra.get("ax_nat_mm", (ax_side, ax_side))
            placed_axes[k] = g_axes
            lead_axes[k] = g_axes[0]

        elif spec.kind == "templates":
            n_t, d_t, step_x = m.extra["ncol"], m.extra["head_diameter_mm"], m.extra["step_x"]
            t_axes = [
                fig.add_axes(
                    [sc(dx0 + i * step_x) / fig_w_mm, sc(dy0) / fig_h_mm, sc(d_t) / fig_w_mm, sc(d_t) / fig_h_mm]
                )
                for i in range(n_t)
            ]
            spec.draw(t_axes)
            if spec.meta["title"]:
                look = {"size": active.title_size, "color": active.ink}
                panel_name(t_axes[0], spec.meta["title"], right=letter_shift(k), up=letter_rise(k), **look)
            for tax in t_axes:
                fig._brainplot_natural_sizes_mm[id(tax)] = m.extra.get("ax_nat_mm", (d_t, d_t))
            placed_axes[k] = t_axes
            lead_axes[k] = t_axes[0]

        elif spec.kind == "stack":
            tw, th = spec.meta["top_size_mm"]
            bw, bh = spec.meta["bottom_size_mm"]
            sgap = float(spec.meta["gap_mm"])
            title = spec.meta.get("title")
            ax_top = fig.add_axes(
                [
                    sc(dx0) / fig_w_mm,
                    sc(dy0 + float(bh) + sgap) / fig_h_mm,
                    sc(float(tw)) / fig_w_mm,
                    sc(float(th)) / fig_h_mm,
                ]
            )
            ax_bot = fig.add_axes(
                [sc(dx0) / fig_w_mm, sc(dy0) / fig_h_mm, sc(float(bw)) / fig_w_mm, sc(float(bh)) / fig_h_mm]
            )
            spec.meta["top_draw"](ax_top)
            spec.meta["bottom_draw"](ax_bot)
            if title:
                panel_name(ax_top, title, size=active.title_size, color=active.ink)
            fig._brainplot_natural_sizes_mm[id(ax_top)] = (float(tw), float(th))
            fig._brainplot_natural_sizes_mm[id(ax_bot)] = (float(bw), float(bh))
            placed_axes[k] = [ax_top, ax_bot]
            lead_axes[k] = ax_top

    # Optional inset topomap placement (needs placed parent waveform axes).
    if inset_fn is not None:
        inset_axes_or_guides = inset_fn(fig, lead_axes)
        if inset_axes_or_guides:
            for item in inset_axes_or_guides:
                if isinstance(item, ColorGuide):
                    if item.dedup_key not in {g.dedup_key for g in col_guides}:
                        col_guides.append(item)
                        # Assign to matching cbar slot if unassigned
                        for ck in cbar_slots:
                            if ck not in cbar_assign:
                                cbar_assign[ck] = item
                                break

    # Named template maps are the key of the states in the other panels.
    states = {
        t.get_text() for k, s in specs.items() if s.kind == "templates" for ax in placed_axes[k] for t in ax.texts
    }
    for ax in fig.axes if states else ():
        names = [n for n in ax.get_legend_handles_labels()[1] if not n.startswith("_")]
        if set(names) <= states:
            ax._brainplot_inline_legend_labels = tuple(names)

    # Step 3: Draw deduplicated guides into their reserved slots.
    if any(
        draw_inside(lead_axes[k], g) is None for k, g in inside.items()
    ):  # the trial did not show what is in the way
        return compose_mosaic(**{**asked, "legend_inside": False})
    for lk, lg in leg_assign.items():
        r_sl, c_sl = spans[lk]
        span_x0 = col_x0[c_sl.start]
        span_x1 = col_x0[c_sl.stop - 1] + col_total[c_sl.stop - 1]
        span_y1 = row_y1[r_sl.start]
        span_y0 = row_y1[r_sl.stop - 1] - row_total[r_sl.stop - 1]
        cx = 0.5 if justify is not None else sc(0.5 * (span_x0 + span_x1)) / fig_w_mm
        cy = sc(0.5 * (span_y0 + span_y1)) / fig_h_mm
        use_ncol = key_ncol[lk]
        handles = _key_handles(lg)
        key = fig.legend(
            handles=row_major(handles, use_ncol),
            loc="center",
            bbox_to_anchor=(cx, cy),
            ncol=use_ncol,
            frameon=False,
            prop=house_font(key_look["size"]),
            labelcolor=key_look["color"],
            columnspacing=1.2,
            handlelength=1.6,
            labelspacing=0.35,
            borderaxespad=0.0,
        )
        tag("legend", key)

    for ck, cg in cbar_assign.items():
        r_sl, c_sl = spans[ck]
        meta = cbar_meta[ck]
        bar_w_mm = float(LAYOUT_TOKENS.cbar_width_mm)
        bar_h_mm = float(meta["bar_h_mm"])
        cx0 = bar_x.get(ck, col_x0[c_sl.start])
        span_y1 = row_y1[r_sl.start]
        span_y0 = row_y1[r_sl.stop - 1] - row_total[r_sl.stop - 1]
        cy0 = 0.5 * (span_y0 + span_y1 - bar_h_mm)
        fig.canvas.draw()  # equal-aspect boxes settle only after a draw
        # Set the bar against the drawn head outlines (not the axes boxes, which hold the nose) of the group beside it.
        heads = [
            measure_head_outline_bbox_px(ax, fig.canvas.get_renderer())
            for pk in panel_keys_in_order
            if spans[pk][0].start < r_sl.stop
            and spans[pk][0].stop > r_sl.start
            and any(isinstance(g, ColorGuide) and g.dedup_key == cg.dedup_key for g in measured[pk].guides)
            for ax in (placed_axes[pk] if isinstance(placed_axes[pk], list) else [placed_axes[pk]])
        ]
        heads = [h for h in heads if h is not None]
        px_mm = 25.4 / float(fig.dpi) / scale
        if justify is not None and specs[ck.partition(":")[2]].kind == "single":  # level with the image it belongs to
            box = lead_axes[ck.partition(":")[2]].get_window_extent()
            cy0 = 0.5 * (box.y0 + box.y1) * px_mm - 0.5 * bar_h_mm
        elif cbar_height_by_group and ck in cbar_height_by_group:
            if heads:
                cy0 = 0.5 * (min(h[1] for h in heads) + max(h[3] for h in heads)) * px_mm - 0.5 * bar_h_mm
        else:
            if not heads:  # images (TFR, rasters): match the data box
                boxes = [
                    ax.get_window_extent()
                    for pk in panel_keys_in_order
                    if spans[pk][0].start < r_sl.stop
                    and spans[pk][0].stop > r_sl.start
                    and any(isinstance(g, ColorGuide) and g.dedup_key == cg.dedup_key for g in measured[pk].guides)
                    for ax in (placed_axes[pk] if isinstance(placed_axes[pk], list) else [placed_axes[pk]])
                ]
                heads = [(b.x0, b.y0, b.x1, b.y1) for b in boxes]
            if heads:
                cy0 = min(h[1] for h in heads) * px_mm
                bar_h_mm = max(h[3] for h in heads) * px_mm - cy0
        cax = fig.add_axes([sc(cx0) / fig_w_mm, sc(cy0) / fig_h_mm, sc(bar_w_mm) / fig_w_mm, sc(bar_h_mm) / fig_h_mm])
        sm = ScalarMappable(norm=cg.norm, cmap=cg.cmap)
        sm.set_array([])
        vlim = (float(cg.norm.vmin), float(cg.norm.vmax))
        cb = fig.colorbar(sm, cax=cax)
        _style_guide_bar(cb, vlim, cg.unit if meta["title"] is None else meta["title"], active)
        cb.ax.tick_params(labelsize=active.tick_size, width=0.4, length=2.0, colors=active.ink)
        cb.ax._brainplot_cbar_quantity = cg.quantity or cg.unit
        if bar_look:
            apply_look(cax, bar_look, "colorbar")

    # Step 4: Deterministic house rules (clear titles + bold lowercase 8 pt panel letters).
    def _is_cbar(ax):
        return bool(getattr(ax, "_colorbar", None)) or (ax.get_label() or "") == "<colorbar>"

    if clear_titles:
        for ax in fig.axes:
            if _is_cbar(ax) or getattr(ax, "_brainplot_keep_title", False):
                continue
            if ax.get_title():
                ax.set_title("")

    if labeled_keys:
        fp_panel = house_font(active.panel_label_size)
        for idx, pk in enumerate(labeled_keys):
            lbl = specs[pk].panel_label or _index_to_panel_label(idx, upper=active.panel_label_case == "upper")
            ax_lead = lead_axes[pk]
            shift_key(ax_lead, right=0.8 * active.panel_label_size)
            # Fixed offset from the data box, so letters in one row or column line up whatever the panel size.
            letter = ax_lead.annotate(
                lbl,
                (0.0, 1.0),
                xycoords="axes fraction",
                xytext=(-4.0 + letter_shift(pk), 4.0 + letter_rise(pk)),
                textcoords="offset points",
                annotation_clip=False,
                ha="left",
                va="bottom",
                color=active.ink,
                fontproperties=fp_panel,
                fontweight="bold",
            )
            letter._brainplot_letter = True

    fig._brainplot_compose_guides = {"legends": leg_guides, "colorbars": col_guides}
    fig._brainplot_compose_slots = {k: (v if isinstance(v, list) else [v]) for k, v in placed_axes.items()}
    return Display(fig, list(fig.axes), kind=kind)
