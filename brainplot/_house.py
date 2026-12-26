"""Canonical house settings and ERP geometry, extracted from the spec renderer.

No pyplot, backend selection, or global style changes. The spec renderer
keeps using the original options and geometry in milliseconds.
"""

from functools import lru_cache
from pathlib import Path
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator

from ._slide_helpers import TOPO as TOPO, common_sphere as common_sphere
from ._themes import register_theme_cmaps
from ._tokens import (
    DIVERGING_CMAP,
    CanvasTokens as CanvasTokens,
    ColorRoleTokens as ColorRoleTokens,
    DesignTokens as DesignTokens,
    FONT_ORDER as _FONT_ORDER,
    LANCET as _LANCET,
    LAYOUT_TOKENS as LAYOUT_TOKENS,
    LayoutTokens as LayoutTokens,
    MAGNITUDE_CMAP,
    MM as MM,
    MS_LANCET as _MS_LANCET,
    PALETTE_DEFINITIONS as PALETTE_DEFINITIONS,
    SpacingTokens as SpacingTokens,
    StrokeTokens as StrokeTokens,
    TOKEN_PRESETS,
    TypographyTokens as TypographyTokens,
    get_tokens as get_tokens,
    resolve_journal_width_mm as resolve_journal_width_mm,
    snap_width_mm as snap_width_mm,
)

FONT_ORDER = list(_FONT_ORDER)


@lru_cache(maxsize=1)
def register_bundled_fonts() -> tuple[str, ...]:
    """Register bundled Apache/OFL Arimo TTFs so layout matches Arial on headless hosts."""
    font_dir = Path(__file__).resolve().parent / "fonts"
    loaded = []
    if font_dir.is_dir():
        for ttf in sorted(font_dir.glob("*.ttf")):
            try:
                font_manager.fontManager.addfont(str(ttf))
                loaded.append(ttf.name)
            except Exception:
                pass
    return tuple(loaded)


register_theme_cmaps("house")  # every renderer imports this module before drawing

ERP_CMAP = DIVERGING_CMAP
ERP_WINDOW_V4 = dict(color="#EEF2F6", alpha=0.85, lw=0, zorder=0)  # cool soft window shading
MICROSTATE_TRACE = "#000000"
BUTTERFLY_TRACE = dict(alpha=0.45, lw=0.3, zorder=2)
BUTTERFLY_GFP = dict(lw=1.0, zorder=3)
GFP_TRACE = dict(lw=1.0, zorder=3)
TFR_SHADING = "gouraud"
TFR_HZ_TICKS = (4, 8, 13, 30)
TFR_CMAP = {"power": DIVERGING_CMAP, "itc": MAGNITUDE_CMAP}
CLUSTER_CMAP = {"signed": DIVERGING_CMAP, "F": MAGNITUDE_CMAP}

# Canonical physical panel sizes (mm) derived from LAYOUT_TOKENS
_W1 = LAYOUT_TOKENS.single_panel_fig_w_mm
PANEL_SIZE_MM: dict[str, tuple[float, float]] = {
    "erp": (_W1, 60.0),
    "waveform": (_W1, 60.0),
    "psd": (_W1, 48.0),
    "decoding": (_W1, 60.0),
    "behavior": (_W1, 60.0),
    "topomap": (LAYOUT_TOKENS.topo_single_fig_w_mm, LAYOUT_TOKENS.topo_single_fig_h_mm),
    "topomap_row": (120.0, 38.0),
    "butterfly": (_W1, 60.0),
    "gfp": (_W1, 60.0),
    "tfr": (_W1, 48.0),
    "matrix": (_W1, 60.0),
    "cluster": (_W1, 60.0),
}


def resolve_butterfly_colors(style=None) -> tuple[str, str]:
    """Return canonical ``(trace_color, gfp_color)`` avoiding default-blue regression on house presets."""
    from ._style import _PRESETS, _current_overrides, resolve_active_style
    from ._tokens import HOUSE_COLORS, OKABE_ITO_PRINT

    active = resolve_active_style(style)
    preset = _PRESETS.get(active.name)
    if preset is not None:
        is_default_palette = active.colors == preset.colors
    else:
        is_default_palette = active.colors in (HOUSE_COLORS, OKABE_ITO_PRINT, tuple(LANCET))
    has_text_override = "text_color" in _current_overrides.get() or (preset is not None and active.ink != preset.ink)
    use_active_ink = active.ppt_theme == "dark" or active.mode == "fidelity" or has_text_override

    if active.ppt_theme == "dark":
        trace_col = active.butterfly_color if is_default_palette else active.colors[0]
        return trace_col, active.ink
    house = active.name in ("brain-paper", "nature", "cell", "neuroimage", "elife")
    if house and is_default_palette:
        return active.butterfly_color, (active.ink if use_active_ink else MICROSTATE_TRACE)
    return active.colors[0], active.ink


WIDTH_PRESETS_MM: dict[str, float] = {
    "nature-89": TOKEN_PRESETS["nature"].canvas.single_col_mm,
    "nature-120": float(TOKEN_PRESETS["nature"].canvas.mid_col_mm),
    "nature-183": TOKEN_PRESETS["nature"].canvas.width_mm,
    "cell-85": TOKEN_PRESETS["cell"].canvas.single_col_mm,
    "cell-114": float(TOKEN_PRESETS["cell"].canvas.mid_col_mm),
    "cell-174": TOKEN_PRESETS["cell"].canvas.width_mm,
    "neuroimage-90": TOKEN_PRESETS["neuroimage"].canvas.single_col_mm,
    "neuroimage-190": TOKEN_PRESETS["neuroimage"].canvas.width_mm,
    "elife-88": TOKEN_PRESETS["elife"].canvas.single_col_mm,
    "elife-180": TOKEN_PRESETS["elife"].canvas.width_mm,
    "brain-slide-90": TOKEN_PRESETS["brain-slide"].canvas.single_col_mm,
    "brain-slide-180": TOKEN_PRESETS["brain-slide"].canvas.width_mm,
}

LANCET = list(_LANCET)  # ggsci Lancet, in order (user, 2026-09-30)
# Reordered Lancet for microstates so K <= 4 avoids adjacent red (#ED0000) and green (#42B540)
MS_LANCET = list(_MS_LANCET)

STYLE = TOKEN_PRESETS["brain-paper"].to_rc_params()


MIN_TICK_GAP_PT = 9.0  # y tick labels are 6 pt tall: at least 3 pt between neighbours (rule C6)


def nice_ticks(ylim, height_pt=None):
    """Rule C6: y ticks (0 excluded) with at least one tick on every side of 0 that the axis extends to by more
    than 15 % of its range; on a panel height_pt tall, neighbouring ticks keep MIN_TICK_GAP_PT (fewer ticks on short
    panels). Tries 5–10 bins first, then fewer. Returns (ticks, step, needs_extension): needs_extension means no
    legible step labels every side, and data_ylim() extends that side to its next tick."""
    span = ylim[1] - ylim[0]
    need_neg, need_pos = ylim[0] < -0.15 * span, ylim[1] > 0.15 * span
    first = None
    for nbins in (5, 6, 7, 8, 9, 10, 4, 3, 2, 1):
        locs = MaxNLocator(nbins=nbins, steps=[1, 2, 5, 10]).tick_values(*ylim)
        step = float(locs[1] - locs[0])
        if height_pt is not None and step / span * height_pt < MIN_TICK_GAP_PT:
            continue
        yt = [float(v) for v in locs if v != 0 and ylim[0] <= v <= ylim[1]]
        if (not need_neg or min(yt, default=0) < 0) and (not need_pos or max(yt, default=0) > 0):
            return yt, step, False
        first = first or (yt, step)
    if first is None:  # not even one bin is legible (the panel-height checks stop such figures before this)
        locs = MaxNLocator(nbins=1, steps=[1, 2, 5, 10]).tick_values(*ylim)
        first = [float(v) for v in locs if v != 0 and ylim[0] <= v <= ylim[1]], float(locs[1] - locs[0])
    return first[0], first[1], True


def _safe_renderer(fig):
    """Obtain a lightweight 1x1 Agg measurement renderer without triggering a full figure canvas draw."""
    from matplotlib.backends.backend_agg import RendererAgg

    return RendererAgg(1, 1, fig.dpi)


def normalize_zero(val: float, tol: float = 1e-9) -> float:
    """Normalize negative zero or near-zero floating point values to +0.0."""
    v = float(val)
    return 0.0 if abs(v) <= tol else v


def format_tick_value(val: float, tol: float = 1e-9) -> str:
    """Format a numeric tick label without ever producing '-0', '−0', or '-0.0'."""
    v = normalize_zero(val, tol=tol)
    txt = f"{v:g}"
    if txt in ("-0", "-0.0"):
        return "0"
    return txt.replace("-", "−")


def whole_ends(lo, hi, scale=1000):
    """Ends of a time axis: an epoch that stops a sample short of a full 100 ms (796.9) gets the full one (800)."""
    room = 0.012 * (hi - lo) * scale
    full = 100 * np.floor(lo * scale / 100), 100 * np.ceil(hi * scale / 100)
    start = full[0] / scale if lo * scale - full[0] <= room else lo
    return float(start), float(full[1] / scale if full[1] - hi * scale <= room else hi)


def x_ticks(ax, fig, lo, hi, zero, *, scale=1, ms_labels=True, renderer=None, text_style=None):
    """x tick values (multiples of 200/100/50 ms in [lo, hi], 0 only if `zero`), their labels and label boxes; the step
    doubles until neighbouring labels keep a 3-pt gap."""
    span_ms = (hi - lo) * scale
    step = 200 if span_ms >= 600 else 100 if span_ms >= 300 else 50
    if renderer is None:
        renderer = _safe_renderer(fig)
    pt = fig.dpi / 72
    text_style = text_style or {}
    from ._style import resolve_active_style

    tick_pt = resolve_active_style().tick_size
    while True:
        xt = [
            normalize_zero(float(v) / scale)
            for v in np.arange(np.ceil(lo * scale / step) * step, hi * scale + 1e-9, step)
            if zero or abs(v) >= 1e-12
        ]
        if not xt and scale != 1 and zero:
            xt = [normalize_zero((lo + hi) / 2)]
        labs = [format_tick_value(v * scale if ms_labels else v) for v in xt]
        boxes = []
        for v, lab in zip(xt, labs):
            probe = ax.annotate(
                lab, (v, 0), xycoords=("data", "axes fraction"), fontsize=tick_pt, ha="center", **text_style
            )
            boxes.append(probe.get_window_extent(renderer))
            probe.remove()
        if all(b1.x0 - b0.x1 >= 3 * pt for b0, b1 in zip(boxes, boxes[1:])) or len(xt) <= 1:
            return xt, labs, boxes
        step *= 2


LEGEND_KW = dict(handlelength=1.2, labelspacing=0.3, borderaxespad=0.3)

UNIT_ROOM_PT = 10.0  # the y-axis reaches at least this far above the x-axis: room for "µV" at its top (rule C6)


def data_ylim(stats, height_pt=None, negative_up=False):
    """Shared y-range of a figure from every visible line (mean, plus SEM only if drawn), 8 % padding, 0 inside. On a
    panel height_pt tall, the side drawn on top reaches UNIT_ROOM_PT above the x-axis, and a side without a legible
    tick is extended to its next tick (rule C6)."""
    env = [(m, np.zeros_like(m) if e is None else e) for m, e in stats.values()]
    ymin, ymax = min((m - e).min() for m, e in env), max((m + e).max() for m, e in env)
    pad = 0.08 * max(ymax - ymin, 1e-6)
    ylim = [min(ymin - pad, -pad), max(ymax + pad, pad)]
    if height_pt:  # top side ≥ k of the span: s ≥ k·(s + other) ⇔ s ≥ k·other / (1 − k)
        k = min(UNIT_ROOM_PT / height_pt, 0.45)
        if negative_up:
            ylim[0] = min(ylim[0], -k * ylim[1] / (1 - k))
        else:
            ylim[1] = max(ylim[1], k * -ylim[0] / (1 - k))
    for _ in range(3):
        yt, step, short = nice_ticks(ylim, height_pt)
        if not short:
            break
        span = ylim[1] - ylim[0]
        if ylim[0] < -0.15 * span and not any(v < 0 for v in yt):
            ylim[0] = min(ylim[0], -step)
        if ylim[1] > 0.15 * span and not any(v > 0 for v in yt):
            ylim[1] = max(ylim[1], step)
    return ylim


def names_apart(windows, size_pt, width_pt, span):
    """Where the name of each window goes: its middle, moved sideways just so far that neighbours do not touch."""
    at = [(w[0] + w[1]) / 2 for w in windows]
    half = [0.35 * size_pt * len(w[2]) / width_pt * span if len(w) > 2 and w[2] else 0.0 for w in windows]
    named = sorted((i for i, h in enumerate(half) if h), key=at.__getitem__)
    for _ in range(50):  # moving one pair may push the next
        for a, b in zip(named, named[1:]):
            short = max(0.0, half[a] + half[b] - (at[b] - at[a])) / 2
            at[a], at[b] = at[a] - short, at[b] + short
    return at, half


def room_for_names(ylim, x, low, high, windows, size_pt, panel_pt, negative_up=False):
    """``ylim`` with its top moved so far up that no curve reaches a window's name, which hangs from the top edge."""
    (width, height), (bottom, top) = panel_pt, ylim[::-1] if negative_up else ylim
    strip = 0.03 + (1.2 * size_pt + 1) / height
    for middle, reach in zip(*names_apart(windows, size_pt, width, x[-1] - x[0])):
        under = np.abs(x - middle) <= reach
        if reach and under.any():
            curve = low[under].min() if negative_up else high[under].max()
            need = (curve - strip * bottom) / (1 - strip)
            top = min(top, need) if negative_up else max(top, need)
    return [float(v) for v in ((top, bottom) if negative_up else (bottom, top))]


def row_major(items, ncol):
    """Reorder legend entries so Matplotlib's column-wise fill reads left to right, row by row."""
    items = list(items)
    return [items[i] for c in range(ncol) for i in range(c, len(items), ncol)]


def journal_l_axes(
    ax,
    fig,
    lo,
    hi,
    ylim,
    negative_up,
    *,
    scale=1,
    ms_labels=True,
    renderer=None,
    text_style=None,
    show_xlabel=True,
    show_ylabel=True,
    polarity_note=True,
    ink=None,
    spine=None,
    muted=None,
    axes_linewidth=None,
    tick_length=None,
    font_size=None,
    zero_v_color=None,
    zero_v_lw=None,
    zero_h_color=None,
    zero_h_lw=None,
    zero_lines=True,
):
    """Default journal L-shaped axes: left+bottom spines outward with tone-aware ink/spine/zero hierarchy."""
    from ._style import resolve_active_style

    active = resolve_active_style()
    renderer = renderer or _safe_renderer(fig)
    text_style = text_style or {}
    use_ink = ink if ink is not None else active.ink
    use_spine = spine if spine is not None else active.spine
    use_muted = muted if muted is not None else active.muted
    use_lw = axes_linewidth if axes_linewidth is not None else active.axes_linewidth
    use_tick_len = tick_length if tick_length is not None else active.tick_length
    use_font_size = font_size if font_size is not None else active.font_size
    use_zv_col = zero_v_color if zero_v_color is not None else active.zero_v_color
    use_zv_lw = zero_v_lw if zero_v_lw is not None else active.zero_v_lw
    use_zh_col = zero_h_color if zero_h_color is not None else active.zero_h_color
    use_zh_lw = zero_h_lw if zero_h_lw is not None else active.zero_h_lw

    ax._brainplot_seconds = scale == 1000
    lo, hi = whole_ends(lo, hi, scale)
    ax.set_xlim(lo, hi)
    ax.set_ylim(*(ylim[::-1] if negative_up else ylim))
    sides = ("left", "bottom") if active.spines is None else active.spines
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(side in sides)
        ax.spines[side].set_position(("outward", 0))
        ax.spines[side].set_linewidth(use_lw)
        ax.spines[side].set_edgecolor(use_spine)
    ax.tick_params(
        axis="both",
        which="both",
        direction="out",
        length=use_tick_len,
        width=use_lw,
        color=use_muted,
        labelcolor=use_muted,
        pad=2.5,
    )
    if zero_lines:
        ax.axhline(0.0, color=use_zh_col, lw=use_zh_lw, ls="-", zorder=1)
        if lo <= 0 <= hi:
            ax.axvline(0.0, color=use_zv_col, lw=use_zv_lw, ls="--", zorder=1)
    xt, labs, _ = x_ticks(
        ax, fig, lo, hi, zero=True, scale=scale, ms_labels=ms_labels, renderer=renderer, text_style=text_style
    )
    ax.set_xticks(xt, labs if show_xlabel else [])
    height_pt = ax.get_window_extent(renderer).height * 72 / fig.dpi
    yt, _, _ = nice_ticks(ylim, height_pt)
    if 0.0 not in yt and ylim[0] <= 0.0 <= ylim[1]:
        yt = sorted(yt + [0.0])
    yt = [normalize_zero(v) for v in yt]
    ax.set_yticks(yt, [format_tick_value(v) for v in yt] if show_ylabel else [])
    if show_xlabel:
        ax.set_xlabel("Time (ms)" if ms_labels else "Time (s)", fontsize=use_font_size, color=use_ink)
    else:
        ax.set_xlabel("")
    if show_ylabel:
        y_txt = "Amplitude (µV, − up)" if (negative_up and polarity_note) else "Amplitude (µV)"
        ax.set_ylabel(y_txt, fontsize=use_font_size, color=use_ink)
    else:
        ax.set_ylabel("")
