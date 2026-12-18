"""House-style axes and text without pyplot or global Matplotlib changes."""

from dataclasses import replace
from functools import lru_cache
from itertools import cycle, islice

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.font_manager import FontProperties, findfont

from .._house import (
    MM,
    PANEL_SIZE_MM,
    STYLE,
    format_tick_value,
    normalize_zero,
    register_bundled_fonts,
    x_ticks,
)
from .._style import resolve_active_style


def new_ax(ax=None, *, figsize=None, mode=None, style=None):
    if ax is not None:
        if not isinstance(ax, Axes):
            raise TypeError("ax must be a matplotlib Axes")
        return ax
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    active = resolve_active_style(style)
    is_legacy = active.name == "legacy"
    if figsize is None and not is_legacy and mode in PANEL_SIZE_MM:
        w_mm, h_mm = PANEL_SIZE_MM[mode]
        figsize = (w_mm * MM, h_mm * MM)
    fig = Figure(figsize=figsize) if is_legacy else Figure(figsize=figsize, dpi=300, facecolor=active.facecolor)
    FigureCanvasAgg(fig)
    if not is_legacy and mode in {"erp", "gfp", "butterfly", "cluster"}:
        # Keep the requested physical canvas, reserving room for measured text.
        fig.set_layout_engine("constrained")
    return fig.add_subplot(111)


@lru_cache(maxsize=4)
def house_families(*, legacy: bool = False):
    if not legacy:
        register_bundled_fonts()
    families = ["Arial", "Helvetica", "DejaVu Sans"] if legacy else STYLE["font.sans-serif"]
    available = []
    for family in families:
        try:
            findfont(FontProperties(family=[family]), fallback_to_default=False)
        except ValueError:
            continue
        available.append(family)
    return tuple(available) or ("sans-serif",)


def house_font(size=None, *, legacy: bool = False):
    return FontProperties(family=house_families(legacy=legacy), size=size or resolve_active_style().font_size)


def measure_on(ax):
    # Text measurement without drawing/replacing the caller's GUI/SVG canvas.
    # A tiny buffer suffices: the renderer is used only for font metrics.
    return RendererAgg(1, 1, ax.figure.dpi)


def apply_style(ax, style=None, *, n_series=1, mode=None):
    active = resolve_active_style(style)
    is_legacy = active.name == "legacy"
    spine_lw = 0.6 if is_legacy else active.axes_linewidth
    spine_col = active.ink if is_legacy else active.spine
    tick_col = active.ink if is_legacy else active.muted
    tick_size = 6.0 if is_legacy else active.tick_size
    tick_len = 2.5 if is_legacy else active.tick_length
    if not is_legacy:
        ax.set_facecolor(active.axes_facecolor if active.axes_facecolor is not None else active.facecolor)
    visible_spines = set(active.spines) if active.spines is not None else None
    for side in ("left", "bottom", "top", "right"):
        spine = ax.spines[side]
        if visible_spines is not None:
            spine.set_visible(side in visible_spines)
        else:
            spine.set_visible(STYLE.get(f"axes.spines.{side}", True))
        spine.set_linewidth(spine_lw)
        spine.set_edgecolor(spine_col)
    small = mode in {"microstate", "tfr"}
    for axis in ("x", "y"):
        ax.tick_params(
            axis=axis,
            which="both",
            direction="out",
            color=tick_col,
            labelcolor=tick_col,
            labelsize=tick_size,
        )
        if small:
            ax.tick_params(
                axis=axis,
                which="major",
                length=2.0 if mode == "microstate" else tick_len,
                width=spine_lw,
                pad=1.5,
            )
        else:
            ax.tick_params(
                axis=axis,
                which="major",
                length=tick_len,
                width=spine_lw,
                pad=3.5,
            )
    ax.tick_params(
        bottom=True,
        left=True,
        top=False,
        right=False,
        labelbottom=True,
        labelleft=True,
        labeltop=False,
        labelright=False,
    )
    for label in (ax.xaxis.label, ax.yaxis.label):
        label.set_color(active.ink)
        label.set_fontproperties(house_font(active.font_size, legacy=is_legacy))
    ax.title.set_color(active.ink)
    ax.title.set_fontproperties(house_font(active.title_size, legacy=is_legacy))
    if mode in {"topomap", "tfr"}:
        ax.grid(False)
    elif active.grid:
        ax.set_axisbelow(True)
        ax.grid(True, axis="both", color=active.guide, lw=active.grid_linewidth, alpha=1.0)
    else:
        ax.grid(False)
    if n_series > len(active.colors):
        active = replace(active, colors=tuple(islice(cycle(active.colors), n_series)))
    set_tick_fonts(ax, legacy=is_legacy)
    return active


def set_tick_fonts(ax, *, legacy: bool = False):
    # Tick sizes/other attributes are set above or by the specialized renderer.
    fams = house_families(legacy=legacy)
    for axis in (ax.xaxis, ax.yaxis):
        for tick in (*axis.get_major_ticks(), *axis.get_minor_ticks()):
            for label in (tick.label1, tick.label2):
                label.set_fontfamily(fams)
        axis.get_offset_text().set_fontfamily(fams)


def check_time_unit(time_unit):
    if time_unit not in ("ms", "s"):
        raise ValueError("time_unit must be 'ms' or 's' (display only); times 单位为秒 (input is in seconds).")


def time_axis(ax, times, time_unit, *, mode=None, legacy: bool = False, style=None):
    active = resolve_active_style(style)
    lo, hi = float(times[0]), float(times[-1])
    if mode == "microstate" and len(times) > 1:
        hi += float(times[1] - times[0])
    if lo != hi:
        if mode != "cluster":
            ax.set_xlim(lo, hi)
        if mode == "microstate":
            step = 200 if (hi - lo) * 1000 >= 600 - 1e-8 else 100
            xt = np.arange(np.ceil((lo * 1000 - 1e-9) / step) * step, hi * 1000 + 1e-9, step) / 1000
            if len(xt) < 2:
                xt = np.array([lo, float(times[-1])])
            xt = [normalize_zero(v) for v in xt]
            scale = 1000 if time_unit == "ms" else 1
            labs = [format_tick_value(v * scale) for v in xt]
        else:
            xt, labs, _ = x_ticks(
                ax,
                ax.figure,
                lo,
                hi,
                zero=True,
                scale=1000,
                ms_labels=time_unit == "ms",
                renderer=measure_on(ax),
                text_style={"fontfamily": house_families(legacy=legacy)},
            )
    else:
        xt = [normalize_zero(lo)]
        labs = [format_tick_value(lo * (1000 if time_unit == "ms" else 1))]
    ax.set_xticks(xt, labs)
    size = (6.0 if legacy else active.tick_size) if mode == "tfr" else (7.0 if legacy else active.font_size)
    ax.set_xlabel(
        f"Time ({time_unit})",
        fontproperties=house_font(size, legacy=legacy),
        color=active.ink,
        labelpad={"microstate": 1, "tfr": 2}.get(mode, 4),
    )
    set_tick_fonts(ax, legacy=legacy)


def _colorbar_ticks_and_labels(lo: float, hi: float) -> tuple[list[float], list[str]]:
    """Compute 3 readable, distinct colorbar ticks and labels across arbitrary numeric scales."""
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        val = normalize_zero(lo)
        return [val], [format_tick_value(val)]

    scale = max(abs(lo), abs(hi))
    zero_tol = max(1e-30, 1e-12 * scale)

    def _clean_zero(v: float) -> float:
        return 0.0 if abs(v) <= zero_tol else float(v)

    def _fmt_sig(v: float, sig: int) -> str:
        cv = _clean_zero(v)
        if cv == 0.0:
            return "0"
        txt = f"{cv:.{sig}g}"
        if txt in ("-0", "-0.0"):
            return "0"
        return txt.replace("-", "−")

    use_scientific = scale < 0.05 or scale >= 1e4
    if not use_scientific:
        if lo < 0.0 < hi and abs(lo + hi) < 1e-9:
            v = float(np.floor(hi * 10.0) / 10.0) if hi >= 1.0 else float(np.floor(hi * 100.0) / 100.0)
            if v == 0.0:
                v = hi
            ticks = [normalize_zero(-v), 0.0, normalize_zero(v)]
        elif lo < 0.0 < hi:
            ticks = [normalize_zero(round(lo, 1)), 0.0, normalize_zero(round(hi, 1))]
        else:
            mid = 0.5 * (lo + hi)
            ticks = [normalize_zero(round(lo, 2)), normalize_zero(round(mid, 2)), normalize_zero(round(hi, 2))]
        labels = [format_tick_value(t) for t in ticks]
        if len(set(ticks)) == 3 and len(set(labels)) == 3:
            return ticks, labels

    # Scale-aware path for very small (< 0.05), very large (>= 1e4), or narrow-span ranges.
    if lo < 0.0 < hi and abs(lo + hi) <= 1e-9 * scale:
        ticks = [_clean_zero(-hi), 0.0, _clean_zero(hi)]
    elif lo < 0.0 < hi:
        ticks = [_clean_zero(lo), 0.0, _clean_zero(hi)]
    else:
        ticks = [_clean_zero(lo), _clean_zero(0.5 * (lo + hi)), _clean_zero(hi)]

    labels = [_fmt_sig(t, 2) for t in ticks]
    for sig in (3, 4, 5):
        if len(set(labels)) == len(ticks):
            break
        labels = [_fmt_sig(t, sig) for t in ticks]
    return ticks, labels


def style_colorbar(bar, *, size=6, vlim=None, label=None):
    bar.ax.tick_params(labelsize=size, width=0.4, length=2, direction="out")
    bar.outline.set_linewidth(0.4)
    if vlim is not None:
        lo, hi = float(vlim[0]), float(vlim[1])
        ticks, labels = _colorbar_ticks_and_labels(lo, hi)
        bar.set_ticks(ticks)
        bar.set_ticklabels(labels)
    if label is not None:
        bar.set_label(label)
    for axis in (bar.ax.xaxis, bar.ax.yaxis):
        axis.label.set_fontproperties(house_font(size))
    set_tick_fonts(bar.ax)
