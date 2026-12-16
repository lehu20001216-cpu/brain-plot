"""House-style axes and text without pyplot or global Matplotlib changes."""

from dataclasses import replace
from functools import lru_cache
from itertools import cycle, islice

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.font_manager import FontProperties, findfont

from .._house import MM, PANEL_SIZE_MM, STYLE, register_bundled_fonts, x_ticks
from .._style import resolve_style


def new_ax(ax=None, *, figsize=None, mode=None, style=None):
    if ax is not None:
        if not isinstance(ax, Axes):
            raise TypeError("ax must be a matplotlib Axes")
        return ax
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    is_legacy = resolve_style(style).name == "legacy"
    if figsize is None and not is_legacy and mode in PANEL_SIZE_MM:
        w_mm, h_mm = PANEL_SIZE_MM[mode]
        figsize = (w_mm * MM, h_mm * MM)
    fig = Figure(figsize=figsize) if is_legacy else Figure(figsize=figsize, dpi=300)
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
    return FontProperties(family=house_families(legacy=legacy), size=size or STYLE["font.size"])


def measure_on(ax):
    # Text measurement without drawing/replacing the caller's GUI/SVG canvas.
    # A tiny buffer suffices: the renderer is used only for font metrics.
    return RendererAgg(1, 1, ax.figure.dpi)


def apply_style(ax, style=None, *, n_series=1, mode=None):
    active = resolve_style(style)
    is_legacy = active.name == "legacy"
    house = active.name in ("brain-paper", "legacy")
    for side in ("left", "bottom", "top", "right"):
        spine = ax.spines[side]
        spine.set_visible(STYLE.get(f"axes.spines.{side}", True))
        spine.set_linewidth(STYLE["axes.linewidth"])
        spine.set_edgecolor(active.ink)
    small = mode in {"microstate", "tfr"}
    for axis in ("x", "y"):
        ax.tick_params(
            axis=axis,
            which="both",
            direction="out",
            colors=active.ink,
            labelsize=STYLE[f"{axis}tick.labelsize"] if house else active.font_size,
        )
        if small:
            ax.tick_params(
                axis=axis,
                which="major",
                length=2 if mode == "microstate" else 2.5,
                width=STYLE[f"{axis}tick.major.width"],
                pad=1.5,
            )
        else:
            ax.tick_params(
                axis=axis,
                which="major",
                length=STYLE[f"{axis}tick.major.size"],
                width=STYLE[f"{axis}tick.major.width"],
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
    for label in (ax.xaxis.label, ax.yaxis.label, ax.title):
        label.set_color(active.ink)
        label.set_fontproperties(house_font(active.font_size, legacy=is_legacy))
    if active.grid:
        ax.grid(True, axis="y", color="#dce4ea", lw=0.45, alpha=0.7)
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


def time_axis(ax, times, time_unit, *, mode=None, legacy: bool = False):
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
            xt = np.where(np.abs(xt) < 1e-12, 0.0, xt)
            scale = 1000 if time_unit == "ms" else 1
            labs = [f"{(0.0 if abs(v * scale) < 1e-12 else v * scale):g}".replace("-", "−") for v in xt]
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
        xt = [lo]
        labs = [f"{lo * (1000 if time_unit == 'ms' else 1):g}".replace("-", "−")]
    ax.set_xticks(xt, labs)
    size = STYLE["xtick.labelsize"] if mode == "tfr" else STYLE["axes.labelsize"]
    ax.set_xlabel(
        f"Time ({time_unit})",
        fontproperties=house_font(size, legacy=legacy),
        labelpad={"microstate": 1, "tfr": 2}.get(mode, 4),
    )
    set_tick_fonts(ax, legacy=legacy)


def style_colorbar(bar, *, size=6, vlim=None, label=None):
    bar.ax.tick_params(labelsize=size, width=0.4, length=2, direction="out")
    bar.outline.set_linewidth(0.4)
    if vlim is not None:
        lo, hi = float(vlim[0]), float(vlim[1])
        if lo < 0 < hi and abs(lo + hi) < 1e-9:
            v = float(np.floor(hi * 10.0) / 10.0) if hi >= 1.0 else float(np.floor(hi * 100.0) / 100.0)
            if v == 0.0:
                v = hi
            ticks = [-v, 0.0, v]
        elif lo < 0 < hi:
            ticks = [round(lo, 1), 0.0, round(hi, 1)]
        else:
            mid = 0.5 * (lo + hi)
            ticks = [round(lo, 2), round(mid, 2), round(hi, 2)]
        bar.set_ticks(ticks)
        bar.set_ticklabels([f"{t:g}".replace("-", "−") for t in ticks])
    if label is not None:
        bar.set_label(label)
    for axis in (bar.ax.xaxis, bar.ax.yaxis):
        axis.label.set_fontproperties(house_font(size))
    set_tick_fonts(bar.ax)
