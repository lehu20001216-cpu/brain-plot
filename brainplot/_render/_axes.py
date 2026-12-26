"""House-style axes and text without pyplot or global Matplotlib changes."""

from dataclasses import replace
from functools import lru_cache
from itertools import cycle, islice, product

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.collections import Collection, LineCollection
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path
from matplotlib.spines import Spine
from matplotlib.text import Text
from matplotlib.transforms import Bbox, BboxTransformTo, ScaledTranslation

from .._design import key_columns, shown
from .._house import (
    MM,
    PANEL_SIZE_MM,
    STYLE,
    format_tick_value,
    normalize_zero,
    register_bundled_fonts,
    row_major,
    whole_ends,
    x_ticks,
)
from .._parts import drawn_parts, composing, size_in, tag
from .._style import resolve_active_style
from .._tokens import CJK_FALLBACK_FONTS


def new_ax(ax=None, *, figsize=None, mode=None, style=None):
    if ax is not None:
        if not isinstance(ax, Axes):
            raise TypeError("ax must be a matplotlib Axes")
        return ax
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    active = resolve_active_style(style)
    if figsize is None and mode in PANEL_SIZE_MM:
        w_mm, h_mm = PANEL_SIZE_MM[mode]
        figsize = (w_mm * MM, h_mm * MM)
    fig = Figure(figsize=None if figsize is None else size_in(figsize), dpi=300, facecolor=active.facecolor)
    FigureCanvasAgg(fig)
    if mode in {"erp", "gfp", "butterfly", "cluster", "waveform", "psd", "decoding", "behavior", "tfr", "matrix"}:
        # Keep the requested physical canvas, reserving room for measured text.
        fig.set_layout_engine("constrained")
    return fig.add_subplot(111)


def _installed(family: str) -> bool:
    try:
        findfont(FontProperties(family=[family]), fallback_to_default=False)
    except ValueError:
        return False
    return True


@lru_cache(maxsize=8)
def _families(own: str | None) -> tuple[str, ...]:
    register_bundled_fonts()
    wanted = dict.fromkeys([*([own] if own else []), *STYLE["font.sans-serif"]])
    chinese = next(filter(_installed, CJK_FALLBACK_FONTS), None)
    return (*filter(_installed, wanted), *([chinese] if chinese else [])) or ("sans-serif",)


def house_families():
    """The installed house fonts, then one for Chinese, Japanese and Korean characters."""
    return _families(resolve_active_style().font)


def house_font(size=None):
    return FontProperties(family=house_families(), size=size or resolve_active_style().font_size)


def key_height_pt(ax) -> float:
    """How far a key sitting above the panel reaches up from its top edge, in points; 0 without one."""
    leg = ax.get_legend()
    if leg is None:
        return 0.0
    box, top = leg.get_window_extent(measure_on(ax)), ax.get_window_extent().y1
    return (box.y1 - top) * 72 / ax.figure.dpi if box.y0 >= top - 1 else 0.0


def shift_key(ax, *, right=0.0, up=0.0) -> None:
    """Move a key that sits above the panel by points, out of the way of a panel letter or name."""
    if key_height_pt(ax):
        leg = ax.get_legend()
        from .._pipeline import root_figure

        move = ScaledTranslation(right / 72, up / 72, root_figure(ax).dpi_scale_trans)
        box = leg.get_bbox_to_anchor().transformed(ax.transAxes.inverted())
        leg.set_bbox_to_anchor((box.x0, box.y0), transform=ax.transAxes + move)


def panel_name(ax, text, *, size, color, bold=True, right=0.0, up=0.0):
    """Name of a composed panel, on the baseline of its panel letter and just right of it."""
    shift_key(ax, up=1.3 * size)
    return ax.annotate(
        str(text),
        (0.0, 1.0),
        xycoords="axes fraction",
        xytext=(5.0 + right, 4.0 + up),
        textcoords="offset points",
        annotation_clip=False,
        ha="left",
        va="bottom",
        color=color,
        fontproperties=house_font(size),
        fontweight="bold" if bold else "normal",
    )


def wrapped_name(ax, text, *, size, color, row_up=0.0):
    """``panel_name`` in as many lines as the panel is wide, above the electrode name if there is one.

    Returns how far its first line stands above the usual one, in points; at least ``row_up``, the height of the names
    beside it.
    """

    def level(up):
        extra = max(0.0, row_up - up)
        note.xyann = (note.xyann[0], note.xyann[1] + extra)
        shift_key(ax, up=extra)
        return up + extra

    renderer = measure_on(ax)
    above = [t.get_window_extent(renderer) for t in ax.texts if t.get_text() and t.get_visible()]
    box, pt = ax.get_window_extent(), ax.figure.dpi / 72
    note = panel_name(ax, text, size=size, color=color)
    mine = note.get_window_extent(renderer)
    up = 1.3 * size if any(b.x0 < box.x1 and b.y0 > box.y1 - 1 for b in above) else 0.0
    if not up and mine.x1 <= box.x1 + 2 * pt:
        return level(0.0)
    lines = [""]
    for word in str(text).split():
        note.set_text(f"{lines[-1]} {word}".strip())
        if lines[-1] and note.get_window_extent(renderer).x1 > box.x1:
            lines.append(word)
        else:
            lines[-1] = note.get_text()
    note.set(text="\n".join(lines), linespacing=1.15)
    note.xyann = (note.xyann[0], note.xyann[1] + up)
    added = up
    if len(lines) > 1:  # lines of Arimo are higher than those of Arial
        added += max((len(lines) - 1) * 1.3 * size, note.get_window_extent(renderer).height / pt - 0.9 * size)
    if added > 0:
        shift_key(ax, up=added)
    return level(added)


def measure_on(ax):
    # Text measurement without drawing/replacing the caller's GUI/SVG canvas.
    # A tiny buffer suffices: the renderer is used only for font metrics.
    return RendererAgg(1, 1, ax.figure.dpi)


def apply_style(ax, style=None, *, n_series=1, mode=None):
    active = resolve_active_style(style)
    spine_lw = active.axes_linewidth
    spine_col = active.spine
    tick_col = active.muted
    tick_size = active.tick_size
    tick_len = active.tick_length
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
                pad=2.5,
            )
        else:
            ax.tick_params(
                axis=axis,
                which="major",
                length=tick_len,
                width=spine_lw,
                pad=2.5,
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
    if mode != "topomap":
        from matplotlib.ticker import AutoLocator, MaxNLocator

        for a in (ax.xaxis, ax.yaxis):  # 1-2-5 steps: no 2.5 or 7.5 ticks
            if type(a.get_major_locator()) is AutoLocator:
                a.set_major_locator(MaxNLocator(nbins="auto", steps=[1, 2, 5, 10]))
    for label in (ax.xaxis.label, ax.yaxis.label):
        label.set_color(active.ink)
        label.set_fontproperties(house_font(active.font_size))
    ax.title.set_color(active.ink)
    ax.title.set_fontproperties(house_font(active.title_size))
    if mode in {"topomap", "tfr"}:
        ax.grid(False)
    elif active.grid:
        ax.set_axisbelow(True)
        ax.grid(True, axis="both", color=active.guide, lw=active.grid_linewidth, alpha=1.0)
    else:
        ax.grid(False)
    if n_series > len(active.colors):
        active = replace(active, colors=tuple(islice(cycle(active.colors), n_series)))
    set_tick_fonts(ax)
    return active


def avoid_corner_tick_overlap(ax, *, renderer=None, min_pad_px: float = 1.0):
    """Ensure the leftmost visible x-tick label and bottommost visible y-tick label do not collide.

    Operates only on tick labels strictly within the current axis view limits.
    """
    if not isinstance(ax, Axes) or ax.figure is None:
        return
    if renderer is None:
        renderer = measure_on(ax)
    xlo, xhi = sorted(ax.get_xlim())
    ylo, yhi = sorted(ax.get_ylim())
    eps_x = max(1e-12, 1e-9 * abs(xhi - xlo))
    eps_y = max(1e-12, 1e-9 * abs(yhi - ylo))
    x_items = [
        (t.get_loc(), t.label1)
        for t in ax.xaxis.get_major_ticks()
        if t.label1.get_visible() and t.label1.get_text().strip() and xlo - eps_x <= t.get_loc() <= xhi + eps_x
    ]
    y_items = [
        (t.get_loc(), t.label1)
        for t in ax.yaxis.get_major_ticks()
        if t.label1.get_visible() and t.label1.get_text().strip() and ylo - eps_y <= t.get_loc() <= yhi + eps_y
    ]
    if not x_items or not y_items:
        return
    # Check actual rendered bounding boxes
    for _, xl in x_items:
        xb = xl.get_window_extent(renderer=renderer)
        if xb.width <= 0.5 or xb.height <= 0.5:
            continue
        for _, yl in y_items:
            yb = yl.get_window_extent(renderer=renderer)
            if yb.width <= 0.5 or yb.height <= 0.5:
                continue
            ix = min(xb.x1, yb.x1) - max(xb.x0, yb.x0)
            iy = min(xb.y1, yb.y1) - max(xb.y0, yb.y0)
            if ix > -min_pad_px and iy > -min_pad_px:
                # Hide the colliding x-tick label so the y-axis origin limit stays readable
                xl.set_visible(False)
                break


def set_tick_fonts(ax):
    # Tick sizes/other attributes are set above or by the specialized renderer.
    fams = house_families()
    for axis in (ax.xaxis, ax.yaxis):
        for tick in (*axis.get_major_ticks(), *axis.get_minor_ticks()):
            for label in (tick.label1, tick.label2):
                label.set_fontfamily(fams)
        axis.get_offset_text().set_fontfamily(fams)


def check_time_unit(time_unit):
    if time_unit not in ("ms", "s"):
        raise ValueError("time_unit must be 'ms' or 's' (display only; input times are in seconds).")


def time_axis(ax, times, time_unit, *, mode=None, style=None):
    ax._brainplot_seconds = True
    active = resolve_active_style(style)
    lo, hi = float(times[0]), float(times[-1])
    if mode == "microstate" and len(times) > 1:
        hi += float(times[1] - times[0])
    if lo != hi:
        first, last = lo, hi
        if mode != "microstate":
            lo, hi = whole_ends(lo, hi)
        if mode == "tfr":
            ax.set_xlim(first, last)
        elif mode != "cluster":
            ax.set_xlim(lo, hi)
        if mode == "microstate" and hi - lo <= 2.4:  # longer recordings need a wider step than 200 ms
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
                text_style={"fontfamily": house_families()},
            )
            if mode in ("cluster", "tfr"):  # the end of an image stands for the full time; more axis would stay white
                xt = np.clip(xt, first, last)
    else:
        xt = [normalize_zero(lo)]
        labs = [format_tick_value(lo * (1000 if time_unit == "ms" else 1))]
    ax.set_xticks(xt, labs)
    ax.set_xlabel(
        f"Time ({time_unit})",
        fontproperties=house_font(active.font_size),
        color=active.ink,
        labelpad={"microstate": 3, "tfr": 2}.get(mode, 4),
    )
    set_tick_fonts(ax)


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
            if 1.0 <= hi < 100.0 and abs(2 * hi - round(2 * hi)) < 1e-9:  # a readable limit is its own end tick
                v = hi
            elif hi >= 100.0:
                v = float(int(hi // 10) * 10)
            elif hi >= 20.0:
                v = float(int(hi // 5) * 5)
            elif hi >= 1.0:
                v = float(int(np.floor(hi)))
            else:
                v = float(np.floor(hi * 100.0) / 100.0)
            if v == 0.0:
                v = hi
            ticks = [normalize_zero(-v), 0.0, normalize_zero(v)]
        elif lo < 0.0 < hi:
            t_lo = float(int(np.ceil(lo))) if abs(lo) >= 1.0 else round(lo, 1)
            t_hi = float(int(np.floor(hi))) if abs(hi) >= 1.0 else round(hi, 1)
            ticks = [normalize_zero(t_lo), 0.0, normalize_zero(t_hi)]
        else:
            mid = 0.5 * (lo + hi)
            digits = 2 if hi - lo < 10 else 1 if hi - lo < 100 else 0
            ticks = [normalize_zero(round(v, digits)) for v in (lo, mid, hi)]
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


def zero_lines(ax, active, *, v=None, h=None) -> None:
    """The house reference lines: dashed at the event ``v``, thin solid at the zero level ``h``."""
    if v is not None:
        tag("event_line", ax.axvline(v, color=active.zero_v_color, lw=active.zero_v_lw, ls="--", zorder=1))
    if h is not None:
        tag("zero_line", ax.axhline(h, color=active.zero_h_color, lw=active.zero_h_lw, zorder=1))


KEY_CORNERS = ("upper right", "upper left", "lower right", "lower left")  # as often as published ERP figures use them


def _in_the_way(ax, renderer):
    """``(is it a window, outline or points in pixels, is it filled)`` of all that a key in the panel could cover."""

    def box(artist):
        return Path.unit_rectangle().transformed(BboxTransformTo(artist.get_window_extent(renderer)))

    out = [(False, box(o), True) for o in ax.figure.axes if o is not ax and o not in ax.child_axes]
    for a in ax.get_children():
        if not a.get_visible() or a is ax.patch or isinstance(a, Spine):
            continue
        shapes = []
        if isinstance(a, (Axes, AxesImage)) or (isinstance(a, Text) and a.get_text()):
            shapes = [box(a)]
        elif isinstance(a, (Line2D, Patch)):
            shapes = [a.get_transform().transform_path(a.get_path())]
        elif isinstance(a, Collection) and a.get_offset_transform().contains_branch(ax.transData):  # one mark per point
            shapes = [a.get_offset_transform().transform(np.ma.filled(a.get_offsets(), np.nan))]
        elif isinstance(a, Collection):
            shapes = [a.get_transform().transform_path(p) for p in a.get_paths()]
        window = getattr(a, "_brainplot_part", None) == "window"
        out += [(window, s, not isinstance(a, (Line2D, LineCollection))) for s in shapes]
    return out


def _touches(room, shape, filled):
    return room.count_contains(shape) if isinstance(shape, np.ndarray) else shape.intersects_bbox(room, filled)


def key_inside(ax, handles, labels, *, ncol=None, grow=0.3, corners=KEY_CORNERS, **look):
    """Draw the key in a free corner of the panel; None when every corner holds data.

    With no corner free, the vertical axis grows upwards by at most ``grow`` of its range, unless its end is
    fixed. The shading of a window is no obstacle, but a corner without it comes first.
    """
    renderer, labels, frame = measure_on(ax), shown(labels), ax.get_window_extent()
    pad = 0.8 * MM * ax.figure.dpi
    counts = [ncol] if ncol else [1, 2] if len(labels) > 4 and len(labels) % 2 == 0 else [1]
    keys = []
    for n in counts:
        kw = {"handlelength": 1.6, "columnspacing": 0.9, "labelspacing": 0.3, "frameon": False, **look}
        kw |= {"handles": row_major(handles, n), "labels": row_major(labels, n), "ncol": n}
        kw |= {"borderpad": 0.0, "borderaxespad": 0.0}
        size = ax.legend(**kw).get_window_extent(renderer)
        ax.get_legend().remove()
        if max(size.width / frame.width, size.height / frame.height) < 0.6:
            keys.append((kw, size.width, size.height))
    bottom, top = ax.get_ylim()
    may_grow = keys and ax.get_yscale() == "linear" and ax.get_aspect() == "auto"
    may_grow = may_grow and not getattr(ax, "_brainplot_fixed_y", False)
    for step in np.arange(0.0, grow + 1e-9, 0.05) if may_grow else [0.0]:
        ax.set_ylim(bottom, top + step * (top - bottom))
        around = _in_the_way(ax, renderer)
        for shading_counts, (kw, w, h), corner in product((True, False), keys, corners):
            x = frame.x1 - pad - w if "right" in corner else frame.x0 + pad
            y = frame.y1 - pad - h if "upper" in corner else frame.y0 + pad
            room = Bbox.from_extents(x - pad, y - pad, x + w + pad, y + h + pad)
            if any(_touches(room, s, filled) for window, s, filled in around if shading_counts or not window):
                continue
            at = ((x - frame.x0) / frame.width, (y - frame.y0) / frame.height)
            return tag("legend", ax.legend(**kw, loc="lower left", bbox_to_anchor=at))
    ax.set_ylim(bottom, top)
    return None


def settle_keys(*, grow=0.3):
    """Move the key of a one-panel figure inside it, now that everything is drawn; it stays above if nothing fits."""
    for _, key in drawn_parts().get("legend", ()):
        ax, own = key.axes, getattr(key, "_brainplot_movable", None)
        if None in (own, ax) or ax.get_legend() is not key or ax.figure.axes != [ax] or composing(ax.figure):
            continue
        marks = {t.get_text(): h for t, h in zip(key.get_texts(), key.legend_handles)}  # as restyled since
        own |= {"handles": [marks[n] for n in shown(own["labels"])], "prop": key.get_texts()[0].get_fontproperties()}
        ax.legend_ = None
        if ax.figure.get_layout_engine() is not None:
            ax.figure.draw_without_rendering()  # the panel takes the room the key had
        inside = key_inside(ax, grow=grow, **own)
        if inside is None:
            ax.legend_ = key
            continue
        for text in inside.get_texts():
            text.set_color(key.get_texts()[0].get_color())


def legend_above(ax, active, **kwargs):
    """The names above the panel, starting at its left edge, so the key never covers data; as few rows as fit.

    ``settle_keys`` moves the key of a one-panel figure inside once the figure is complete.
    """
    asked = kwargs.get("ncol")
    handles, labels = kwargs.pop("handles", None), kwargs.pop("labels", None)
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    labels = [h.get_label() for h in handles] if labels is None else list(labels)
    columns = [kwargs.pop("ncol")] if "ncol" in kwargs else key_columns(labels)
    kw = dict(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        frameon=False,
        prop=house_font(active.legend_size),
        handlelength=1.6,
        columnspacing=0.9,
        borderaxespad=0.0,
        borderpad=0.0,
    )
    room = ax.get_window_extent().width
    for ncol in columns:
        key = ax.legend(row_major(handles, ncol), row_major(shown(labels), ncol), **{**kw, **kwargs, "ncol": ncol})
        if len(columns) > 1 and key.get_window_extent(measure_on(ax)).width <= room:
            break
    look = {k: v for k, v in kwargs.items() if k not in ("loc", "bbox_to_anchor", "ncol")}
    key._brainplot_movable = {"handles": handles, "labels": labels, "ncol": asked, "prop": kw["prop"], **look}
    return tag("legend", key)


def styled_legend(ax, active, look, **kwargs):
    """The key as its part look says: above the panel unless ``loc`` puts it inside."""
    kw = {k: v for k, v in {"ncol": look["ncol"]}.items() if v is not None}
    kw["prop"] = house_font(look["size"])
    if look["loc"] in (None, "above", "top_strip"):
        leg = legend_above(ax, active, **{**kwargs, **kw})
        if look["loc"] is not None:
            leg._brainplot_movable = None
    else:
        leg = ax.legend(**{"handlelength": 1.6, "frameon": False, **kwargs, "ncol": 1, **kw, "loc": look["loc"]})
        tag("legend", leg)
    for text in leg.get_texts():
        text.set_color(look["color"])
    return leg


def own_colorbar(ax, mappable, *, vlim, label=None, shrink=1.0, size=6):
    """Colour bar beside a stand-alone panel, as wide as every other colour bar in the house."""
    from .._guides import measure_head_outline_bbox_px
    from .._house import MM
    from .._tokens import LAYOUT_TOKENS

    width_mm, height_mm = (v / MM for v in ax.figure.get_size_inches())
    aspect = max(4.0, shrink * (height_mm - 10.0) / LAYOUT_TOKENS.cbar_width_mm)  # labels or nose take about 10 mm
    slot = max(0.06, 1.6 * LAYOUT_TOKENS.cbar_width_mm / width_mm)  # a narrower slot would squeeze the bar
    bar = ax.figure.colorbar(mappable, ax=ax, shrink=shrink, aspect=aspect, fraction=slot, pad=0.04)
    if measure_head_outline_bbox_px(ax, None):  # a scalp map: level with the head circle, not with the box and its nose

        def beside_head(cax, renderer):
            ax.apply_aspect()
            cax.set_box_aspect(None)  # the automatic layout sets it anew each time
            x0, y0, x1, y1 = measure_head_outline_bbox_px(ax, renderer)
            to_fig = ax.figure.transFigure.inverted()
            low, high = (to_fig.transform((x1, 0.5 * (y0 + y1) + k * shrink * (y1 - y0)))[1] for k in (-0.5, 0.5))
            left = cax.get_position(original=True).x0
            return Bbox.from_extents(left, low, left + LAYOUT_TOKENS.cbar_width_mm / width_mm, high)

        bar.ax.set_axes_locator(beside_head)
    elif ax.get_aspect() != "auto":  # an image that keeps its proportions is lower than its box

        def beside_image(cax, renderer):
            ax.apply_aspect()
            box = ax.get_position()
            cax.set_box_aspect(None)
            low, high = (0.5 * (box.y0 + box.y1) + k * shrink * box.height for k in (-0.5, 0.5))
            return Bbox.from_extents(box.x1 + 0.03, low, box.x1 + 0.03 + LAYOUT_TOKENS.cbar_width_mm / width_mm, high)

        bar.ax.set_axes_locator(beside_image)
    style_colorbar(bar, vlim=vlim, label=label, size=size)
    return bar


def style_colorbar(bar, *, size=6, vlim=None, label=None):
    bar.ax.tick_params(labelsize=size, width=0.4, length=2, direction="out")
    stepped = bar.cmap is not None and bar.cmap.N <= 20  # flat steps read as blocks; a hairline closes the pale ones
    bar.outline.set(visible=stepped, linewidth=0.4, edgecolor="#111111")
    if vlim is not None:
        lo, hi = float(vlim[0]), float(vlim[1])
        ticks, labels = _colorbar_ticks_and_labels(lo, hi)
        bar.set_ticks(ticks)
        bar.set_ticklabels(labels)
    if label is not None:
        bar.set_label(label)
    for axis in (bar.ax.xaxis, bar.ax.yaxis):
        axis.label.set_fontproperties(house_font(size))
    if bar.orientation == "vertical":  # the unit stands on top, unrotated
        on_top = bar.ax.transAxes + ScaledTranslation(0, 3 / 72, bar.ax.figure.dpi_scale_trans)
        bar.ax.yaxis.set_label_coords(0.0, 1.0, transform=on_top)
        bar.ax.yaxis.label.set(rotation=0, ha="left", va="bottom")
    set_tick_fonts(bar.ax)
    tag("colorbar", bar.ax)
