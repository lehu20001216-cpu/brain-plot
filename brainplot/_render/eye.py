"""Eye-movement figures: scanpath, fixation map, gaze position and saccade dynamics.

Positions are on screen: ``x`` to the right and ``y`` downwards from the upper left corner, in pixels or degrees.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .._house import MM, PANEL_SIZE_MM
from .._parts import note, tag, with_colors
from .._tokens import MAGNITUDE_CMAP
from ._axes import apply_style, house_font, legend_above, measure_on, new_ax, set_tick_fonts, time_axis, zero_lines

# column names of common event tables (EyeLink Data Viewer, Tobii Pro Lab, SMI BeGaze), lower case
_NAMES = {
    "x": ("x", "fix_x", "avg_x", "current_fix_x", "fixation x", "fixation position x [px]"),
    "y": ("y", "fix_y", "avg_y", "current_fix_y", "fixation y", "fixation position y [px]"),
    "duration": ("duration", "dur", "current_fix_duration", "gaze event duration", "event duration [ms]"),
    "amplitude": (
        "amplitude",
        "ampl",
        "current_sac_amplitude",
        "next_sac_amplitude",
        "saccade amplitude",
        "amplitude [°]",
    ),
    "velocity": (
        "velocity",
        "peak_velocity",
        "current_sac_peak_velocity",
        "next_sac_peak_velocity",
        "peak velocity",
        "peak velocity [°/s]",
    ),
}


def _columns(data: Any, given: Mapping[str, str | None]) -> dict[str, np.ndarray]:
    """The asked columns of an event table as numbers; common names of other programs are understood."""
    names = list(data.columns) if hasattr(data, "columns") else list(data)
    lower, out = {str(n).strip().lower(): n for n in names}, {}
    for key, name in given.items():
        if name is None:
            name = next((lower[n] for n in _NAMES[key] if n in lower), None)
        if name not in names:
            raise ValueError(f"No column for {key!r}: give {key}= one of {names}.")
        out[key] = np.asarray(data[name], dtype=float)
    return out


def _fixations(data: Any, x: str | None, y: str | None, duration: str | None) -> tuple[np.ndarray, ...]:
    cols = _columns(data, {"x": x, "y": y, "duration": duration})
    ok = np.isfinite(cols["x"]) & np.isfinite(cols["y"]) & (cols["duration"] > 0)
    if not ok.any():
        raise ValueError("No fixation with a position and a duration.")
    return tuple(cols[k][ok] for k in ("x", "y", "duration"))


def _screen_ax(ax: Any, screen: Sequence[float], background: Any, style: Any) -> tuple[Any, Any]:
    """An Axes that is the screen: right proportions, origin in the upper left corner, a thin frame."""
    w, h = (float(v) for v in screen)
    if not (w > 0 and h > 0):
        raise ValueError(f"screen is (width, height), both positive; got {tuple(screen)!r}.")
    width = PANEL_SIZE_MM["erp"][0]
    ax = new_ax(ax, figsize=(width * MM, ((width - 14.0) * h / w + 10.0) * MM), mode="erp", style=style)
    active = apply_style(ax, style)
    if background is not None:
        ax.imshow(np.asarray(background), extent=(0, w, h, 0), aspect="equal", zorder=0)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for side in ax.spines.values():
        side.set(visible=True, position=("outward", 0), linewidth=0.6, color="0.6")
    return ax, active


def _areas(ax: Any, active: Any, areas: Mapping[str, Sequence[float]] | None) -> None:
    """Outlined, named regions ``{name: (left, top, right, bottom)}``."""
    from matplotlib.patches import Rectangle

    for i, (name, (x0, y0, x1, y1)) in enumerate((areas or {}).items()):
        box = Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=active.ink, lw=0.7, zorder=3)
        tag("area", ax.add_patch(box), item=i)
        text = ax.annotate(
            name,
            (x0, y0),
            xytext=(0, 2),
            textcoords="offset points",
            va="bottom",
            color=active.ink,
            fontproperties=house_font(active.tick_size),
            zorder=5,
        )
        tag("name", text)


def plot_scanpath(
    data: Any,
    *,
    screen: Sequence[float],
    x: str | None = None,
    y: str | None = None,
    duration: str | None = None,
    background: Any = None,
    areas: Mapping[str, Sequence[float]] | None = None,
    ax: Any = None,
    style: Any = None,
) -> Any:
    """Draw where the eyes went: one dot per fixation in order, its area proportional to its duration.

    Parameters
    ----------
    data : pandas.DataFrame | Mapping
        One row per fixation in the order of time, with position and duration (ms). Column names of EyeLink, Tobii and
        SMI reports are recognised; otherwise name them with ``x``, ``y`` and ``duration``.
    screen : (width, height)
        Size of the screen in the unit of the positions. The origin is its upper left corner.
    background : image | None
        The stimulus, stretched over the screen.
    areas : dict | None
        Regions of interest, ``{name: (left, top, right, bottom)}``.
    """
    from matplotlib.lines import Line2D

    fx, fy, ms = _fixations(data, x, y, duration)
    ax, active = _screen_ax(ax, screen, background, style)
    _areas(ax, active, areas)
    colour = active.colors[0]
    tag("link", *ax.plot(fx, fy, color=colour, lw=0.8, alpha=0.7, zorder=2))

    scale = min(0.22, 180.0 / ms.max())  # 250 ms: 7.4 pt across; the longest fixation at most 13 pt

    def area(value: Any) -> Any:
        return np.maximum(scale * np.asarray(value, dtype=float), 6.0)

    dots = ax.scatter(fx, fy, s=area(ms), color=colour, alpha=0.45, lw=0.5, zorder=4)
    dots.set_edgecolor("white")
    tag("point", dots)
    if len(fx) <= 40:  # more numbers than that only hide the path
        look = {"color": active.ink, "fontproperties": house_font(5.5), "ha": "center", "va": "center_baseline"}
        around = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
        places = [(0, 0), *((r * a, r * b) for r in (7, 12) for a, b in around)]
        ax.apply_aspect()  # the box as it will be drawn
        renderer, taken = measure_on(ax), []
        for i, at in enumerate(zip(fx, fy), 1):
            text = ax.annotate(str(i), at, xytext=(0, 0), textcoords="offset points", zorder=5, **look)
            for step in places:
                text.set_position(step)  # beside its dot where another number stands on it
                box = text.get_window_extent(renderer)
                if not any(box.overlaps(b) for b in taken):
                    break
            else:
                text.set_position((0, 0))
            taken.append(box)
            tag("value", text)
    sizes = [v for v in (100, 200, 500, 1000, 2000) if ms.min() <= v <= 1.3 * ms.max()][-3:] or [round(ms.max())]
    keys = [
        Line2D([], [], ls="none", marker="o", ms=float(np.sqrt(area(v))), color=colour, alpha=0.45, mew=0)
        for v in sizes
    ]
    wide = keys[-1].get_markersize() / active.legend_size
    legend_above(
        ax,
        active,
        handles=keys,
        labels=[f"{v} ms" for v in sizes],
        ncol=len(sizes),
        handlelength=wide,
        handletextpad=0.3,
    )
    note("Dots are fixations in order; their area is proportional to the duration.")
    return ax


def plot_fixations(
    data: Any,
    *,
    screen: Sequence[float],
    x: str | None = None,
    y: str | None = None,
    duration: str | None = None,
    sigma: float | None = None,
    background: Any = None,
    areas: Mapping[str, Sequence[float]] | None = None,
    vlim: tuple[float, float] | None = None,
    cmap: Any = None,
    ax: Any = None,
    style: Any = None,
) -> Any:
    """Draw where people looked and for how long: fixation durations smoothed over the screen.

    Parameters
    ----------
    data : pandas.DataFrame | Mapping
        One row per fixation of one or more people; see ``scanpath``.
    screen : (width, height)
        Size of the screen in the unit of the positions.
    sigma : float | None
        Width (SD) of the smoothing in the unit of the positions; one degree of visual angle is usual. By default 1/40
        of the screen width.
    background, areas
        See ``scanpath``. Over a stimulus the colours fade out where nobody looked.

    Notes
    -----
    The value at a point is the viewing time around it in seconds, each fixation weighted by its distance from the
    point (weight 1 at the point itself).
    """
    from matplotlib import colormaps

    fx, fy, ms = _fixations(data, x, y, duration)
    w, h = (float(v) for v in screen)
    sd = w / 40 if sigma is None else float(sigma)
    if not sd > 0:
        raise ValueError(f"sigma must be positive; got {sigma!r}.")
    ax, active = _screen_ax(ax, screen, background, style)
    nx = 480
    gx, gy = (np.arange(nx) + 0.5) * w / nx, (np.arange(round(nx * h / w)) + 0.5) * w / nx
    across, down = (np.exp(-0.5 * ((g[:, None] - f) / sd) ** 2) for g, f in ((gx, fx), (gy, fy)))
    seconds = (down * ms / 1000.0) @ across.T
    lo, hi = vlim or (0.0, float(seconds.max()))
    colours = colormaps[cmap] if isinstance(cmap, str) else cmap or MAGNITUDE_CMAP
    im = ax.imshow(seconds, extent=(0, w, h, 0), cmap=colours, vmin=lo, vmax=hi, aspect="equal", zorder=1)
    if background is not None:
        im.set_alpha(np.clip((seconds - lo) / (0.35 * (hi - lo)), 0, 0.85))
    tag("image", im)
    _areas(ax, active, areas)
    return ax


def plot_position(
    data: Any,
    *,
    times: Any,
    saccades: Sequence[Sequence[float]] | None = None,
    labels: Sequence[str] = ("Horizontal", "Vertical"),
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    time_unit: str = "ms",
    ax: Any = None,
    style: Any = None,
) -> Any:
    """Draw gaze position over time, horizontal and vertical.

    Parameters
    ----------
    data : array, shape (2, n_times)
        Horizontal and vertical position; NaN during blinks leaves a gap.
    times : array
        Time in seconds.
    saccades : sequence of (start, end) | None
        Times of saccades in seconds, shaded.
    colors : sequence | dict | None
        One colour per line, in order or by its label.
    """
    from .._inputs import seconds

    xy, t = np.asarray(data, dtype=float), seconds(times)
    if xy.ndim != 2 or xy.shape != (len(labels), t.size):
        raise ValueError(f"data must be {len(labels)} rows of {t.size} values; got shape {xy.shape}.")
    ax = new_ax(ax, mode="waveform", style=style)
    active = with_colors(apply_style(ax, style, n_series=len(xy)), colors, labels)
    for i, (start, end) in enumerate(() if saccades is None else saccades):
        if end >= t[0] and start <= t[-1]:
            span = ax.axvspan(start, end, color=active.window_color, alpha=0.9, lw=0, zorder=0)
            tag("window", span, item=i)
    if t[0] < 0 < t[-1]:
        zero_lines(ax, active, v=0)
    for i, (row, name) in enumerate(zip(xy, labels)):
        tag("line", *ax.plot(t, row, color=active.colors[i], lw=active.linewidth, label=name, zorder=3), item=i)
    time_axis(ax, t, time_unit, mode="waveform", style=active)
    ax.set_ylabel("Gaze position (px)", fontproperties=house_font(active.font_size))
    legend_above(ax, active)
    return ax


def plot_saccades(
    data: Any,
    *,
    amplitude: str | None = None,
    velocity: str | None = None,
    hue: str | None = None,
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    ax: Any = None,
    style: Any = None,
) -> Any:
    """Draw the main sequence: peak velocity of saccades against their amplitude, on log axes with a power-law fit
    (Theil-Sen, which a few blinks do not bend). Groups above 2000 saccades are fitted on 2000 drawn with a fixed seed;
    all points are still drawn.

    Parameters
    ----------
    data : pandas.DataFrame | Mapping
        One row per saccade with amplitude (°) and peak velocity (°/s). Column names of EyeLink, Tobii and SMI reports
        are recognised; otherwise name them.
    hue : str | None
        Column with the condition or group: one colour and one fit each.
    colors : sequence | dict | None
        One colour per group, in order or by name.

    Notes
    -----
    ``ax._brainplot_stats`` holds the exponent and the velocity at 1° of each fit.
    """
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    from scipy.stats import theilslopes

    cols = _columns(data, {"amplitude": amplitude, "velocity": velocity})
    a, v = cols["amplitude"], cols["velocity"]
    ok = (a > 0) & (v > 0) & np.isfinite(a * v)
    if ok.sum() < 3:
        raise ValueError("The main sequence needs at least three saccades with positive amplitude and velocity.")
    a, v = a[ok], v[ok]
    group = np.full(a.size, "") if hue is None else np.asarray(data[hue]).astype(str)[ok]
    names = list(dict.fromkeys(group))
    ax = new_ax(ax, mode="erp", style=style)
    active = with_colors(apply_style(ax, style, n_series=len(names)), colors, names)
    stats = {}
    for i, name in enumerate(names):
        x, y = a[group == name], v[group == name]
        colour = active.colors[i % len(active.colors)]
        dots = ax.scatter(x, y, s=9, color=colour, alpha=0.5, lw=0, label=name or None, zorder=2)
        tag("point", dots, item=i)
        if x.size > 2 and np.ptp(x) > 0:
            if x.size > 2000:
                idx = np.random.default_rng(0).choice(x.size, size=2000, replace=False)
                xf, yf = x[idx], y[idx]
            else:
                xf, yf = x, y
            slope, base = theilslopes(np.log10(yf), np.log10(xf))[:2]  # blinks give wild velocities; the median holds
            ends = np.array([x.min(), x.max()])
            line = ax.plot(ends, 10**base * ends**slope, color=active.ink if hue is None else colour, lw=1.2, zorder=3)
            tag("fit", *line, item=i)
            stats[name] = {"exponent": slope, "velocity_at_1deg": 10**base}
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        axis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:g}"))
        axis.set_minor_formatter(NullFormatter())
    set_tick_fonts(ax)
    ax.set_xlabel("Saccade amplitude (°)", fontproperties=house_font(active.font_size))
    ax.set_ylabel("Peak velocity (°/s)", fontproperties=house_font(active.font_size))
    if hue is not None:
        legend_above(ax, active, handletextpad=0.2)
    ax._brainplot_stats = stats
    return ax


def plot_looks(
    data: Mapping[str, Any],
    *,
    times: Any,
    chance: float | None = None,
    ci: Any = None,
    mask: Any = None,
    alpha: float = 0.05,
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    time_unit: str | None = "ms",
    ax: Any = None,
    style: Any = None,
) -> Any:
    """Draw the proportion of looks to each area over time (visual world), the mean across people.

    Parameters
    ----------
    data : dict
        ``{area: (n_subjects, n_times)}``, proportions between 0 and 1.
    times : array
        Time in seconds.
    chance : float | None
        Level expected without a preference, drawn as a dashed line.
    ci : bool | float | {'se'} | None, default None
        Error band of the mean.
    mask : array-like | sequence | MNE cluster result | None
        Optional significance mask over time.
    colors : sequence | dict | None
        One colour per area, in order or by name.
    """
    from .group_panels import plot_timecourse

    if any(np.nanmin(v) < 0 or np.nanmax(v) > 1 for v in data.values()):
        raise ValueError("looks are proportions: values must lie between 0 and 1.")
    how = {"times": times, "ci": ci, "mask": mask, "alpha": alpha, "colors": colors, "time_unit": time_unit}
    ax = plot_timecourse(data, ylabel="Proportion of looks", ax=ax, style=style, **how)
    if chance is not None:
        tag("reference", ax.axhline(chance, color="0.45", lw=0.7, ls="--", zorder=1))
    return ax
