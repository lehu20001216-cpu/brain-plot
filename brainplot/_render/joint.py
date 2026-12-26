"""ERP Joint Butterfly + Peak Topomaps renderer (``bp.erp.butterfly_topomap``).

Auto-detects GFP peaks (when ``times=None``) or renders explicit latency slices
as a top row of scalp topomaps sharing one calibrated colorbar (``RdBu_r``, ``µV``),
connected by clean callout leader lines to dotted vertical latency markers on the
multi-channel butterfly + GFP trace below.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Any
import warnings

import numpy as np

from .._assemble import _PAGE_HEIGHT_MM
from .._auto import say
from .._house import ERP_CMAP, TOPO, common_sphere
from .._namespace import caller_level
from .._tokens import LAYOUT_TOKENS
from .._slide_helpers import shared_vmax, without_bads
from .._inputs import require_voltage, scale_eeg, seconds
from .._parts import tag
from .._style import resolve_style
from ._axes import apply_style, house_font, panel_name, set_tick_fonts, time_axis
from .topomap import draw_topomap

__all__ = ["plot_erp_joint"]

_PANEL_MM = (65.6, 38.5)  # the data box of a single figure 88 mm wide
_LONG_PANEL_MM = (82.0, 38.5)  # waveforms under three maps, in a figure 105 mm wide


def _detect_gfp_peaks(
    ch_data: np.ndarray,
    times_s: np.ndarray,
    *,
    n_peaks: int = 3,
    min_peak_distance_ms: float = 50.0,
    highest: bool = False,
) -> list[float]:
    """Return up to *n_peaks* chronologically sorted GFP peak latencies (in seconds)."""
    from scipy.signal import find_peaks, peak_prominences

    gfp = np.std(ch_data, axis=0, ddof=0)
    post_mask = times_s >= 0.0
    if int(np.sum(post_mask)) >= 3:
        idx_offset = int(np.flatnonzero(post_mask)[0])
        gfp_search = gfp[post_mask]
        t_search = times_s[post_mask]
    else:
        idx_offset = 0
        gfp_search = gfp
        t_search = times_s

    dt = float(np.median(np.diff(t_search))) if t_search.size > 1 else 0.01
    min_dist = max(1, int(round((float(min_peak_distance_ms) / 1000.0) / max(dt, 1e-6))))
    peaks, _ = find_peaks(gfp_search, distance=min_dist)

    k = max(1, int(n_peaks))
    if peaks.size == 0:
        best = [int(np.argmax(gfp_search))]
    else:
        # the highest may be ripples on a late plateau
        order = np.argsort(gfp_search[peaks] if highest else peak_prominences(gfp_search, peaks)[0])[::-1]
        best = sorted(int(p) for p in peaks[order[:k]])

    return [float(times_s[idx_offset + p]) for p in best]


def _moments(
    times: Any, ch_data: np.ndarray, t_s: np.ndarray, n_peaks: int, min_peak_distance_ms: float
) -> list[float]:
    """Latencies of the maps: those asked for, MNE's highest peaks with ``"peaks"``, else the most prominent ones."""
    if isinstance(times, str) and times != "peaks":
        raise ValueError(f"times={times!r}: give latencies in seconds, or 'peaks' for the highest peaks.")
    if times is None or isinstance(times, str):
        found = _detect_gfp_peaks(
            ch_data, t_s, n_peaks=n_peaks, min_peak_distance_ms=min_peak_distance_ms, highest=times is not None
        )
        say({"times": [round(t, 3) for t in found]})
        return found
    wanted = [float(t) for t in np.atleast_1d(times)]
    if not wanted:
        raise ValueError("times must contain at least one latency in seconds.")
    for tv in wanted:
        if not np.isfinite(tv) or tv < float(t_s[0]) - 1e-9 or tv > float(t_s[-1]) + 1e-9:
            raise ValueError(f"Requested latency {tv!r} s falls outside data range [{t_s[0]:g}, {t_s[-1]:g}] s.")
    return wanted


def _extract_joint_inputs(
    data: Any,
    *,
    times: Any = None,
    info: Any = None,
    picks: Any = None,
    unit: str | None = None,
) -> tuple[np.ndarray, np.ndarray, Any]:
    """Normalize Evoked or (n_ch, n_times) array into ``(data_uV, times_s, mne_info)`` without mutating inputs."""
    import mne

    if isinstance(data, mne.Evoked):
        if unit is not None:
            raise ValueError("unit applies only to arrays; mne.Evoked already stores data in SI units.")
        ev = data.copy()
        if picks is not None:
            from .._masks import validate_picks

            validate_picks(ev, picks, caller="bp.erp.butterfly_topomap")
            ev.pick(picks, exclude="bads")  # a bad channel stays only if picks names it
        else:
            good = [ch for ch in ev.ch_names if ch not in ev.info["bads"]]
            if not good:
                raise ValueError("Every channel is marked bad in info['bads'].")
            ev.pick(good)
            if "eeg" in ev:
                ev.pick("eeg")
        if len(ev.ch_names) < 2:
            raise ValueError(
                f"bp.erp.butterfly_topomap() requires at least 2 channels with sensor positions; got {len(ev.ch_names)}."
            )
        require_voltage(ev.info)
        ch_data = np.asarray(ev.data, dtype=float) * scale_eeg("V")
        t_s = seconds(ev.times, size=ch_data.shape[1])
        return ch_data, t_s, ev.info

    if info is None or not isinstance(info, mne.Info):
        raise ValueError("Array input to bp.erp.butterfly_topomap() requires info= (mne.Info with sensor positions).")
    if times is None:
        raise ValueError("Array input to bp.erp.butterfly_topomap() requires times= in seconds.")
    if unit is None:
        raise ValueError("Array input to bp.erp.butterfly_topomap() requires unit= ('V', 'mV', or 'uV').")

    arr = np.asarray(data, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError(
            f"bp.erp.butterfly_topomap() requires a 2-D (n_channels, n_times) array with >=2 channels; got {arr.shape}."
        )
    if arr.shape[0] != len(info["ch_names"]):
        raise ValueError(f"Channel count ({arr.shape[0]}) does not match info ({len(info['ch_names'])}).")
    if not np.isfinite(arr).all():
        raise ValueError("Input array to bp.erp.butterfly_topomap() must contain only finite values.")
    t_s = seconds(times, size=arr.shape[1])
    ch_data = arr * scale_eeg(unit)
    if picks is not None:
        sel = mne.pick_info(info, mne.pick_channels(info["ch_names"], include=list(picks)), copy=True)
        idx = [info["ch_names"].index(ch) for ch in sel["ch_names"]]
        ch_data = ch_data[idx]
        info = sel
    else:
        kept, info = without_bads(ch_data.T, info)
        ch_data = kept.T
    return ch_data, t_s, info


@dataclass
class Linked:
    """One condition: a row of scalp maps over a panel, each map tied to a moment of it."""

    maps: list[Callable[[Any], Any]]  # draw(ax), with the guide of the colour scale
    names: list[str]  # above the maps
    panel: Callable[[Any], Any]
    moments: list[float]  # where the lines from the maps arrive
    title: str | None = None


def linked_figure(parts: Sequence[Linked], *, bars: Collection[str], style: Any) -> Any:
    """The conditions on one page: two side by side, or below each other where they do not fit.

    ``bars``: which of "maps" and "panel" have a colour bar beside them.
    """
    active = resolve_style(style)
    try:
        fig = _linked_page(parts, min(2, len(parts)), active, bars)
    except ValueError:
        if len(parts) == 1:
            raise
        fig = _linked_page(parts, 1, active, bars)
    slots = fig._brainplot_compose_slots
    panels = [slots[f"panel{i}"][0] for i in range(len(parts))]
    fig._brainplot_joint_axes = panels + [ax for ax in fig.axes if ax not in panels] * (len(parts) == 1)
    for i, (part, ax) in enumerate(zip(parts, panels)):
        for ax_map, t in zip(slots[f"maps{i}"], part.moments, strict=True):
            leader(fig, ax_map, ax, (t, ax.get_ylim()[1]))
        if part.title:
            first = slots[f"maps{i}"][0]
            aside = 72 * fig.get_figwidth() * (ax.get_position().x0 - first.get_position().x0)
            up = 1.25 * active.title_size * max(name.count("\n") + 1 for name in part.names)
            panel_name(first, part.title, size=active.title_size, color=active.ink, right=aside - 5.0, up=up)
    height = 25.4 * fig.get_figheight()
    if height > _PAGE_HEIGHT_MM:
        warnings.warn(
            f"The figure is {height:.0f} mm high, a page holds {_PAGE_HEIGHT_MM:.0f}. Draw some of the "
            f"{len(parts)} conditions, such as one group, in a figure of their own.",
            stacklevel=caller_level(),
        )
    return fig


def headings(data: Any, title: str | None) -> list[str | None]:
    """The names of the conditions; a title of the whole figure stands above the first."""
    if not isinstance(data, Mapping):
        return [title]
    first, *others = map(str, data)
    return [f"{title}\n{first}" if title else first, *others]


def _linked_page(parts: Sequence[Linked], across: int, active: Any, bars: Collection[str]) -> Any:
    from .._compose import panel_spec, topo_grid_panel_spec
    from .._guides import name_width_mm
    from .._page import compose_mosaic

    head = LAYOUT_TOKENS.ts_panel_h_mm * LAYOUT_TOKENS.topo_to_wave_ratio
    head = min(head, 150.0 / max(len(p.maps) for p in parts) - 4.0)
    widest = name_width_mm([line for p in parts for name in p.names for line in name.split("\n")], active.title_size)
    long = len(parts) == 1 and len(parts[0].maps) == 3 and "panel" not in bars
    panel_mm = _LONG_PANEL_MM if long else _PANEL_MM
    gap = 0.5 * head if long else 4.0
    specs: dict[str, Any] = {}
    for i, part in enumerate(parts):
        specs[f"maps{i}"] = topo_grid_panel_spec(
            [partial(_named, draw, name, active) for draw, name in zip(part.maps, part.names, strict=True)],
            nrow=1,
            ncol=len(part.maps),
            diameter_mm=head,
            col_gap_mm=max(gap, widest + 1.0 - head),
            flush=True,
        )
        specs[f"maps{i}"].meta["least_step_mm"] = widest + 1.0
        if part.title:  # stands above the names of the maps
            specs[f"maps{i}"].meta["room_up"] = 1.5 * active.title_size * (part.title.count("\n") + 1)
        specs[f"panel{i}"] = panel_spec(part.panel, panel_mm)
    layout, beside_bar, heights = [], {}, {}
    for start in range(0, len(parts), across):
        row = range(start, min(start + across, len(parts)))
        for kind, other, height in (("maps", "panel", 0.6 * head), ("panel", "maps", 0.7 * panel_mm[1])):
            keys, bar = [f"{kind}{i}" for i in row], f"cbar:{kind}{row[-1]}"
            layout.append(keys + [bar] * (kind in bars))
            if kind in bars:
                heights[bar] = height
            else:  # leaves the room of the other bar free
                beside_bar[keys[-1]] = f"cbar:{other}{row[-1]}"
    cells = max(map(len, layout))
    return compose_mosaic(
        [[*row, *["."] * (cells - len(row))] for row in layout],
        specs,
        style=active,
        max_width_mm=105.0 if long else 88.0 if len(parts) == 1 and len(part.maps) <= 3 else 180.0,
        cbar_height_by_group=heights,
        justify={k for k in specs if k.startswith("panel")},
        beside_bar=beside_bar,
        label_panels=False,
    ).fig


def _named(draw: Callable[[Any], Any], name: str, active: Any, ax: Any) -> Any:
    """A map with the moment it shows above it."""
    out = draw(ax)
    ax._brainplot_keep_title = True
    tag("window_name", ax.set_title(name, fontproperties=house_font(active.title_size), color=active.ink, pad=3.0))
    return out


def draw_linked_map(vec: np.ndarray, info: Any, look: dict[str, Any], unit: str, active: Any, ax: Any) -> Any:
    """One scalp map, with the guide of its colour scale."""
    from .._guides import mappable_guides

    ax.patch.set_facecolor("none" if active.ppt_transparent else active.facecolor)
    im, _ = draw_topomap(vec, info, axes=ax, show=False, **look)
    return SimpleNamespace(guides=mappable_guides([im], unit, "maps", label=unit))


def leader(root: Any, ax_map: Any, ax: Any, point: tuple[float, float], color: str = "#9AA4AF") -> None:
    """Thin line from the foot of a scalp map to a point of the panel."""
    from matplotlib.patches import ConnectionPatch

    line = ConnectionPatch(
        xyA=(0.5, 0.0), coordsA=ax_map.transAxes, xyB=point, coordsB=ax.transData, axesA=ax_map, axesB=ax
    )
    line.set(color=color, linewidth=0.5, zorder=5)
    tag("link", root.add_artist(line))


def plot_erp_joint(
    data: Any,
    *,
    times: Sequence[float] | float | str | None = None,
    info: Any = None,
    picks: Any = None,
    unit: str | None = None,
    n_peaks: int = 3,
    min_peak_distance_ms: float = 50.0,
    show_gfp: bool = True,
    vlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    cmap: str | None = None,
    sensors: bool | str | None = None,
    title: str | None = None,
    style: Any = None,
    topomap_args: dict[str, Any] | None = None,
) -> Any:
    """Render an ERP joint plot: scalp topomaps at GFP peaks connected to a butterfly + GFP trace.

    Parameters
    ----------
    data : mne.Evoked | np.ndarray | dict
        Preprocessed ``mne.Evoked`` (several by name share moments and scales) or 2-D ``(n_channels, n_times)`` array (with ``info``,
        ``times``, and ``unit``).
    times : sequence of float | float | 'peaks' | None, optional
        Latencies in seconds for the scalp topomaps (for ``Evoked``), or sample grid in seconds
        (for arrays). Without it the ``n_peaks`` most prominent GFP peaks; ``'peaks'`` takes the highest, as MNE.
    info : mne.Info | None, optional
        Sensor info required when ``data`` is a NumPy array.
    picks : str | sequence of str | None, optional
        Channels of the butterfly; the maps always show all of them.
    unit : str | None, optional
        Voltage unit for array inputs (``'V'``, ``'mV'``, ``'uV'``).
    n_peaks : int, default 3
        Maximum number of auto-detected GFP peaks when ``times`` is None.
    min_peak_distance_ms : float, default 50.0
        Minimum separation in milliseconds between auto-detected GFP peaks.
    show_gfp : bool, default True
        Overlay the Global Field Power (GFP) envelope on the butterfly trace.
    vlim : tuple[float, float] | None, optional
        Shared symmetric color limits ``(vmin, vmax)`` in µV across all topomaps.
    cmap : str | None, optional
        Diverging colormap name (defaults to active style or ``'RdBu_r'``).
    sensors : bool | str | None, optional
        Whether to draw sensor markers on the topomaps (defaults to active style).
    title : str | None, optional
        Optional overall title for the joint panel.
    style : str | Style | None, optional
        Optional style preset override.
    topomap_args : dict | None, optional
        Extra keyword arguments forwarded to the scalp maps.

    Returns
    -------
    matplotlib.figure.Figure
        The root Matplotlib Figure containing the topomap row, calibrated colorbar,
        callout leader lines, and butterfly + GFP panel.
    """
    active = resolve_style(style)
    values = list(data.values()) if isinstance(data, Mapping) else [data]
    is_array = not (type(values[0]).__module__ or "").startswith("mne.")
    grid = times if is_array and times is not None and not isinstance(times, str) else None
    read = partial(_extract_joint_inputs, times=grid, info=info, unit=unit)
    curves = [read(v, picks=picks) for v in values]
    scalp = curves if picks is None else [read(v) for v in values]  # the maps show every electrode
    if any(len({(volts.shape, tuple(at_info["ch_names"])) for volts, _, at_info in r}) > 1 for r in (curves, scalp)):
        raise ValueError("The conditions have different channels or times, so they share no moments.")
    t_s = curves[0][1]
    mean = np.mean([volts for volts, _, _ in curves], axis=0)
    moments = _moments(None if grid is not None else times, mean, t_s, n_peaks, min_peak_distance_ms)
    at = [int(np.argmin(np.abs(t_s - t))) for t in moments]
    sphere = common_sphere(scalp[0][2])
    if vlim is None:
        vmax = shared_vmax([m for volts, _, _ in scalp for m in volts[:, at].T], scalp[0][2], sphere) or 1.0
        vlim = (-vmax, vmax)
    if ylim is None:
        low, high = min(float(c.min()) for c, _, _ in curves), max(float(c.max()) for c, _, _ in curves)
        if show_gfp:
            high = max(high, *(float(np.std(c, axis=0).max()) for c, _, _ in curves))
        pad = max(0.12 * (high - low), 0.5)
        ylim = (low - pad, high + pad)

    topo_kw: dict[str, Any] = {
        **TOPO,
        "sphere": sphere,
        "cmap": cmap or active.cmap or ERP_CMAP,
        "vlim": (float(vlim[0]), float(vlim[1])),
        "sensors": active.topomap_sensors if sensors is None else sensors,
        **(topomap_args or {}),
    }
    parts = [
        Linked(
            maps=[partial(draw_linked_map, volts[:, i], at_info, topo_kw, "µV", active) for i in at],
            names=[f"{int(round(t * 1000.0))} ms" for t in moments],
            panel=partial(_draw_butterfly, drawn, t_s, moments, show_gfp, ylim, active),
            moments=moments,
            title=name,
        )
        for name, (drawn, _, _), (volts, _, at_info) in zip(headings(data, title), curves, scalp, strict=True)
    ]
    return linked_figure(parts, bars={"maps"}, style=style)


def _draw_butterfly(
    ch_data: np.ndarray, t_s: np.ndarray, moments: Sequence[float], show_gfp: bool, ylim: Any, active: Any, ax: Any
) -> None:
    """All channels and their GFP, with a line at each moment."""
    ax.patch.set_facecolor("none" if active.ppt_transparent else active.axes_facecolor or active.facecolor)
    for channel in ch_data:
        look = {"color": active.butterfly_color, "lw": 0.55, "alpha": 0.5, "label": "_nolegend_"}
        tag("line", *ax.plot(t_s, channel, zorder=2, **look))
    gfp = np.std(ch_data, axis=0, ddof=0)
    if show_gfp:
        tag("gfp", *ax.plot(t_s, gfp, color=active.ink, lw=max(1.3, active.linewidth), label="GFP", zorder=4))
    tag("event_line", ax.axvline(0.0, color=active.zero_v_color, lw=active.zero_v_lw, ls="--", zorder=1))
    tag("zero_line", ax.axhline(0.0, color=active.zero_h_color, lw=active.zero_h_lw, zorder=1))
    for i, t in enumerate(moments):
        tag("mark", ax.axvline(t, color="#9AA4AF", lw=0.5, zorder=3), item=i)
    ax.set_ylim(*sorted(ylim))
    if active.polarity == "negative_up":
        ax.invert_yaxis()
    ax.set_xlim(float(t_s[0]), float(t_s[-1]))
    apply_style(ax, active)
    time_axis(ax, t_s, "ms", style=active)
    ax.set_ylabel("Amplitude (µV)", fontproperties=house_font(active.font_size), color=active.ink)
    set_tick_fonts(ax)
    if show_gfp:
        word = ax.annotate(
            "GFP",
            (t_s[-1], gfp[-1]),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontproperties=house_font(active.tick_size),
            fontweight="bold",
            color=active.ink,
            annotation_clip=False,
        )
        tag("name", word)
