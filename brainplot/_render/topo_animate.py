"""Scalp maps that move through time, with a cursor on the waveform below."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ._axes import apply_style, house_font, style_colorbar, time_axis
from .topo_uncertainty import _base_map, _new_fig, write_gif

__all__ = ["animate"]


def animate(
    data: Any,
    path: Any,
    *,
    picks: Any = None,
    band: Any = None,
    windows: Any = None,
    times: Any = None,
    average: float | None = None,
    colors: Any = None,
    vlim=None,
    cmap: Any = None,
    ms_per_frame: int = 120,
    dpi: int = 200,
    style: Any = None,
) -> Path:
    """Write a GIF with one frame per time point.

    One Evoked runs above its butterfly plot; ``{name: Evoked}`` gives one map per name above their GFP curves.
    With ``picks`` the lower panel is the ERP averaged over those electrodes, which the maps mark with dots; ``band``
    and ``windows`` go to :func:`brainplot.erp.plot`.
    Colours keep one meaning in every frame.
    """
    from .._compose import shared_topo_scale
    from .._style import resolve_style, theme
    from .._tokens import LAYOUT_TOKENS
    from .microstate import plot_butterfly
    from .waveform import plot_erp_waveform

    active = resolve_style(style)
    single = not isinstance(data, Mapping)
    evs = {"": data} if single else dict(data)
    if not evs:
        raise ValueError("data holds no Evoked.")
    evs = {k: e.copy().pick("eeg") for k, e in evs.items()}
    first = next(iter(evs.values()))
    if any(e.ch_names != first.ch_names or not np.array_equal(e.times, first.times) for e in evs.values()):
        raise ValueError("Every Evoked needs the same EEG channels and the same times.")
    t = first.times
    when = np.arange(t[0], t[-1] + 1e-9, 0.02) if times is None else np.atleast_1d(np.asarray(times, dtype=float))
    if len(when) < 2 or (np.diff(when) <= 0).any() or when[0] < t[0] - 1e-9 or when[-1] > t[-1] + 1e-9:
        raise ValueError("times must be at least two increasing values in seconds inside the data.")
    if colors is None:
        colors = [active.colors[i % len(active.colors)] for i in range(len(evs))]
    elif isinstance(colors, Mapping):
        colors = [colors[k] for k in evs]
    if len(colors) != len(evs):
        raise ValueError("colors needs one entry per Evoked.")

    if picks is None and (band is not None or windows is not None):
        raise ValueError("band and windows describe an ERP; name its electrodes with picks.")
    picks = [picks] if isinstance(picks, str) else picks
    dots = None if picks is None else np.isin(first.ch_names, list(picks))
    if dots is not None and dots.sum() != len(set(picks)):
        raise ValueError(f"Unknown electrodes: {sorted(set(picks) - set(first.ch_names))}")

    ylim = None
    if dots is not None:
        y = np.array([e.data[dots].mean(0) for e in evs.values()])
        half = 0 if band is None else np.asarray(band, dtype=float)
        y = np.stack([y - half, y + half])
        lo, hi = min(0.0, float(y.min()) * 1e6), max(0.0, float(y.max()) * 1e6)
        ylim = (lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))

    def at_time(e, x):
        w = np.abs(t - x) <= (average or 0) / 2 + 1e-10
        if not w.any():
            w = np.arange(len(t)) == np.abs(t - x).argmin()
        return e.data[:, w].mean(1) * 1e6

    maps = {k: [at_time(e, x) for x in when] for k, e in evs.items()}
    if vlim is None:
        vlim, cmap = shared_topo_scale([m for ms in maps.values() for m in ms], first.info, cmap or active.cmap)

    n = len(evs)
    low = LAYOUT_TOKENS.ts_panel_h_mm
    d, gap = low * LAYOUT_TOKENS.topo_to_wave_ratio, 10.0  # the waveform carries the figure, the maps annotate it
    left, body, foot = 12.0, max(84.0, n * d + (n - 1) * gap), 9.0
    x0 = left + (body - n * d - (n - 1) * gap) / 2
    top = foot + low + 6.0

    def frame(i):
        fig, at = _new_fig(left + body + 14, top + d + (1 if single else 5), style)
        ax = at(left, foot, body, low)
        if picks is not None:
            with theme(replace(active, colors=tuple(colors))):
                plot_erp_waveform(
                    first if single else evs,
                    picks=list(picks),
                    band=band,
                    windows=windows,
                    ylim=ylim,
                    roi_label=False,
                    ax=ax,
                )
            if ax.get_legend():  # the names above the maps already carry the colours
                ax.get_legend().remove()
        elif single:
            plot_butterfly(first, ax=ax, style=style)
        else:
            apply_style(ax, style)
            for (k, e), c in zip(evs.items(), colors):
                ax.plot(t, e.data.std(0) * 1e6, color=c, lw=active.linewidth)
            ax.set_ylim(0, None)
            time_axis(ax, t, "ms", style=active)
            ax.set_ylabel("GFP (µV)", fontproperties=house_font(active.font_size), labelpad=3)
        ax.axvline(when[i], color=active.ink, lw=0.8, zorder=10)
        ax.annotate(
            f"{when[i] * 1000:.0f} ms".replace("-", "−"),
            (when[i], 1),
            xycoords=("data", "axes fraction"),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontproperties=house_font(7),
            color=active.ink,
        )
        for j, k in enumerate(evs):
            a = at(x0 + j * (d + gap), top, d, d)
            _base_map(a, maps[k][i], first.info, "µV", vlim, style, cmap=cmap, mask=dots)
            if k:
                a.set_title(k, fontproperties=house_font(7), color=colors[j], pad=2)
        bar = fig.colorbar(
            a.images[0],
            cax=at(left + body + 3, top + d / 2 - 7, 1.8, 14),
            extend=getattr(cmap, "colorbar_extend", "neither"),
        )
        style_colorbar(bar, vlim=vlim, label="µV")
        return fig

    return write_gif(map(frame, range(len(when))), path, ms_per_frame=ms_per_frame, dpi=dpi)
