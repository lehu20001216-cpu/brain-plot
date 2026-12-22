"""ERP Joint Butterfly + Peak Topomaps renderer (``bp.erp.butterfly_topomap``).

Auto-detects GFP peaks (when ``times=None``) or renders explicit latency slices
as a top row of scalp topomaps sharing one calibrated colorbar (``RdBu_r``, ``µV``),
connected by clean callout leader lines to dotted vertical latency markers on the
multi-channel butterfly + GFP trace below.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .._house import ERP_CMAP, MM, TOPO, common_sphere
from .._tokens import LAYOUT_TOKENS, snap_width_mm
from .._inputs import require_voltage, scale_eeg, seconds
from .._style import resolve_style
from ._axes import apply_style, house_font, set_tick_fonts, style_colorbar, time_axis
from .topomap import _root_figure, draw_topomap

__all__ = ["plot_erp_joint"]


def _detect_gfp_peaks(
    ch_data: np.ndarray,
    times_s: np.ndarray,
    *,
    n_peaks: int = 3,
    min_peak_distance_s: float = 0.05,
) -> list[float]:
    """Return up to *n_peaks* chronologically sorted GFP peak latencies (in seconds)."""
    from scipy.signal import find_peaks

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
    min_dist = max(1, int(round(float(min_peak_distance_s) / max(dt, 1e-6))))
    peaks, _ = find_peaks(gfp_search, distance=min_dist)

    k = max(1, int(n_peaks))
    if peaks.size == 0:
        best = [int(np.argmax(gfp_search))]
    else:
        order = np.argsort(gfp_search[peaks])[::-1]
        best = sorted(int(p) for p in peaks[order[:k]])

    return [float(times_s[idx_offset + p]) for p in best]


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
            ev.pick(picks)
        else:
            try:
                ev.pick("eeg")
            except ValueError:
                pass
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
    return ch_data, t_s, info


def plot_erp_joint(
    data: Any,
    *,
    times: Sequence[float] | float | str | None = None,
    info: Any = None,
    picks: Any = None,
    unit: str | None = None,
    n_peaks: int = 3,
    min_peak_distance_s: float = 0.05,
    show_gfp: bool = True,
    vlim: tuple[float, float] | None = None,
    cmap: str | None = None,
    polarity: str | None = None,
    sensors: bool | str | None = None,
    title: str | None = None,
    subfig: Any = None,
    figsize: tuple[float, float] | None = None,
    style: Any = None,
    topomap_args: dict[str, Any] | None = None,
) -> Any:
    """Render an ERP joint plot: scalp topomaps at GFP peaks connected to a butterfly + GFP trace.

    Parameters
    ----------
    data : mne.Evoked | np.ndarray
        Preprocessed ``mne.Evoked`` or 2-D ``(n_channels, n_times)`` array (with ``info``,
        ``times``, and ``unit``).
    times : sequence of float | float | 'peaks' | None, optional
        Latencies in seconds for the scalp topomaps. When ``None`` or ``'peaks'``,
        up to ``n_peaks`` GFP peaks are auto-detected.
    info : mne.Info | None, optional
        Sensor info required when ``data`` is a NumPy array.
    picks : str | sequence of str | None, optional
        Optional channel selection.
    unit : str | None, optional
        Voltage unit for array inputs (``'V'``, ``'mV'``, ``'uV'``).
    n_peaks : int, default 3
        Maximum number of auto-detected GFP peaks when ``times`` is None.
    min_peak_distance_s : float, default 0.05
        Minimum separation in seconds between auto-detected GFP peaks.
    show_gfp : bool, default True
        Overlay the Global Field Power (GFP) envelope on the butterfly trace.
    vlim : tuple[float, float] | None, optional
        Shared symmetric color limits ``(vmin, vmax)`` in µV across all topomaps.
    cmap : str | None, optional
        Diverging colormap name (defaults to active style or ``'RdBu_r'``).
    polarity : {'positive_up', 'negative_up'} | None, optional
        ERP y-axis polarity (defaults to active style ``'positive_up'``).
    sensors : bool | str | None, optional
        Whether to draw sensor markers on the topomaps (defaults to active style).
    title : str | None, optional
        Optional overall title for the joint panel.
    subfig : matplotlib.figure.SubFigure | None, optional
        Optional ``SubFigure`` container (e.g. from ``bp.mosaic(..., subfigure_keys=...)``).
    figsize : tuple[float, float] | None, optional
        Figure size ``(width_in, height_in)`` when creating a standalone Figure.
    style : str | Style | None, optional
        Optional style preset override.
    topomap_args : dict | None, optional
        Extra keyword arguments forwarded to :func:`brainplot._render.topomap.draw_topomap`.

    Returns
    -------
    matplotlib.figure.Figure
        The root Matplotlib Figure containing the topomap row, calibrated colorbar,
        callout leader lines, and butterfly + GFP panel.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure, SubFigure
    from matplotlib.patches import ConnectionPatch

    active = resolve_style(style)
    # Extract array inputs cleanly; handle explicit times for Evoked vs array
    is_array = not (type(data).__module__ or "").startswith("mne.")
    if is_array:
        arr_times = times if times is not None and not isinstance(times, str) else None
        ch_data, t_s, ev_info = _extract_joint_inputs(data, times=arr_times, info=info, picks=picks, unit=unit)
        peak_times = _detect_gfp_peaks(ch_data, t_s, n_peaks=n_peaks, min_peak_distance_s=min_peak_distance_s)
    else:
        ch_data, t_s, ev_info = _extract_joint_inputs(data, picks=picks, unit=unit)
        if times is None or (isinstance(times, str) and times.strip().lower() == "peaks"):
            peak_times = _detect_gfp_peaks(ch_data, t_s, n_peaks=n_peaks, min_peak_distance_s=min_peak_distance_s)
        else:
            raw_t = (
                [float(times)]
                if isinstance(times, (int, float, np.integer, np.floating))
                else [float(x) for x in times]
            )
            if not raw_t:
                raise ValueError("times must contain at least one latency in seconds.")
            for tv in raw_t:
                if not np.isfinite(tv) or tv < float(t_s[0]) - 1e-9 or tv > float(t_s[-1]) + 1e-9:
                    raise ValueError(
                        f"Requested latency {tv!r} s falls outside data range [{t_s[0]:g}, {t_s[-1]:g}] s."
                    )
            peak_times = raw_t

    n_maps = len(peak_times)
    is_dark = active.ppt_theme == "dark"
    is_transparent = bool(active.ppt_transparent)

    bf_h_mm = LAYOUT_TOKENS.ts_panel_h_mm  # 42.0 mm exact plot height
    topo_d_mm = bf_h_mm * LAYOUT_TOKENS.topo_to_wave_ratio
    gap_v_mm = max(7.0, LAYOUT_TOKENS.combo_gap_v_mm + 3.0)  # room for latency titles, legend & leader lines
    top_m_mm = 11.0 if title else 7.0
    bot_m_mm = 10.0
    left_m_mm = 13.0
    right_m_mm = 11.0
    if subfig is not None:
        if not isinstance(subfig, SubFigure):
            raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
        container = subfig
        root = _root_figure(subfig)
        use_manual_mm = False
    else:
        content_w_mm = max(
            LAYOUT_TOKENS.ts_panel_w_mm + left_m_mm + right_m_mm,
            n_maps * (topo_d_mm + 4.0) + left_m_mm + right_m_mm,
        )
        default_w_mm = snap_width_mm(content_w_mm)
        default_h_mm = top_m_mm + topo_d_mm + gap_v_mm + bf_h_mm + bot_m_mm
        fig = Figure(
            figsize=figsize or (default_w_mm * MM, default_h_mm * MM),
            dpi=300,
            facecolor=active.facecolor,
        )
        FigureCanvasAgg(fig)
        container = fig
        root = fig
        use_manual_mm = True

    if is_dark:
        container._brainplot_ppt_dark_slide = True
        root._brainplot_ppt_dark_slide = True
    if is_transparent:
        container.patch.set_facecolor("none")
        container.patch.set_alpha(0.0)
        if root is container:
            root.patch.set_facecolor("none")
            root.patch.set_alpha(0.0)
    elif hasattr(container, "patch"):
        container.patch.set_facecolor(active.facecolor)

    if use_manual_mm:
        fw_mm, fh_mm = fig.get_size_inches() * 25.4
        bf_w_mm = fw_mm - left_m_mm - right_m_mm - 5.0
        exact_bf_h = bf_h_mm
        exact_topo_d = exact_bf_h * LAYOUT_TOKENS.topo_to_wave_ratio
        if top_m_mm + exact_topo_d + gap_v_mm + exact_bf_h + bot_m_mm > fh_mm:
            avail_h = fh_mm - top_m_mm - gap_v_mm - bot_m_mm
            exact_bf_h = avail_h / (1 + LAYOUT_TOKENS.topo_to_wave_ratio)
            exact_topo_d = exact_bf_h * LAYOUT_TOKENS.topo_to_wave_ratio
        bf_y_mm = bot_m_mm
        topo_y_mm = bf_y_mm + exact_bf_h + gap_v_mm
        bf_rect = [left_m_mm / fw_mm, bf_y_mm / fh_mm, bf_w_mm / fw_mm, exact_bf_h / fh_mm]
        if n_maps == 1:
            topo_xs = [left_m_mm + 0.5 * (bf_w_mm - exact_topo_d)]
        else:
            # Spread maps comfortably inside butterfly width
            margin_t = min(6.0, 0.10 * bf_w_mm)
            span_t = bf_w_mm - 2 * margin_t - exact_topo_d
            topo_xs = [left_m_mm + margin_t + i * (span_t / (n_maps - 1)) for i in range(n_maps)]
        topo_rects = [[tx / fw_mm, topo_y_mm / fh_mm, exact_topo_d / fw_mm, exact_topo_d / fh_mm] for tx in topo_xs]
        cbar_h_mm = exact_topo_d * 0.78
        cbar_y_mm = topo_y_mm + 0.5 * (exact_topo_d - cbar_h_mm)
        cax_rect = [
            (left_m_mm + bf_w_mm + LAYOUT_TOKENS.cbar_gap_mm) / fw_mm,
            cbar_y_mm / fh_mm,
            2.4 / fw_mm,
            cbar_h_mm / fh_mm,
        ]
        gs = None
    else:
        gs_kw: dict[str, Any] = {
            "height_ratios": [topo_d_mm, bf_h_mm],
            "width_ratios": [1.0] * n_maps + [0.06],
            "hspace": 0.42,
            "wspace": 0.22,
        }
        gs = container.add_gridspec(2, n_maps + 1, **gs_kw)

    # Extract scalp maps at each peak latency
    map_vecs = []
    for tv in peak_times:
        idx = int(np.argmin(np.abs(t_s - tv)))
        map_vecs.append(ch_data[:, idx])

    if vlim is None:
        peak_abs = float(max(np.max(np.abs(v)) for v in map_vecs))
        vmax = peak_abs if peak_abs > 0 else 1.0
        resolved_vlim = (-vmax, vmax)
    else:
        resolved_vlim = (float(vlim[0]), float(vlim[1]))

    cmap_name = cmap or active.cmap or ERP_CMAP
    use_sensors = active.topomap_sensors if sensors is None else sensors
    sphere = common_sphere(ev_info)
    topo_kw: dict[str, Any] = {
        **TOPO,
        "sphere": sphere,
        "cmap": cmap_name,
        "vlim": resolved_vlim,
        "sensors": use_sensors,
    }
    if topomap_args:
        topo_kw.update(topomap_args)

    topo_axes = []
    last_im = None
    for i, (tv, vec) in enumerate(zip(peak_times, map_vecs)):
        ax_t = container.add_axes(topo_rects[i]) if use_manual_mm else container.add_subplot(gs[0, i])
        if is_transparent:
            ax_t.patch.set_facecolor("none")
            ax_t.patch.set_alpha(0.0)
        else:
            ax_t.patch.set_facecolor(active.facecolor)
        im, _ = draw_topomap(vec, ev_info, axes=ax_t, show=False, **topo_kw)
        last_im = im
        ax_t.set_title(
            f"{int(round(tv * 1000.0))} ms",
            fontproperties=house_font(active.title_size),
            color=active.ink,
            pad=3.0,
        )
        topo_axes.append(ax_t)

    # Calibrated shared colorbar
    cax = container.add_axes(cax_rect) if use_manual_mm else container.add_subplot(gs[0, n_maps])
    if is_transparent:
        cax.patch.set_facecolor("none")
        cax.patch.set_alpha(0.0)
    cb = root.colorbar(last_im, cax=cax)
    style_colorbar(cb, vlim=resolved_vlim, label="µV")
    cb.ax.tick_params(colors=active.muted, labelcolor=active.muted)
    cb.set_label("µV", fontproperties=house_font(active.tick_size), color=active.ink)

    # Bottom row: multi-channel butterfly + GFP envelope
    ax_bf = container.add_axes(bf_rect) if use_manual_mm else container.add_subplot(gs[1, :n_maps])
    ax_fc = "none" if is_transparent else (active.axes_facecolor or active.facecolor)
    ax_bf.patch.set_facecolor(ax_fc)
    if is_transparent:
        ax_bf.patch.set_alpha(0.0)

    for ch_idx in range(ch_data.shape[0]):
        ax_bf.plot(
            t_s,
            ch_data[ch_idx],
            color=active.butterfly_color,
            lw=0.55,
            alpha=0.5,
            label="_nolegend_",
            zorder=2,
        )

    gfp = np.std(ch_data, axis=0, ddof=0)
    if show_gfp:
        gfp_color = active.ink
        ax_bf.plot(
            t_s,
            gfp,
            color=gfp_color,
            lw=max(1.3, active.linewidth),
            label="GFP",
            zorder=4,
        )

    ax_bf.axvline(0.0, color=active.zero_v_color, lw=active.zero_v_lw, ls="--", zorder=1)
    ax_bf.axhline(0.0, color=active.zero_h_color, lw=active.zero_h_lw, zorder=1)

    for tv in peak_times:
        ax_bf.axvline(tv, color="#9AA4AF", lw=0.5, zorder=3)

    use_pol = polarity or active.polarity
    y_min = float(np.min(ch_data))
    y_max = float(max(np.max(ch_data), np.max(gfp) if show_gfp else np.max(ch_data)))
    pad = max(0.12 * (y_max - y_min), 0.5)
    ax_bf.set_ylim(y_min - pad, y_max + pad)
    if use_pol == "negative_up":
        ax_bf.invert_yaxis()

    ax_bf.set_xlim(float(t_s[0]), float(t_s[-1]))
    apply_style(ax_bf, active)
    time_axis(ax_bf, t_s, "ms", style=active)
    ax_bf.set_ylabel("Amplitude (µV)", fontproperties=house_font(active.font_size), color=active.ink)
    set_tick_fonts(ax_bf)

    if show_gfp:
        ax_bf.annotate(
            "GFP",
            (t_s[-1], gfp[-1]),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontproperties=house_font(active.tick_size),
            fontweight="bold",
            color=gfp_color,
            annotation_clip=False,
        )

    # Callout leader lines connecting each topomap bottom-center to the latency marker top on the butterfly axis
    y_callout = ax_bf.get_ylim()[1]
    for ax_t, tv in zip(topo_axes, peak_times):
        con = ConnectionPatch(
            xyA=(0.5, 0.0),
            coordsA=ax_t.transAxes,
            xyB=(tv, y_callout),
            coordsB=ax_bf.transData,
            axesA=ax_t,
            axesB=ax_bf,
            color="#9AA4AF",
            lw=0.5,
            zorder=5,
        )
        root.add_artist(con)

    if title:
        if isinstance(container, SubFigure):
            container.suptitle(title, fontproperties=house_font(active.title_size + 1.0), color=active.ink)
        else:
            container.suptitle(title, fontproperties=house_font(active.title_size + 1.0), color=active.ink, y=0.97)

    container._brainplot_joint_times = list(peak_times)
    container._brainplot_topomap_axes = list(topo_axes)
    container._brainplot_butterfly_ax = ax_bf
    root._brainplot_joint_times = list(peak_times)
    return root
