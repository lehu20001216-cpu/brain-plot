"""In-memory butterfly and GFP plots, shared with the legacy time panels."""

import re

import numpy as np

from .._inputs import scale_eeg, seconds
from .._house import (
    BUTTERFLY_GFP,
    BUTTERFLY_TRACE,
    BUTTERFLY_TRACE_LEGACY,
    GFP_TRACE,
    GFP_TRACE_LEGACY,
    LANCET,
    MICROSTATE_TRACE,
    resolve_butterfly_colors,
)
from .._parts import tag
from ._axes import apply_style, check_time_unit, house_font, new_ax, time_axis, zero_lines
from .waveform import _array_channels, _pick_instance
from .._slide_helpers import STATE_COLOURS as STATE_COLOURS


def draw_butterfly(ax, x, amplitude, *, use_collection=None, **kwargs):
    """Render channel traces from channel × time values, with caller styling.

    For high-density montages (e.g., 16+ channels via ``plot_butterfly`` or >32
    channels directly), renders background traces as a single
    :class:`matplotlib.collections.LineCollection` (auto-rasterizing very dense
    trace clouds in vector exports while keeping axes, GFP, and text vector).
    """
    arr = np.asarray(amplitude, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    n_ch = arr.shape[0] if arr.ndim == 2 else 1
    n_t = arr.shape[-1] if arr.ndim >= 1 else 0
    has_marker = kwargs.get("marker") not in (None, "", "None", "none")
    should_collect = (not has_marker) and (
        bool(use_collection) if use_collection is not None else (arr.ndim == 2 and n_ch > 32)
    )
    if should_collect and arr.ndim == 2 and n_ch > 0 and n_t > 0:
        from matplotlib.collections import LineCollection

        lc_kw = dict(kwargs)
        color = lc_kw.pop("color", lc_kw.pop("c", None))
        lw = lc_kw.pop("lw", lc_kw.pop("linewidth", None))
        ls = lc_kw.pop("ls", lc_kw.pop("linestyle", None))
        if color is not None and "colors" not in lc_kw:
            lc_kw["colors"] = color
        if lw is not None and "linewidths" not in lc_kw:
            lc_kw["linewidths"] = lw
        if ls is not None and "linestyles" not in lc_kw:
            lc_kw["linestyles"] = ls
        if "rasterized" not in lc_kw and n_ch * n_t >= 16_000:
            lc_kw["rasterized"] = True
        segs = np.empty((n_ch, n_t, 2), dtype=float)
        segs[:, :, 0] = x_arr
        segs[:, :, 1] = arr
        lc = LineCollection(segs, **lc_kw)
        tag("line", ax.add_collection(lc, autolim=True))
        ax.autoscale_view()
        return lc
    lines = ax.plot(x_arr, arr.T, **kwargs)
    tag("line", *lines)
    return lines


def default_state_order(labels):
    """State order used for colours when none is given: S1, S2, ... so colours match the template maps.

    Numbered labels include missing numbers, so S5 keeps its colour even when S3 never occurs.
    """
    present = list(dict.fromkeys(s for s in labels if s is not None))
    parsed = [re.fullmatch(r"([^\d]*)([1-9]\d?)", s) if isinstance(s, str) else None for s in present]
    if present and all(parsed) and len({m[1] for m in parsed}) == 1:
        return [f"{parsed[0][1]}{i}" for i in range(1, max(int(m[2]) for m in parsed) + 1)]
    return present


def draw_gfp(ax, x, gfp, **kwargs):
    """Render a prepared GFP trace, with caller styling."""
    return ax.plot(x, gfp, **kwargs)


def _amplitudes(data, times, info, picks, unit, reduce, *, allow_trace):
    from mne import BaseEpochs, Evoked

    if isinstance(data, (Evoked, BaseEpochs)):
        if times is not None or info is not None or unit is not None:
            raise ValueError(
                "MNE objects provide times, info and amplitude in volts; times 单位为秒 (times are in seconds)"
            )
        if isinstance(data, BaseEpochs):
            if reduce != "mean":
                raise ValueError("Epochs require reduce='mean' to average epochs before drawing")
            selected = _pick_instance(data, picks)
            selected = selected.average(picks=selected.ch_names)
        else:
            if reduce is not None:
                raise ValueError("reduce is only meaningful for Epochs")
            selected = _pick_instance(data, picks)
        values, times, unit = selected.data, selected.times, "V"
    else:
        if reduce is not None:
            raise ValueError("reduce is only meaningful for Epochs")
        if np.iscomplexobj(data):
            raise ValueError("EEG amplitudes must be real")
        values = np.asarray(data, dtype=float)
        if values.ndim == 1 and allow_trace:
            if info is not None or picks is not None:
                raise ValueError("info and picks apply to channel data, not a precomputed one-dimensional GFP")
        elif values.ndim == 2 and values.shape[0]:
            indices, _ = _array_channels(info, values.shape[0], picks)
            values = values[indices]
        else:
            dimensionality = "one-dimensional GFP or channel × time" if allow_trace else "channel × time"
            raise ValueError(f"data must be {dimensionality}")
    if not np.isfinite(values).all():
        raise ValueError("EEG amplitudes must be finite")
    return seconds(times, size=values.shape[-1]), np.asarray(values, dtype=float) * scale_eeg(unit)


def plot_butterfly(
    data,
    *,
    times=None,
    info=None,
    picks=None,
    unit=None,
    reduce=None,
    show_gfp=False,
    time_unit="ms",
    ax=None,
    style=None,
):
    """Draw individual EEG channel traces on one Axes.

    Parameters
    ----------
    data : mne.Evoked, mne.BaseEpochs or array-like, shape (n_channels, n_times)
        Channel amplitudes. Evoked/Epochs use their own times, info and volts.
    times : array-like, optional
        Strictly increasing array time axis. Times are in seconds (times 单位为秒).
        Required for arrays.
    info : mne.Info, optional
        Metadata corresponding to array rows. Required when using picks.
    picks : str, int or sequence, optional
        EEG channels by name/index, or 'eeg'. Mixed-channel data need explicit picks.
    unit : {'V', 'mV', 'µV'}, optional
        Array amplitude units, required for arrays. Values are displayed in µV.
    reduce : {"mean", None}, optional
        Required for Epochs: average epochs equally before drawing channel traces.
    show_gfp : bool, optional
        If True, overlay the population standard deviation across selected
        channels at each time point. The default is False.
    time_unit : {"ms", "s"}, optional
        Display milliseconds (default) or seconds; input and plotted
        coordinates remain in seconds.
    ax : matplotlib.axes.Axes, optional
        Target axes. Other axes and the figure's canvas are unchanged.
    style : str or Style, optional
        brainplot style preset or resolved style.

    Returns
    -------
    matplotlib.axes.Axes
        The filled or newly created axes.

    Examples
    --------
    >>> import brainplot as bp
    >>> ax = bp.plot_butterfly([[0, 2, 0], [0, -1, 0]],
    ...                        times=[-0.1, 0, 0.1], unit="uV", show_gfp=True)
    """
    check_time_unit(time_unit)
    t, amplitude = _amplitudes(data, times, info, picks, unit, reduce, allow_trace=False)
    ax = new_ax(ax, mode="butterfly", style=style)
    active = apply_style(ax, style, mode="microstate")
    is_legacy = active.name == "legacy"
    house = active.name in ("brain-paper", "nature", "cell", "legacy")
    trace_col, gfp_col = resolve_butterfly_colors(active)
    if is_legacy:
        draw_butterfly(ax, t, amplitude, color=trace_col, **BUTTERFLY_TRACE_LEGACY)
        if show_gfp:
            draw_gfp(ax, t, amplitude.std(axis=0), color=gfp_col, **BUTTERFLY_GFP)
        amp = float(np.abs(amplitude).max()) * 1.08
        if amp:
            ax.set_ylim(-amp, amp)
    else:
        draw_butterfly(
            ax,
            t,
            amplitude,
            use_collection=(amplitude.shape[0] >= 16),
            color=trace_col,
            alpha=BUTTERFLY_TRACE["alpha"],
            lw=BUTTERFLY_TRACE["lw"] if house else active.linewidth * 0.5,
            zorder=BUTTERFLY_TRACE["zorder"],
        )
        if show_gfp:
            gfp = amplitude.std(axis=0)
            trace = draw_gfp(
                ax,
                t,
                gfp,
                color=gfp_col,
                lw=BUTTERFLY_GFP["lw"] if house else active.linewidth,
                zorder=BUTTERFLY_GFP["zorder"],
            )
            tag("gfp", *trace)
            name = ax.annotate(
                "GFP",
                (t[-1], gfp[-1]),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontproperties=house_font(active.tick_size, legacy=is_legacy),
                fontweight="bold",
                color=gfp_col,
                annotation_clip=False,
            )
            tag("name", name)
        lo, hi = min(0.0, float(amplitude.min())), max(0.0, float(amplitude.max()))
        if hi > lo:
            ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    time_axis(ax, t, time_unit, mode="microstate", legacy=is_legacy, style=active)
    if not is_legacy:
        if t[0] < 0 < t[-1]:
            zero_lines(ax, active, v=0)
        ax.tick_params(axis="both", which="major", pad=3.0)
    ax.set_ylabel(
        "Amplitude (µV)",
        fontproperties=house_font(active.font_size, legacy=is_legacy),
        color=active.ink,
        labelpad=1 if is_legacy else 3,
    )
    return ax


def plot_gfp(
    data,
    *,
    times=None,
    info=None,
    picks=None,
    unit=None,
    reduce=None,
    labels=None,
    state_order=None,
    state_colors=None,
    fill_alpha=0.4,
    show_butterfly=False,
    butterfly_color=None,
    butterfly_alpha=0.42,
    butterfly_lw=0.28,
    show_dividers=False,
    accessible=None,
    grayscale=False,
    hatch=None,
    time_unit="ms",
    ylim=None,
    gev=None,
    compose=False,
    ax=None,
    style=None,
):
    """Draw EEG global field power (GFP), optionally colored by state.

    Parameters
    ----------
    data : mne.Evoked, mne.BaseEpochs or array-like
        Channel × time EEG amplitudes, or precomputed 1-D GFP. For channel
        data GFP is the population standard deviation across EEG channels
        at each time point (ddof=0). Supply at least two channels.
    times : array-like, optional
        Required strictly increasing vector for arrays. MNE objects supply
        their own time grid. Times are in seconds (times 单位为秒).
    info : mne.Info, optional
        Metadata matching the channel rows for arrays, required with picks.
    picks : str, int or sequence, optional
        EEG channels by name/index or 'eeg'; mixed data need explicit picks.
    unit : {'V', 'mV', 'µV'}, optional
        Array amplitude units, required for arrays. Values are displayed in µV.
    reduce : {"mean", None}, optional
        Required for Epochs: average epochs before computing GFP.
    labels : array-like, optional
        One precomputed state per sample; None entries are not filled. No
        labels are fitted, reordered by amplitude, or smoothed.
    gev : float, optional
        Global explained variance of the states, 0 to 1, written in the upper right corner.
    time_unit : {"ms", "s"}, optional
        Display milliseconds (default) or seconds; input and plotted
        coordinates remain in seconds.
    ax : matplotlib.axes.Axes, optional
        Target axes, unchanged except for the plotted artists and its style.
    style : str or Style, optional
        brainplot style preset or resolved style.

    Returns
    -------
    matplotlib.axes.Axes
        The filled or newly created axes.

    Examples
    --------
    >>> import brainplot as bp
    >>> ax = bp.plot_gfp([[0, 2, 0], [0, -2, 0]],
    ...                  times=[-0.1, 0, 0.1], unit="uV")
    """
    check_time_unit(time_unit)
    t, amplitude = _amplitudes(data, times, info, picks, unit, reduce, allow_trace=True)
    if amplitude.ndim == 2 and amplitude.shape[0] < 2:
        raise ValueError("GFP requires at least two EEG channels or a precomputed 1-D trace")
    gfp = amplitude.std(axis=0) if amplitude.ndim == 2 else amplitude
    if np.any(gfp < 0):
        raise ValueError("precomputed GFP values must be non-negative")
    resolved_order = []
    if labels is not None:
        labels = np.asarray(labels, dtype=object)
        if labels.shape != gfp.shape:
            raise ValueError("labels must have one state per sample; times 单位为秒 (times are in seconds)")
        if state_order is not None:
            resolved_order = list(state_order)
        else:
            resolved_order = default_state_order(labels)

    from .._style import _PRESETS, _current_overrides
    from .._tokens import HOUSE_COLORS, MICROSTATE_HATCHES, OKABE_ITO_PRINT

    ax = new_ax(ax, mode="gfp", style=style)
    active = apply_style(ax, style, mode="microstate")
    preset = _PRESETS.get(active.name)
    is_legacy = active.name == "legacy"
    default_ms = tuple(STATE_COLOURS)  # both styles: one state, one colour, as in templates and ribbons
    palette = (
        tuple(state_colors)
        if state_colors is not None
        else (default_ms if active.colors in (tuple(LANCET), OKABE_ITO_PRINT, HOUSE_COLORS) else active.colors)
    )
    house = active.name in ("brain-paper", "nature", "cell", "legacy")
    has_text_override = "text_color" in _current_overrides.get() or (preset is not None and active.ink != preset.ink)
    use_active_ink = active.ppt_theme == "dark" or active.mode == "fidelity" or has_text_override
    gfp_color = active.ink if (use_active_ink or not house) else MICROSTATE_TRACE
    gfp_kw = GFP_TRACE_LEGACY if is_legacy else GFP_TRACE
    use_hatch = (
        bool(hatch)
        if hatch is not None
        else (bool(accessible) if accessible is not None else (bool(grayscale) or active.accessible))
    )
    for i, state in enumerate(resolved_order):
        if use_hatch:
            fill_kw = dict(
                facecolor=palette[i % len(palette)],
                edgecolor="#FFFFFF",
                lw=0.3,
                alpha=fill_alpha,
                hatch=MICROSTATE_HATCHES[i % len(MICROSTATE_HATCHES)],
                zorder=1.5 if show_butterfly else 2,
                label=str(state),
            )
        else:
            fill_kw = dict(
                color=palette[i % len(palette)],
                lw=0,
                alpha=fill_alpha,
                zorder=1.5 if show_butterfly else 2,
                label=str(state),
            )
        tag("state", fill_state(ax, t, gfp, labels == state, **fill_kw), item=i)
    if show_butterfly and amplitude.ndim == 2:
        draw_butterfly(
            ax,
            t,
            amplitude,
            color=active.ink if butterfly_color is None else butterfly_color,
            alpha=butterfly_alpha,
            lw=butterfly_lw,
            zorder=2,
        )
    trace = draw_gfp(
        ax,
        t,
        gfp,
        color=gfp_color,
        lw=gfp_kw["lw"] if house else active.linewidth,
        zorder=3 if show_butterfly else gfp_kw["zorder"],
    )
    tag("gfp" if show_butterfly else "line", *trace)
    if show_dividers and labels is not None and len(t) > 1:
        dt = float(t[1] - t[0])
        change_idx = np.flatnonzero(labels[1:] != labels[:-1]) + 1
        for ci in change_idx:
            tag("divider", ax.axvline(float(t[ci] - 0.5 * dt), color="#5A626D", lw=0.45, ls=":", zorder=1))
    if ylim is not None:
        ax.set_ylim(float(ylim[0]), float(ylim[1]))
    elif show_butterfly and amplitude.ndim == 2:
        amp = float(np.abs(amplitude).max()) * 1.08
        if amp:
            ax.set_ylim(-amp, amp)
    else:
        gmax = float(gfp.max()) * (1.10 if is_legacy else 1.05)
        if gmax:
            ax.set_ylim(0, gmax)
    time_axis(ax, t, time_unit, mode="microstate", legacy=is_legacy, style=active)
    if not is_legacy:
        if t[0] < 0 < t[-1]:
            zero_lines(ax, active, v=0)
        ax.tick_params(axis="both", which="major", pad=3.0)
    ax.set_ylabel(
        "GFP (µV)",
        fontproperties=house_font(active.font_size, legacy=is_legacy),
        color=active.ink,
        labelpad=1 if is_legacy else 3,
    )
    if gev is not None:
        look = {"fontproperties": house_font(active.tick_size, legacy=is_legacy), "color": active.ink}
        tag("stat_text", ax.text(1.0, 0.99, f"GEV {gev:.2f}", transform=ax.transAxes, ha="right", va="top", **look))
    return ax


def fill_state(ax, t, gfp, mask, **kwargs):
    """Duplicate shared edges so even singleton states retain their time cell."""
    edges = np.r_[t[0], (t[:-1] + t[1:]) / 2, t[-1]]
    xx = np.column_stack((edges[:-1], t, edges[1:])).ravel()
    return ax.fill_between(xx, 0, np.interp(xx, t, gfp), where=np.repeat(mask, 3), **kwargs)
