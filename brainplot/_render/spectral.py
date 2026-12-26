"""Axes-local spectral and cluster renderers shared by both plotting interfaces."""

from collections.abc import Mapping
from functools import partial

import numpy as np
from matplotlib.axes import Axes

from .._design import shown
from .._guides import peak_limit
from .._slide_helpers import shared_vmax, without_bads
from .._inputs import measurement_mask, seconds, uniform_centers
from .._auto import say
from .._house import CLUSTER_CMAP, TFR_CMAP, TFR_HZ_TICKS, TFR_SHADING, format_tick_value
from .._masks import orient_channel_time, parse_ci_spec, resolve_mask, validate_combine
from .._parts import note, size_in, tag, with_colors_and_dashes
from .._style import resolve_style
from .._tokens import MAGNITUDE_CMAP
from ._axes import (
    apply_style,
    check_time_unit,
    house_font,
    legend_above,
    new_ax,
    own_colorbar,
    style_colorbar,
    time_axis,
)
from .waveform import note_band


def draw_tfr_mesh(ax, times, freqs, values, **kwargs):
    """Draw a prepared TFR using the caller's exact plotting coordinates and style."""
    if kwargs.get("shading") == "gouraud":
        # Agg leaves vertical seams between Gouraud triangles about a pixel wide: draw the same
        # (linear in time, linear in log frequency) interpolation as fine flat cells instead.
        t, lf, z = np.asarray(times, float), np.log(np.asarray(freqs, float)), np.ma.filled(values, np.nan)
        tt = np.linspace(t[0], t[-1], max(len(t), 600))
        ff = np.linspace(lf[0], lf[-1], max(len(lf), 300))
        z = np.stack([np.interp(tt, t, row) for row in z])
        z = np.stack([np.interp(ff, lf, col) for col in z.T], axis=1)
        times, freqs, values, kwargs = tt, np.exp(ff), z, {**kwargs, "shading": "nearest"}
    return ax.pcolormesh(times, freqs, values, **kwargs)


def draw_stepped_mask_outline(ax, sig_mask, times, *, color="black", lw=0.6):
    """Draw orthogonal stepped boundary segments along grid cell edges (no diagonal contour cuts)."""
    n_rows, n_cols = sig_mask.shape
    dt = float(times[1] - times[0]) if len(times) > 1 else 1.0
    x_edges = np.concatenate([[times[0] - dt / 2], times[:-1] + dt / 2, [times[-1] + dt / 2]])
    y_edges = np.arange(n_rows + 1, dtype=float) - 0.5
    _draw_edges(ax, sig_mask, x_edges, y_edges, color=color, lw=lw)


def draw_tfr_mask_outline(ax, sig_mask, times, freqs, *, color="black", lw=0.8):
    """Draw orthogonal stepped significance mask outlines aligned to TFR (freqs x times) cells."""
    sig = np.asarray(sig_mask, dtype=bool)
    if not sig.any():
        return
    times_arr = np.asarray(times, dtype=float)
    freqs_arr = np.asarray(freqs, dtype=float)
    if len(times_arr) > 1:
        x_mid = 0.5 * (times_arr[:-1] + times_arr[1:])
        x_edges = np.concatenate([[times_arr[0]], x_mid, [times_arr[-1]]])
    else:
        x_edges = np.array([times_arr[0] - 0.5, times_arr[0] + 0.5])
    if len(freqs_arr) > 1:
        if (freqs_arr > 0).all():
            y_mid = np.sqrt(freqs_arr[:-1] * freqs_arr[1:])
        else:
            y_mid = 0.5 * (freqs_arr[:-1] + freqs_arr[1:])
        y_edges = np.concatenate([[freqs_arr[0]], y_mid, [freqs_arr[-1]]])
    else:
        y_edges = np.array([freqs_arr[0] * 0.95, freqs_arr[0] * 1.05])
    _draw_edges(ax, sig, x_edges, y_edges, color=color, lw=lw)


def _draw_edges(ax, sig_mask, x_edges, y_edges, *, color="black", lw=0.6):

    color, lw = ("#1A1D22" if color == "black" else color), 0.7 * lw
    segs_x, segs_y = [], []
    # Horizontal edges (between rows)
    pad_r = np.pad(sig_mask, ((1, 1), (0, 0)), mode="constant", constant_values=False)
    h_diff = pad_r[1:, :] != pad_r[:-1, :]
    for ri, ci in np.argwhere(h_diff):
        segs_x.append([x_edges[ci], x_edges[ci + 1], np.nan])
        segs_y.append([y_edges[ri], y_edges[ri], np.nan])
    # Vertical edges (between columns)
    pad_c = np.pad(sig_mask, ((0, 0), (1, 1)), mode="constant", constant_values=False)
    v_diff = pad_c[:, 1:] != pad_c[:, :-1]
    for ri, ci in np.argwhere(v_diff):
        segs_x.append([x_edges[ci], x_edges[ci], np.nan])
        segs_y.append([y_edges[ri], y_edges[ri + 1], np.nan])
    if segs_x:
        xs, ys = np.concatenate(segs_x), np.concatenate(segs_y)
        tag("significance", *ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="projecting", zorder=4))


def draw_cluster_raster(ax, values, sig_mask, display, times, cmap, vmin, vmax):
    """Render the prepared raster; axis units and decoration belong to the caller."""
    n_rows = values.shape[0]
    dt = float(times[1] - times[0]) if len(times) > 1 else 1.0
    extent = [times[0] - dt / 2, times[-1] + dt / 2, n_rows - 0.5, -0.5]
    image = np.ma.masked_where(~sig_mask, values) if display == "masked" else values
    im = ax.imshow(
        image,
        aspect="auto",
        origin="upper",
        extent=extent,
        interpolation="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        rasterized=True,
    )
    if sig_mask.any() and not sig_mask.all():
        draw_stepped_mask_outline(ax, sig_mask, times, color="black", lw=0.6)
    return im


def _real_matrix(values, name):
    raw = np.ma.asarray(values)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real, not complex coefficients")
    mat = np.ma.asarray(raw, dtype=float).filled(np.nan)
    if mat.ndim != 2 or not all(mat.shape) or not np.isfinite(mat).any() or np.isinf(mat).any():
        raise ValueError(f"{name} must be a non-empty 2-D real array with finite values (NaN bins allowed)")
    return mat


def _limits(vlim):
    if vlim is None:
        return None, None
    try:
        low, high = map(float, vlim)
    except (ValueError, TypeError) as exc:
        raise ValueError("vlim must be None or a pair of finite increasing color limits") from exc
    if not np.isfinite([low, high]).all() or low >= high:
        raise ValueError("vlim must be None or a pair of finite increasing color limits")
    return low, high


def _validate_colorbar(ax, cax):
    if cax is not None and (not isinstance(cax, Axes) or cax is ax or cax.figure is not ax.figure):
        raise ValueError("cax must be a separate Matplotlib Axes in the same figure as ax")


def _good_channels(data, picks):
    """The channels to show: a bad one stays only if ``picks`` names it."""
    if picks is not None:
        return data.copy().pick(picks, exclude="bads")
    good = [ch for ch in data.ch_names if ch not in data.info["bads"]]
    if not good:
        raise ValueError("Every channel is marked bad in info['bads'].")
    return data if len(good) == len(data.ch_names) else data.copy().pick(good)


def _tfr_values(data, times, freqs, picks, combine):
    validate_combine(combine)
    # Don't import MNE just to draw an ordinary array.
    if not (hasattr(data, "times") and hasattr(data, "freqs") and hasattr(data, "info")):
        if picks is not None or combine is not None:
            raise ValueError("picks and combine apply only to MNE TFR objects; pass a prepared 2-D array")
        if times is None or freqs is None:
            raise ValueError("array input requires times (in seconds) and freqs (in Hz)")
        return _real_matrix(data, "data"), times, freqs

    from mne.time_frequency import AverageTFR, EpochsTFR

    if not isinstance(data, (AverageTFR, EpochsTFR)):
        raise TypeError("data must be an MNE AverageTFR/EpochsTFR or a frequency × time array")
    if times is not None or freqs is not None:
        raise ValueError("MNE TFR objects already supply times (in seconds) and freqs (in Hz)")
    obj = _good_channels(data, picks)
    if len(set(obj.get_channel_types())) > 1:
        raise ValueError("picks must select channels of one physical type before combining TFR data")
    values = np.asarray(obj.data)
    expected_ndim = 4 if isinstance(obj, EpochsTFR) else 3
    if values.ndim != expected_ndim or values.shape[-2:] != (len(obj.freqs), len(obj.times)):
        raise ValueError("unsupported TFR dimensions; pass prepared 2-D values after reducing tapers/extra axes")
    if np.iscomplexobj(values):
        raise ValueError("TFR input is complex; compute power or ITC explicitly before plotting")
    if not all(values.shape):
        raise ValueError("TFR input must contain at least one observation, channel, frequency and time point")
    if combine is None and isinstance(picks, (list, tuple)) and len(picks) > 1:
        combine = "mean"
        note(f"Channels averaged: {', '.join(obj.ch_names)}.")
    elif combine is None and values.ndim == 4 and values.shape[1] == 1:
        combine = "mean"
        note(f"Mean over {len(values)} trials.")
    elif combine is None and any(n > 1 for n in values.shape[:-2]):
        raise ValueError("select one channel with picks and/or use combine='mean' for channels and epochs")
    mat = values.mean(axis=tuple(range(values.ndim - 2))) if combine == "mean" else values.reshape(values.shape[-2:])
    return _real_matrix(mat, "data"), obj.times, obj.freqs


def _validate_tfr_measure_and_freqs(values, freqs, *, measure, unit):
    if measure not in ("power", "itc"):
        raise ValueError("measure must be 'power' or 'itc'")
    if measure == "itc" and unit not in (None, "fraction"):
        raise ValueError("ITC must be a fraction, not a percent or dB.")
    freqs_arr = np.asarray(freqs, dtype=float)
    if (
        freqs_arr.ndim != 1
        or freqs_arr.shape[0] != values.shape[-2]
        or not np.isfinite(freqs_arr).all()
        or (freqs_arr <= 0).any()
        or (np.diff(freqs_arr) <= 0).any()
    ):
        raise ValueError("freqs must be strictly increasing positive Hz, with one value per data row")
    if measure == "itc" and (np.nanmin(values) < -1e-12 or np.nanmax(values) > 1 + 1e-12):
        raise ValueError("ITC values must be fractions between 0 and 1")
    return freqs_arr


def _resolve_tfr_vlim(values, measure, vlim):
    if vlim is None:
        if measure == "power":
            peak = peak_limit(np.nanmax(np.abs(values)), 1)
            vlim = (-peak, peak)
        else:
            vlim = (0.0, peak_limit(np.nanmax(values), 2))
    return _limits(vlim)


def _resolve_tfr_cmap(measure, cmap, active):
    if cmap is not None:
        return cmap
    return TFR_CMAP["itc"] if measure == "itc" else (active.cmap)


_TFR_BASELINE_LABELS = {
    "logratio": "log10 ratio",
    "percent": "Change (fraction)",
    "zscore": "z",
    "zlogratio": "z",
    "ratio": "Ratio",
    "mean": "Power change",
}


def _tfr_colorbar_label(measure, unit, baseline_mode=None):
    if measure == "itc":
        return "ITC"
    if unit and unit.lower() != "power":
        return f"Power ({unit})"
    if baseline_mode and baseline_mode in _TFR_BASELINE_LABELS:
        return _TFR_BASELINE_LABELS[baseline_mode]
    return "Power"


def _configure_tfr_axes(ax, times, freqs, *, time_unit, active):
    from matplotlib.ticker import NullFormatter, NullLocator

    ax.set_yscale("log")
    if len(freqs) > 1:
        ax.set_ylim(freqs[0], freqs[-1])
    y_ticks = [f for f in TFR_HZ_TICKS if freqs[0] <= f <= freqs[-1]]
    for end in (float(freqs[0]), float(freqs[-1])):  # both ends are named unless a band edge is next to them
        if all(abs(np.log2(end / f)) > 0.3 for f in y_ticks):
            y_ticks.append(end)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(y_ticks, [f"{f:.3g}" for f in y_ticks])
    time_axis(ax, times, time_unit, mode="tfr", style=active)
    ax.set_ylabel(
        "Frequency (Hz)",
        fontproperties=house_font(active.font_size),
        color=active.ink,
        labelpad=2,
    )
    if times[0] <= 0 <= times[-1]:
        zero_kw = dict(color=active.tfr_zero_color, lw=active.tfr_zero_lw, ls="--", zorder=2)
        tag("event_line", ax.axvline(0, **zero_kw))


def _real_cube(values, name):
    raw = np.ma.asarray(values)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real, not complex coefficients")
    cube = np.ma.asarray(raw, dtype=float).filled(np.nan)
    if cube.ndim != 3 or not all(cube.shape) or not np.isfinite(cube).any() or np.isinf(cube).any():
        raise ValueError(f"{name} must be a non-empty 3-D (n_channels, n_freqs, n_times) real array with finite values")
    return cube


def _tfr_multichannel_values(data, *, times=None, freqs=None, info=None, picks=None):
    """Extract ``(values_3d, times_s, freqs_hz, picked_info)`` for multi-channel TFR modes."""
    if not (hasattr(data, "times") and hasattr(data, "freqs") and hasattr(data, "info")):
        import mne

        if times is None or freqs is None or info is None:
            raise ValueError(
                "3-D array input for multi-channel TFR plotting requires times (in seconds), freqs (in Hz), and info (mne.Info)."
            )
        if not isinstance(info, mne.Info):
            raise ValueError("info must be an mne.Info with sensor positions.")
        cube = _real_cube(data, "data")
        if cube.shape[0] != len(info["ch_names"]):
            raise ValueError(
                f"Channel dimension ({cube.shape[0]}) must match info channel count ({len(info['ch_names'])})."
            )
        picked_info = info
        if picks is not None:
            pick_list = [picks] if isinstance(picks, (str, int, np.integer)) else list(picks)
            pick_idx = (
                mne.pick_channels(info["ch_names"], include=pick_list)
                if all(isinstance(p, str) for p in pick_list)
                else [int(p) for p in pick_list]
            )
            if not pick_idx:
                raise ValueError("picks selected no channels from info.")
            picked_info = mne.pick_info(info, pick_idx, copy=True)
            cube = cube[pick_idx]
        else:
            kept, picked_info = without_bads(cube.T, info)
            cube = kept.T
        if len(set(picked_info.get_channel_types())) > 1:
            raise ValueError("picks must select channels of one physical type for multi-channel TFR plotting.")
        t_s = seconds(times, size=cube.shape[2])
        return cube, t_s, np.asarray(freqs, dtype=float), picked_info

    from mne.time_frequency import AverageTFR, EpochsTFR

    if not isinstance(data, (AverageTFR, EpochsTFR)):
        raise TypeError("data must be an MNE AverageTFR/EpochsTFR or a 3-D (n_channels, n_freqs, n_times) array")
    if times is not None or freqs is not None or info is not None:
        raise ValueError("MNE TFR objects already supply times, freqs, and info; do not pass them explicitly.")
    obj = _good_channels(data, picks)
    if len(set(obj.get_channel_types())) > 1:
        raise ValueError("picks must select channels of one physical type for multi-channel TFR plotting.")
    raw = np.asarray(obj.data)
    if np.iscomplexobj(raw):
        raise ValueError("TFR input is complex; compute power or ITC explicitly before plotting.")
    expected_ndim = 4 if isinstance(obj, EpochsTFR) else 3
    if raw.ndim != expected_ndim or raw.shape[-2:] != (len(obj.freqs), len(obj.times)):
        raise ValueError("unsupported TFR dimensions; expected (n_channels, n_freqs, n_times) or EpochsTFR.")
    if not all(raw.shape):
        raise ValueError("TFR input must contain at least one channel, frequency, and time point.")
    vals_3d = raw.mean(axis=0) if isinstance(obj, EpochsTFR) else raw
    cube = _real_cube(vals_3d, "data")
    t_s = seconds(obj.times, size=cube.shape[2])
    return cube, t_s, np.asarray(obj.freqs, dtype=float), obj.info


def plot_tfr(
    data,
    *,
    times=None,
    freqs=None,
    picks=None,
    combine=None,
    measure="power",
    unit=None,
    vlim=None,
    cmap=None,
    mask=None,
    alpha=0.05,
    time_unit="ms",
    ax=None,
    cax=None,
    style=None,
):
    """Draw an already computed power or inter-trial coherence map.

    Parameters
    ----------
    data : numpy.ndarray | mne.time_frequency.AverageTFR | mne.time_frequency.EpochsTFR
        Real frequency by time matrix of shape ``(n_freqs, n_times)``, or
        an MNE TFR with channel and optional
        epoch axes. No time-frequency transform, baseline, power conversion,
        ITC computation or logarithm is applied.
    times : array-like of float | None
        Strictly increasing sample times for arrays, in seconds,
        not milliseconds. MNE objects supply their own time grid.
    freqs : array-like of float | None
        Strictly increasing positive frequency bin centers in Hertz for
        arrays. Required with array input, as is ``times``. MNE objects
        supply their own frequencies.
    picks : str | array-like | None
        MNE channel selection. Select one physical channel type at a time.
        Applied to a copy; never changes the input.
    combine : {'mean', None}
        With MNE objects, 'mean' computes an arithmetic mean over selected
        channels and, for EpochsTFR, over epochs. Without an explicit combiner,
        only singleton channel and epoch dimensions may be squeezed.
    measure : {'power', 'itc'}
        Meaning of the plotted values. ITC must already be a fraction in
        [0, 1]; it does not represent phase or complex coefficients.
    unit : str | None
        Label of the supplied power values, e.g. 'dB' for values already
        converted to decibels. ITC is dimensionless (None or 'fraction').
    vlim : (float, float) | None
        Explicit color limits. By default as in the spec renderer: power
        is symmetric and rounded up to 0.1; ITC starts at zero and its
        upper limit is rounded up to 0.01.
    cmap : str | matplotlib.colors.Colormap | None
        Override the scientific colormap; unrelated to the theme palette.
    mask : array-like or MNE cluster result | None
        Optional 2-D ``(n_freqs, n_times)`` boolean mask or MNE cluster test result
        drawn as stepped contours (or 1-D time mask / intervals drawn as a bar).
    alpha : float, default 0.05
        Significance threshold used when ``mask`` is an MNE cluster test result.
    time_unit : {"ms", "s"}, optional
        Display milliseconds (default) or seconds. Input and plotted
        coordinates remain in seconds.
    ax, cax : matplotlib.axes.Axes | None
        If ``ax`` is None, create an axes. Pass ``cax`` only for an
        explicit colorbar in the same Figure. No colorbar is added when
        ``cax`` is omitted.
    style : brainplot.Style | str | None
        Per-call brainplot style or preset. Does not change Matplotlib globals.

    Returns
    -------
    matplotlib.axes.Axes
        The supplied or newly created plotting axes.

    Examples
    --------
    >>> import numpy as np
    >>> import brainplot as bp
    >>> ax = bp.plot_tfr(np.ones((3, 5)), times=np.linspace(-0.2, 0.4, 5),
    ...                  freqs=[4, 8, 12], unit="dB")
    """
    check_time_unit(time_unit)
    mat, times, freqs = _tfr_values(data, times, freqs, picks, combine)
    times = seconds(times, size=mat.shape[1])
    freqs = _validate_tfr_measure_and_freqs(mat, freqs, measure=measure, unit=unit)
    sig = None
    mask_note = None
    if mask is not None:
        sig, mask_note = resolve_mask(mask, expected_shape=mat.shape, times=times, alpha=alpha)
    low, high = _resolve_tfr_vlim(mat, measure, vlim)
    ax = new_ax(ax, mode="tfr", style=style)
    _validate_colorbar(ax, cax)
    active = apply_style(ax, style, mode="tfr")
    use_cmap = _resolve_tfr_cmap(measure, cmap, active)
    artist = draw_tfr_mesh(
        ax,
        times,
        freqs,
        mat,
        shading=TFR_SHADING if min(mat.shape) > 1 else "auto",
        cmap=use_cmap,
        vmin=low,
        vmax=high,
        rasterized=True,
    )
    tag("image", artist)
    _configure_tfr_axes(ax, times, freqs, time_unit=time_unit, active=active)
    if sig is not None and sig.any():
        draw_tfr_mask_outline(ax, sig, times, freqs, color="black", lw=0.8)
    if mask_note is not None:
        note(mask_note)
    if cax is not None:
        label = _tfr_colorbar_label(measure, unit)
        bar = ax.figure.colorbar(artist, cax=cax)
        style_colorbar(bar, vlim=(low, high), label=label)
    return ax


def _normalize_timefreqs(timefreqs, times_s, freqs_hz, mean_tfr):
    """Validate or auto-select time-frequency windows/centers for ``plot_tfr_joint``."""
    t_lo, t_hi = float(times_s[0]), float(times_s[-1])
    f_lo, f_hi = float(freqs_hz[0]), float(freqs_hz[-1])

    if timefreqs is None:
        # Auto-select 2 representative post-stimulus peaks, excluding the outer 5% border in time and frequency.
        post_idx = np.flatnonzero(times_s >= 0.0)
        base_t = post_idx if post_idx.size >= 2 else np.arange(times_s.size)
        pad_t = max(1, int(round(0.05 * base_t.size))) if base_t.size >= 6 else 0
        search_t = base_t[pad_t : base_t.size - pad_t] if pad_t and base_t.size - 2 * pad_t >= 2 else base_t
        pad_f = max(1, int(round(0.05 * freqs_hz.size))) if freqs_hz.size >= 6 else 0
        search_f = (
            np.arange(pad_f, freqs_hz.size - pad_f)
            if pad_f and freqs_hz.size - 2 * pad_f >= 2
            else np.arange(freqs_hz.size)
        )
        sub = np.abs(mean_tfr[np.ix_(search_f, search_t)])
        flat_best = int(np.nanargmax(sub))
        f_b1_rel, t_b1_rel = divmod(flat_best, search_t.size)
        f_b1 = int(search_f[f_b1_rel])
        t_b1 = int(search_t[t_b1_rel])
        # The second is the largest value a quarter of the time or an octave away from it
        apart = np.abs(times_s[search_t] - times_s[t_b1]) >= 0.25 * np.ptp(times_s[search_t])
        octave = np.abs(np.log2(np.maximum(freqs_hz[search_f], 1e-9) / max(freqs_hz[f_b1], 1e-9))) >= 1
        elsewhere = np.where(octave[:, None] | apart[None, :], sub, -np.inf)
        f_rel, t_rel = np.unravel_index(int(np.nanargmax(elsewhere)), sub.shape)
        pts = sorted(
            {(float(times_s[t]), float(freqs_hz[f])) for t, f in ((t_b1, f_b1), (search_t[t_rel], search_f[f_rel]))}
        )
        return [("point", t, t, f, f) for t, f in pts]

    if isinstance(timefreqs, (str, bytes)):
        raise ValueError("timefreqs must be a sequence of (time, freq) or (tmin, tmax, fmin, fmax) tuples.")
    entries = list(timefreqs)
    if not entries:
        raise ValueError("timefreqs must contain at least one (time, freq) or (tmin, tmax, fmin, fmax) entry.")

    parsed = []
    for entry in entries:
        try:
            vals = [float(x) for x in entry]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Each timefreqs entry must be a 2-tuple (time, freq) or 4-tuple (tmin, tmax, fmin, fmax); got {entry!r}."
            ) from exc
        if not np.isfinite(vals).all():
            raise ValueError(f"timefreqs entries must be finite; got {entry!r}.")
        if len(vals) == 2:
            t_c, f_c = vals
            if t_c < t_lo - 1e-9 or t_c > t_hi + 1e-9:
                raise ValueError(f"timefreqs time {t_c:g} s falls outside [{t_lo:g}, {t_hi:g}] s.")
            if f_c < f_lo - 1e-9 or f_c > f_hi + 1e-9:
                raise ValueError(f"timefreqs freq {f_c:g} Hz falls outside [{f_lo:g}, {f_hi:g}] Hz.")
            parsed.append(("point", t_c, t_c, f_c, f_c))
        elif len(vals) == 4:
            tmin, tmax, fmin, fmax = vals
            if tmin >= tmax or fmin >= fmax:
                raise ValueError(f"timefreqs window must satisfy tmin < tmax and fmin < fmax; got {entry!r}.")
            if tmax < t_lo - 1e-9 or tmin > t_hi + 1e-9:
                raise ValueError(f"timefreqs time window [{tmin:g}, {tmax:g}] s falls outside [{t_lo:g}, {t_hi:g}] s.")
            if fmax < f_lo - 1e-9 or fmin > f_hi + 1e-9:
                raise ValueError(
                    f"timefreqs freq window [{fmin:g}, {fmax:g}] Hz falls outside [{f_lo:g}, {f_hi:g}] Hz."
                )
            parsed.append(("window", tmin, tmax, fmin, fmax))
        else:
            raise ValueError(f"Each timefreqs entry must have length 2 or 4; got {len(vals)} ({entry!r}).")
    return parsed


def _tfr_joint_inputs(data, *, times, freqs, info, picks):
    """Extract full-scalp data for topomaps and (optionally picked) data for the TFR plane."""
    if picks is None:
        full_3d, t_s, f_hz, full_info = _tfr_multichannel_values(data, times=times, freqs=freqs, info=info, picks=None)
        return full_3d, full_3d, t_s, f_hz, full_info, None
    plane_3d, t_s, f_hz, plane_info = _tfr_multichannel_values(data, times=times, freqs=freqs, info=info, picks=picks)
    map_picks = None
    if hasattr(data, "get_channel_types"):
        all_types = set(_good_channels(data, None).get_channel_types())
        if len(all_types) > 1:
            map_picks = next(iter(set(plane_info.get_channel_types())))
    full_3d, _, _, full_info = _tfr_multichannel_values(data, times=times, freqs=freqs, info=info, picks=map_picks)
    ch_names = list(plane_info["ch_names"])
    ch_label = ", ".join(ch_names) if len(ch_names) <= 6 else f"{', '.join(ch_names[:4])} (+{len(ch_names) - 4})"
    return full_3d, plane_3d, t_s, f_hz, full_info, ch_label


def plot_tfr_joint(
    data,
    *,
    timefreqs=None,
    times=None,
    freqs=None,
    info=None,
    picks=None,
    measure="power",
    unit=None,
    baseline_mode=None,
    vlim=None,
    cmap=None,
    time_unit="ms",
    sensors=None,
    title=None,
    style=None,
    topomap_args=None,
):
    """Render a TFR spectrogram linked to scalp topomaps at specified ``timefreqs``.

    Parameters
    ----------
    data : AverageTFR | EpochsTFR | np.ndarray | dict
        Multi-channel MNE TFR object (several by name share moments and scales) or real 3-D ``(n_channels, n_freqs, n_times)`` array.
    timefreqs : sequence of (time, freq) or (tmin, tmax, fmin, fmax) | None
        Time-frequency points or windows (in seconds and Hz) for the scalp topomaps.
    """
    from .._house import TOPO, common_sphere
    from ._scalp import _project_scalp_positions
    from .joint import Linked, draw_linked_map, headings, linked_figure
    from .topomap import _validate_topomap_min_channels

    check_time_unit(time_unit)
    values = data.values() if isinstance(data, Mapping) else [data]
    read = [_tfr_joint_inputs(v, times=times, freqs=freqs, info=info, picks=picks) for v in values]
    if len({(tuple(r[4]["ch_names"]), r[1].shape) for r in read}) > 1:
        raise ValueError("The conditions have different channels, frequencies or times, so they share no scale.")
    _, _, t_s, f_hz, _, ch_label = read[0]
    for vals_3d, _, _, _, full_info, _ in read:
        f_hz = _validate_tfr_measure_and_freqs(vals_3d, f_hz, measure=measure, unit=unit)
        _validate_topomap_min_channels(vals_3d[:, 0, 0], full_info)
        _project_scalp_positions(full_info)

    planes = [np.nanmean(r[1], axis=0) for r in read]
    entries = _normalize_timefreqs(timefreqs, t_s, f_hz, np.mean(planes, axis=0))
    if timefreqs is None:
        say({"timefreqs": [(round(t, 3), round(f, 2)) for _, t, _, f, _ in entries]})
    vectors = [[_tf_map(r[0], t_s, f_hz, entry) for entry in entries] for r in read]

    # the mean over channels is far smaller than the peaks of the maps: on one scale it would be blank
    low, high = _resolve_tfr_vlim(np.stack(planes), measure, vlim)
    sphere = common_sphere(read[0][4])
    peak = shared_vmax(sum(vectors, []), read[0][4], sphere)  # the field between the electrodes counts too
    map_vlim = (topomap_args or {}).get("vlim") or _resolve_tfr_vlim(np.array([peak]), measure, vlim)
    active = resolve_style(style)
    use_cmap, label = _resolve_tfr_cmap(measure, cmap, active), _tfr_colorbar_label(measure, unit, baseline_mode)
    topo_kw = {
        **TOPO,
        "sphere": sphere,
        "cmap": use_cmap,
        "sensors": active.topomap_sensors if sensors is None else sensors,
        **(topomap_args or {}),
        "vlim": map_vlim,
    }
    look = {"cmap": use_cmap, "vmin": low, "vmax": high}
    parts = [
        Linked(
            maps=[partial(draw_linked_map, vec, r[4], topo_kw, label, active) for vec in vecs],
            names=[_tf_name(entry, time_unit) for entry in entries],
            panel=partial(_draw_linked_plane, plane, t_s, f_hz, entries, ch_label, time_unit, look, label, active),
            moments=[0.5 * (t0 + t1) if kind == "window" else t0 for kind, t0, t1, _, _ in entries],
            title=name,
        )
        for name, r, plane, vecs in zip(headings(data, title), read, planes, vectors, strict=True)
    ]
    same = tuple(map_vlim) == (low, high)
    fig = linked_figure(parts, bars={"panel"} if same else {"maps", "panel"}, style=style)
    bars = [ax for ax in fig.axes if hasattr(ax, "_colorbar")]
    fig._brainplot_cbar_axes = sorted(bars, key=lambda ax: ax._brainplot_cbar_quantity == "maps")
    fig._brainplot_limits = {"vlim": (low, high), "map_vlim": map_vlim}
    return fig


def _tf_map(values, t_s, f_hz, entry):
    """The mean of every channel over a window, or its value at a point."""
    kind, t0, t1, f0, f1 = entry
    if kind == "point":
        return np.asarray(values[:, int(np.argmin(np.abs(f_hz - f0))), int(np.argmin(np.abs(t_s - t0)))], dtype=float)
    t_mask = measurement_mask(t_s, t0, t1)
    f_mask = (f_hz >= f0 - 1e-12) & (f_hz <= f1 + 1e-12)
    if not f_mask.any():
        raise ValueError(f"timefreqs window ({t0:g}, {t1:g}, {f0:g}, {f1:g}) contains no data bins.")
    return np.nanmean(values[:, f_mask, :][:, :, t_mask], axis=(1, 2)).astype(float)


def _tf_name(entry, time_unit):
    kind, t0, t1, f0, f1 = entry
    at = [f"{int(round(t * 1000.0))}" if time_unit == "ms" else f"{t:g}" for t in (t0, t1)]
    if kind == "point":
        return f"{at[0]} {time_unit}\n{f0:.3g} Hz"
    return f"{at[0]}–{at[1]} {time_unit}\n{f0:g}–{f1:g} Hz"


def _draw_linked_plane(mean_tfr, t_s, f_hz, entries, ch_label, time_unit, look, label, active, ax):
    """Time by frequency with the windows and points of the maps, each joined to the top."""
    from types import SimpleNamespace

    from matplotlib.patches import Rectangle

    from .._guides import mappable_guides

    apply_style(ax, active, mode="tfr")
    shading = TFR_SHADING if min(mean_tfr.shape) > 1 else "auto"
    mesh = draw_tfr_mesh(ax, t_s, f_hz, mean_tfr, shading=shading, rasterized=True, **look)
    _configure_tfr_axes(ax, t_s, f_hz, time_unit=time_unit, active=active)
    if ch_label:
        font = {"fontproperties": house_font(active.tick_size), "color": active.ink}
        tag("name", ax.text(0.0, 1.02, ch_label, transform=ax.transAxes, ha="left", va="bottom", **font))
    top = ax.get_ylim()[1]
    for kind, t0, t1, f0, f1 in entries:
        if kind == "window":
            box = {"fill": False, "edgecolor": active.ink, "lw": 0.95, "ls": "--", "zorder": 5}
            tag("mark", ax.add_patch(Rectangle((t0, f0), t1 - t0, f1 - f0, **box)))
            foot, below = (0.5 * (t0 + t1), f1), 0.0
        else:
            tag("mark", *ax.plot(t0, f0, "o", ms=5, mfc="none", mec=active.ink, mew=0.8, zorder=6, clip_on=False))
            foot, below = (t0, f0), 2.5  # the ring stays open
        line = {"arrowstyle": "-", "shrinkA": 0, "shrinkB": below, "color": active.ink, "lw": 0.5}
        tag("link", ax.annotate("", foot, (foot[0], top), arrowprops=line, zorder=5))
    return SimpleNamespace(guides=mappable_guides([mesh], label, "mean over channels", label=label))


def plot_tfr_topo_grid(
    data,
    *,
    times=None,
    freqs=None,
    info=None,
    picks=None,
    measure="power",
    unit=None,
    baseline_mode=None,
    vlim=None,
    cmap=None,
    time_unit="ms",
    title=None,
    figsize_mm=None,
    dpi=150,
    style=None,
    fig=None,
    subfig=None,
    ax=None,
):
    """Render non-overlapping per-channel TFR spectrograms positioned inside a 2-D head outline."""
    from matplotlib.figure import SubFigure

    from ._axes import house_families
    from ._scalp import (
        _draw_topo_grid_head_background,
        _electrode_grid,
        _fit_electrodes,
        _name_electrode,
        _project_scalp_positions,
        _resolve_topo_grid_canvas,
    )

    check_time_unit(time_unit)
    provided_targets = sum(x is not None for x in (fig, subfig, ax))
    if provided_targets > 1:
        raise ValueError("Specify at most one of 'fig', 'subfig', or 'ax'.")

    vals_3d, t_s, f_hz, picked_info = _tfr_multichannel_values(data, times=times, freqs=freqs, info=info, picks=picks)
    f_hz = _validate_tfr_measure_and_freqs(vals_3d, f_hz, measure=measure, unit=unit)
    xy_norm, _sphere = _project_scalp_positions(picked_info)

    low, high = _resolve_tfr_vlim(vals_3d, measure, vlim)
    active = resolve_style(style)
    use_cmap = _resolve_tfr_cmap(measure, cmap, active)
    cbar_label = _tfr_colorbar_label(measure, unit, baseline_mode)

    grid = _electrode_grid(picked_info["ch_names"], xy_norm)
    bar_mm = 20.0  # the colorbar and the scale take the two bottom corners, outside the head

    def _fit(size_mm=None):
        return _fit_electrodes(
            grid,
            np.ones(grid[:, 1].max() + 1),
            scale_mm=(9.0, 6.0),
            key_mm=(13.0, bar_mm + 4.0),
            top_mm=7.0 if title else 1.5,
            size_mm=size_mm,
        )

    w_mm, h_mm, container, host_ax, root_fig, _add_slot_axes = _resolve_topo_grid_canvas(
        fig, subfig, ax, figsize_mm=figsize_mm or _fit()[0], dpi=dpi, style=active
    )
    _, (cx_head, cy_head, r_head), boxes_mm = _fit((w_mm, h_mm))
    canvas = np.array([w_mm, h_mm, w_mm, h_mm])

    # 1. Background head outline
    _draw_topo_grid_head_background(
        _add_slot_axes,
        cx_head=cx_head,
        cy_head=cy_head,
        r_head=r_head,
        w_mm=w_mm,
        h_mm=h_mm,
        style=active,
    )

    # 2. Per-channel spectrogram insets
    channel_axes = []
    last_mesh = None
    for ch_idx, (ch_name, rect) in enumerate(zip(picked_info["ch_names"], boxes_mm / canvas)):
        ch_ax = _add_slot_axes(rect, zorder=2)
        ch_ax._brainplot_topo_inset = True
        last_mesh = draw_tfr_mesh(
            ch_ax,
            t_s,
            f_hz,
            vals_3d[ch_idx],
            shading=TFR_SHADING if min(vals_3d.shape[1:]) > 1 else "auto",
            cmap=use_cmap,
            vmin=low,
            vmax=high,
            rasterized=True,
        )
        ch_ax.set_yscale("log")
        ch_ax.set_xlim(float(t_s[0]), float(t_s[-1]))
        if len(f_hz) > 1:
            ch_ax.set_ylim(float(f_hz[0]), float(f_hz[-1]))
        if t_s[0] <= 0.0 <= t_s[-1]:
            ch_ax.axvline(0.0, color="white", lw=0.45, ls="--", alpha=0.8, zorder=3)
        from matplotlib.ticker import NullFormatter, NullLocator

        ch_ax.set_xticks([])
        ch_ax.set_yticks([])
        ch_ax.yaxis.set_minor_locator(NullLocator())
        ch_ax.yaxis.set_minor_formatter(NullFormatter())
        ch_ax.tick_params(
            which="both", left=False, right=False, top=False, bottom=False, labelleft=False, labelbottom=False
        )
        for side in ("top", "right", "bottom", "left"):
            ch_ax.spines[side].set_visible(True)
            ch_ax.spines[side].set_linewidth(0.35)
            ch_ax.spines[side].set_edgecolor(active.spine)
        _name_electrode(ch_ax, ch_name, active)
        channel_axes.append(ch_ax)

    # 3. The scale, one empty panel with its axes labelled
    scale_ax = _add_slot_axes(np.array([9.0, 6.0, *boxes_mm[0, 2:]]) / canvas, zorder=3)
    scale_ax._brainplot_topo_scale = True
    scale_ax.set_yscale("log")
    scale_ax.set_xlim(float(t_s[0]), float(t_s[-1]))
    if len(f_hz) > 1:
        scale_ax.set_ylim(float(f_hz[0]), float(f_hz[-1]))
    if t_s[0] <= 0.0 <= t_s[-1]:
        scale_ax.axvline(0.0, color=active.muted, lw=0.5, ls="--", zorder=2)
    scale_ax.spines["top"].set_visible(False)
    scale_ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        scale_ax.spines[side].set_linewidth(0.55)
        scale_ax.spines[side].set_edgecolor(active.spine)
    scale_x = 1000.0 if time_unit == "ms" else 1.0
    if time_unit == "ms":
        t_lbls = [format_tick_value(round(t_s[0] * scale_x)), f"{int(round(t_s[-1] * scale_x))} {time_unit}"]
    else:
        t_lbls = [format_tick_value(t_s[0] * scale_x), f"{t_s[-1] * scale_x:g} {time_unit}"]
    scale_ax.set_xticks([float(t_s[0]), float(t_s[-1])])
    scale_ax.set_xticklabels(
        t_lbls,
        fontsize=active.tick_size,
        color=active.muted,
        fontfamily=house_families(),
    )
    from matplotlib.ticker import NullFormatter, NullLocator

    scale_ax.yaxis.set_minor_locator(NullLocator())
    scale_ax.yaxis.set_minor_formatter(NullFormatter())
    scale_ax.set_yticks([float(f_hz[0]), float(f_hz[-1])])
    scale_ax.set_yticklabels(
        [f"{f_hz[0]:g}", f"{f_hz[-1]:g} Hz"],
        fontsize=active.tick_size,
        color=active.muted,
        fontfamily=house_families(),
    )
    scale_ax.tick_params(length=1.8, width=0.45, pad=2.8)
    from ._axes import avoid_corner_tick_overlap

    avoid_corner_tick_overlap(scale_ax, min_pad_px=0.5)

    cax = _add_slot_axes(np.array([w_mm - 12.0, 2.0, 2.2, bar_mm]) / canvas, zorder=3)
    if last_mesh is not None:
        cb = root_fig.colorbar(last_mesh, cax=cax)
        style_colorbar(cb, vlim=(low, high), label=cbar_label)

    if title:
        if host_ax is not None:
            host_ax.set_title(title, fontproperties=house_font(active.title_size), color=active.ink)
        elif isinstance(container, SubFigure):
            container.suptitle(title, fontproperties=house_font(active.title_size + 0.5), color=active.ink)
        else:
            container.suptitle(title, fontproperties=house_font(active.title_size + 0.5), color=active.ink, y=0.97)

    target_meta = host_ax if host_ax is not None else container
    target_meta._brainplot_topo_grid_axes = list(channel_axes)
    return root_fig


def plot_cluster_raster(
    values,
    *,
    times,
    ch_names=None,
    info=None,
    mask=None,
    alpha=0.05,
    vlim=None,
    display="full",
    cmap=None,
    statistic="t",
    time_unit="ms",
    ax=None,
    cax=None,
    style=None,
):
    """Draw a channel by time cluster statistic and an optional significance mask.

    Parameters
    ----------
    values : array-like, shape (n_channels, n_times) or (n_times, n_channels)
        Prepared statistic/effect matrix. When ``info=`` is supplied and ``values`` has
        MNE's ``(n_times, n_channels)`` orientation with ``n_times != n_channels``, it is
        transposed automatically. When both dimensions are equal, ``(n_channels, n_times)``
        is assumed.
    times : array-like of float, shape (n_times,)
        Strictly increasing, equally spaced sample centers (at least two).
        Times are in seconds, not milliseconds.
    ch_names : sequence of str | None
        Unique channel labels in the supplied matrix's row order. Optional when ``info=`` is given.
    info : mne.Info | None
        Sensor metadata supplying ``ch_names`` and enabling automatic transposition of
        MNE ``(n_times, n_channels)`` arrays.
    mask : array-like of bool or MNE cluster result | None
        Boolean mask matching ``values``, or MNE cluster test output ``(clusters, p_values)`` /
        ``(t_obs, clusters, p_values, h0)`` (filtered at ``p < alpha``).
    alpha : float, default 0.05
        Significance threshold used when ``mask`` is an MNE cluster test result.
    vlim : (float, float) | None
        Optional explicit lower and upper color limits. The default limits
        follow the displayed values, rounded up to 0.1 and symmetric except for F.
    display : {'full', 'masked'}
        Show all cells with an optional outline, or color only the true cells
        of a supplied significance mask. ``'masked'`` requires ``mask``.
    cmap : str, matplotlib.colors.Colormap, or None, optional
        Override the spec colormap for the supplied statistic.
    statistic : {"t", "F"}, optional
        Select the signed or F-statistic default color scale, without
        computing a test. Use "t" for signed effects, including microvolts.
    time_unit : {"ms", "s"}, optional
        Display milliseconds (default) or seconds. Input and plotted
        coordinates remain in seconds.
    ax, cax : matplotlib.axes.Axes | None
        If ``ax`` is None, create an axes. Pass ``cax`` only for an
        explicit colorbar in the same Figure. No colorbar is added when
        ``cax`` is omitted.
    style : brainplot.Style | str | None
        Per-call brainplot style or preset. Does not change Matplotlib globals.

    Returns
    -------
    matplotlib.axes.Axes
        The supplied or newly created raster axes.

    Examples
    --------
    >>> import brainplot as bp
    >>> ax = bp.plot_cluster_raster([[0, 1, 2], [1, 0, -1]],
    ...                             times=[-0.1, 0, 0.1], ch_names=["Fz", "Cz"],
    ...                             mask=[[False, True, True], [False, False, False]])
    """
    check_time_unit(time_unit)
    if statistic not in ("t", "F"):
        raise ValueError("statistic must be 't' (signed) or 'F'")
    raw_mat = _real_matrix(values, "values")
    mat, resolved_names, transposed = orient_channel_time(raw_mat, times=times, ch_names=ch_names, info=info)
    times = seconds(times, size=mat.shape[1])
    uniform_centers(times, name="times")
    if resolved_names is None or isinstance(ch_names, str):
        raise ValueError("ch_names (or info=) must supply one unique string per matrix row")
    channels = tuple(resolved_names)
    if (
        len(channels) != mat.shape[0]
        or not all(isinstance(ch, str) and ch for ch in channels)
        or (len(set(channels)) != len(channels))
    ):
        raise ValueError("ch_names must contain one unique string per matrix row")
    if display not in ("full", "masked"):
        raise ValueError("display must be 'full' or 'masked'")
    mask_note = None
    if mask is None:
        if display == "masked":
            raise ValueError("display='masked' requires a significance mask")
        sig = np.zeros(mat.shape, dtype=bool)
    else:
        sig, mask_note = resolve_mask(
            mask, expected_shape=mat.shape, times=times, alpha=alpha, allow_transpose=True, transposed=transposed
        )
    if info is not None and set(channels) & set(info["bads"]):
        good = [i for i, name in enumerate(channels) if name not in info["bads"]]
        if not good:
            raise ValueError("Every channel is marked bad in info['bads'].")
        mat, sig, channels = mat[good], sig[good], tuple(channels[i] for i in good)
    if vlim is None:
        shown = mat[sig] if display == "masked" else mat.ravel()
        finite = shown[np.isfinite(shown)]
        limit = (float(np.ceil(np.max(np.abs(finite)) * 10) / 10) if finite.size else 0.0) or 1.0
        vlim = (0 if statistic == "F" else -limit, limit)
    low, high = _limits(vlim)
    ax = new_ax(ax, mode="cluster", style=style)
    _validate_colorbar(ax, cax)
    active = apply_style(ax, style)
    from matplotlib import colormaps

    default_cluster_cmap = CLUSTER_CMAP["F"] if statistic == "F" else (active.cmap)
    palette = colormaps.get_cmap(default_cluster_cmap if cmap is None else cmap)
    palette = palette.with_extremes(bad="white")
    artist = draw_cluster_raster(ax, mat, sig, display, times, palette, low, high)
    tag("image", artist)
    ax._brainplot_source_data = {
        "kind": "raster",
        "channels": list(channels),
        "times_ms": np.asarray(times, dtype=float) * 1000.0,
        "values": np.asarray(mat, dtype=float),
        "unit": str(statistic),
    }
    if mask_note is not None:
        note(mask_note)
    ytick_size = max(5.5, active.tick_size)
    n_ch = len(channels)
    if n_ch > 20:
        fig_h_in = float(ax.figure.get_figheight())
        ax_h_pt = max(24.0, float(ax.get_position().height) * fig_h_in * 72.0)
        min_pitch_pt = max(ytick_size * 1.85, 10.5)
        max_ticks = max(2, int(ax_h_pt // min_pitch_pt))
        if n_ch > max_ticks:
            step = int(np.ceil(n_ch / max_ticks))
            tick_idx = np.arange(0, n_ch, step)
            ax.set_yticks(tick_idx, labels=[channels[i] for i in tick_idx], fontsize=ytick_size)
        else:
            ax.set_yticks(np.arange(n_ch), labels=channels, fontsize=ytick_size)
    else:
        ax.set_yticks(np.arange(n_ch), labels=channels, fontsize=ytick_size)
    time_axis(ax, times, time_unit, mode="cluster", style=active)
    ax.set_ylabel("Channel", fontproperties=house_font(active.font_size), color=active.ink)
    if cax is not None:
        bar = ax.figure.colorbar(artist, cax=cax)
        stat_lbl = r"$\it{F}$" if statistic == "F" else r"$\it{t}$"
        style_colorbar(bar, size=6, vlim=(low, high), label=stat_lbl)
    return ax


DEFAULT_PSD_BANDS = (
    ("Delta", 1.0, 4.0),
    ("Theta", 4.0, 8.0),
    ("Alpha", 8.0, 13.0),
    ("Beta", 13.0, 30.0),
    ("Gamma", 30.0, 80.0),
)


def _normalize_psd_bands(bands):
    """Normalize ``bands`` (True, dict, or sequence of (name, lo, hi)) into validated tuples."""
    if bands is True:
        items = list(DEFAULT_PSD_BANDS)
    elif isinstance(bands, dict):
        items = [(str(k), float(v[0]), float(v[1])) for k, v in bands.items()]
    elif bands:
        items = [(str(b[0]), float(b[1]), float(b[2])) for b in bands]
    else:
        raise ValueError("bands must be True, a non-empty dict, or a non-empty sequence of (name, fmin, fmax).")
    if not items:
        raise ValueError("bands must contain at least one frequency band.")
    for name, lo, hi in items:
        if not np.isfinite([lo, hi]).all() or lo >= hi or lo < 0:
            raise ValueError(f"Invalid frequency band {name!r}: expected 0 <= fmin < fmax, got ({lo}, {hi}).")
    return items


def _integrate_psd_bands(freqs, psd_2d, band_items, *, normalize=False, db=False):
    """Integrate 2-D ``(n_channels, n_freqs)`` PSD across canonical or custom bands."""
    freqs_arr = np.asarray(freqs, dtype=float)
    vals = np.asarray(psd_2d, dtype=float)
    if vals.ndim != 2 or vals.shape[1] != freqs_arr.size:
        raise ValueError(
            f"Expected 2-D (n_channels, n_freqs) PSD array matching freqs ({freqs_arr.size}); got {vals.shape}."
        )
    total_power = None
    if normalize:
        total_power = np.sum(vals, axis=-1, keepdims=False)
        total_power = np.where(np.abs(total_power) > 1e-30, total_power, 1.0)
    band_maps = []
    for name, lo, hi in band_items:
        fmask = (freqs_arr >= lo - 1e-12) & (freqs_arr <= hi + 1e-12)
        if not np.any(fmask):
            raise ValueError(
                f"Frequency band {name!r} ([{lo:g}, {hi:g}] Hz) contains no bins in freqs "
                f"[{float(freqs_arr[0]):g}, {float(freqs_arr[-1]):g}] Hz."
            )
        if normalize:
            bvals = np.sum(vals[:, fmask], axis=-1) / total_power
        else:
            bvals = np.mean(vals[:, fmask], axis=-1)
        if db:
            bvals = 10.0 * np.log10(np.maximum(bvals, 1e-30))
        band_maps.append(np.asarray(bvals, dtype=float))
    return band_maps


def _spatial_sensor_rgb(info, n_curves, colors):
    """Map 3-D sensor coordinates in ``info`` to RGB colors and return ``(rgb_list, xy_norm)``."""
    import mne

    from ._scalp import _project_scalp_positions

    if colors is not None:
        raise ValueError("colors= and spatial_colors=True both colour the curves; give one.")
    if not isinstance(info, mne.Info):
        raise ValueError("spatial_colors=True requires info= (mne.Info with valid 3-D sensor coordinates).")
    if n_curves != len(info["ch_names"]):
        raise ValueError(
            f"spatial_colors=True requires one PSD curve per channel in info "
            f"(got {n_curves} curves vs {len(info['ch_names'])} channels; pass combine=False)."
        )

    xy_norm, _sphere = _project_scalp_positions(info)
    locs = np.array([np.asarray(ch["loc"][:3], dtype=float) for ch in info["chs"]], dtype=float)
    spans = np.ptp(locs, axis=0)
    spans = np.where(spans > 1e-12, spans, 1.0)
    normed = (locs - np.min(locs, axis=0)) / spans
    # Keep colors visually distinct and legible on white/light backgrounds (avoid pure yellow/white)
    rgb = 0.12 + 0.72 * normed
    return [tuple(float(c) for c in row) for row in rgb], xy_norm


def _psd_scale(values, half, db, unit):
    """The curves as they are drawn, both edges of their bands, and the unit on the axis. Never guessed from the sign."""
    in_db = unit is not None and "db" in str(unit).lower()
    if db is None:
        if unit is None:
            raise ValueError(
                "Say what the spectrum holds: unit='µV²/Hz' for power (it is drawn in dB; db=False keeps it linear), "
                "or unit='dB' if it is in dB already."
            )
        if in_db and np.nanmin(values) >= 0:
            raise ValueError(
                f"unit={unit!r}, but no value is negative, so this could still be power. "
                "Pass db=False if the values are in dB already, or db=True to convert them."
            )
        db = not in_db
    edges = (None, None) if half is None else (values - half, values + half)
    if not db:
        return values, *edges, unit
    if np.nanmin(values) < 0:
        raise ValueError(
            "Power has no negative values, so these cannot be converted to dB. In dB already? Pass db=False."
        )

    def decibels(v):
        return None if v is None else 10.0 * np.log10(np.where(v > 0, v, np.nan))

    label = unit if in_db else (f"dB re 1 {unit}" if unit else "dB")
    curves, low, high = map(decibels, (values, *edges))
    if low is not None and (below := edges[0] <= 0).any():  # zero power has no place on a dB axis
        low = np.where(below, np.nanmin([curves, low]), low)
        note("Where the interval reaches zero power, the band ends at the lowest value on show.")
    return curves, low, high, label


def plot_psd(
    freqs,
    psd,
    *,
    ci=None,
    labels=None,
    bands=None,
    fmin=None,
    fmax=None,
    db=None,
    xscale="linear",
    info=None,
    spatial_colors=False,
    colors=None,
    unit=None,
    band_label=None,
    counts=None,
    ax=None,
    style=None,
):
    """Draw 1-D power spectral density curve(s) with optional error ribbons, log-x, spatial colors, and band shading.

    Parameters
    ----------
    freqs : array-like of float, shape (n_freqs,)
        Strictly increasing non-negative frequencies in Hz.
    psd : array-like of float, shape (n_freqs,) or (n_curves, n_freqs)
        Prepared PSD values: power, or dB when ``unit`` or ``db=False`` says so.
    ci : bool, float, {'se'}, array-like, or None
        Uncertainty band around each curve: ``False``/``None`` draws none; ``True``/float in ``(0, 1)`` or ``'se'``
        for ``{name: (n_subjects, n_freqs)}``; or a precomputed half-width array matching ``psd``.
    labels : sequence of str | None
        Optional curve labels for the legend.
    bands : dict[str, tuple[float, float]] | sequence[tuple[str, float, float]] | bool | None
        Canonical frequency bands to shade. Pass ``True`` for Delta/Theta/Alpha/Beta/Gamma,
        or a dict/sequence of ``(name, lo_hz, hi_hz)``.
    fmin, fmax : float | None
        Optional frequency display limits in Hz.
    db : bool | None, optional
        ``True`` converts power to decibels, ``False`` draws the values as they are. By default power is converted
        and values whose ``unit`` is in dB are not; an array needs ``unit`` or ``db``.
    xscale : {'linear', 'log'}, default 'linear'
        Frequency x-axis scale. ``'log'`` drops non-positive bins (such as 0 Hz DC)
        before applying logarithmic scaling.
    info : mne.Info | None, optional
        Sensor metadata used when ``spatial_colors=True``.
    spatial_colors : bool, default False
        When True (and ``info`` has valid 3-D sensor coordinates matching the curves),
        color each channel curve by its 3-D scalp position and draw a compact sensor legend inset.
    unit : str | None
        Unit of ``psd``, such as ``'µV²/Hz'`` or ``'dB'``. Power in ``'µV²/Hz'`` drawn in decibels is labelled
        ``'dB re 1 µV²/Hz'``. MNE ``Spectrum`` objects bring their own.
    colors : sequence | mapping | None
        One colour per curve, in order or by name.
    band_label : str | None
        Optional caption description for the ``ci`` band.
    ax : matplotlib.axes.Axes | None
        Target axes, or None to create one.
    style : brainplot.Style | str | None
        Per-call style or preset.
    """
    ci_kind, _ = parse_ci_spec(ci)
    if counts is not None:
        note_band(ci, band_label, counts)
    if xscale not in ("linear", "log"):
        raise ValueError(f"xscale must be 'linear' or 'log'; got {xscale!r}.")

    freqs_arr = np.asarray(freqs, dtype=float)
    if (
        freqs_arr.ndim != 1
        or freqs_arr.size < 2
        or not np.isfinite(freqs_arr).all()
        or (freqs_arr < 0).any()
        or (np.diff(freqs_arr) <= 0).any()
    ):
        raise ValueError("freqs must be a strictly increasing 1-D array of non-negative Hz values")

    psd_arr = np.asarray(psd, dtype=float)
    if psd_arr.ndim == 1:
        psd_2d = psd_arr[None, :]
    elif psd_arr.ndim == 2:
        psd_2d = psd_arr
    else:
        raise ValueError("psd must be 1-D (n_freqs,) or 2-D (n_curves, n_freqs)")
    if psd_2d.shape[1] != freqs_arr.size or not np.isfinite(psd_2d).any() or np.isinf(psd_2d).any():
        raise ValueError("psd must match freqs length and contain finite values")

    sem_2d = None
    if ci_kind == "precomputed":
        sem_arr = np.asarray(ci, dtype=float)
        sem_2d = sem_arr[None, :] if sem_arr.ndim == 1 else sem_arr
        if sem_2d.shape != psd_2d.shape or not np.isfinite(sem_2d).all() or (sem_2d < 0).any():
            raise ValueError("ci must be non-negative finite and match psd shape")

    n_curves = psd_2d.shape[0]
    if labels is not None:
        if isinstance(labels, str):
            labels = [labels]
        labels = list(labels)
        if len(labels) != n_curves:
            raise ValueError(f"labels length ({len(labels)}) must match number of PSD curves ({n_curves})")

    spatial_rgb = None
    spatial_xy = None
    if spatial_colors:
        spatial_rgb, spatial_xy = _spatial_sensor_rgb(info, n_curves, colors)

    lo_f = float(freqs_arr[0]) if fmin is None else float(fmin)
    hi_f = float(freqs_arr[-1]) if fmax is None else float(fmax)
    if not np.isfinite([lo_f, hi_f]).all() or lo_f >= hi_f:
        raise ValueError("fmin/fmax must be finite with fmin < fmax")

    if xscale == "log":
        keep = (freqs_arr >= lo_f) & (freqs_arr <= hi_f) & (freqs_arr > 0.0)
        if keep.sum() < 2:
            raise ValueError("xscale='log' requires at least 2 positive frequency bins in the requested window.")
    else:
        keep = (freqs_arr >= lo_f) & (freqs_arr <= hi_f)
        if keep.sum() < 2:
            raise ValueError("fmin/fmax window must contain at least 2 frequency bins")

    f_plot = freqs_arr[keep]
    y_raw = psd_2d[:, keep]
    e_raw = sem_2d[:, keep] if sem_2d is not None else None

    y_plot, y_lo, y_hi, unit = _psd_scale(y_raw, e_raw, db, unit)

    band_items = _normalize_psd_bands(bands) if bands is not None and bands is not False else []

    ax = new_ax(ax, mode="psd", style=style)
    active = apply_style(ax, style)
    names = labels if labels is not None else list(map(str, range(n_curves)))
    active, dash = with_colors_and_dashes(active, colors, names)
    palette = active.colors

    for i in range(n_curves):
        color = spatial_rgb[i] if spatial_rgb is not None else palette[i % len(palette)]
        lbl = shown(names)[i] if labels is not None else None
        ls = "-" if spatial_rgb is not None else dash[i]
        lw_curve = 0.85 if spatial_rgb is not None else (active.linewidth)
        tag("line", *ax.plot(f_plot, y_plot[i], color=color, lw=lw_curve, ls=ls, label=lbl, zorder=3), item=i)
        if y_lo is not None and y_hi is not None:
            alpha = active.sem_alpha
            tag("band", ax.fill_between(f_plot, y_lo[i], y_hi[i], color=color, alpha=alpha, lw=0, zorder=2), item=i)

    if xscale == "log":
        from matplotlib.ticker import NullFormatter, NullLocator

        x_lo_disp, x_hi_disp = float(f_plot[0]), float(f_plot[-1])
        ax.set_xscale("log")
        ax.set_xlim(x_lo_disp, x_hi_disp)
        x_ticks_hz = [f for f in (1, 2, 4, 8, 12, 20, 30, 50, 80, 100) if x_lo_disp <= f <= x_hi_disp]
        if len(x_ticks_hz) < 2:
            x_ticks_hz = sorted({x_lo_disp, x_hi_disp})
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(x_ticks_hz, [f"{f:g}" for f in x_ticks_hz])
    else:
        x_lo_disp, x_hi_disp = lo_f, hi_f
        ax.set_xlim(x_lo_disp, x_hi_disp)

    # Place band shading and non-overlapping band labels (stagger vertically when narrow bands collide)
    ax_pos = ax.get_position()
    from .._pipeline import root_figure

    root_fig = root_figure(ax)
    fig_w_in = float(root_fig.get_figwidth()) if hasattr(root_fig, "get_figwidth") else 3.5
    ax_w_pt = max(float(ax_pos.width * fig_w_in * 72.0), 72.0)
    band_fontsize = active.tick_size
    row_intervals: list[list[tuple[float, float]]] = []
    log_lo = float(np.log10(max(x_lo_disp, 1e-12))) if xscale == "log" else 0.0
    log_span = max(float(np.log10(max(x_hi_disp, 1e-12))) - log_lo, 1e-9) if xscale == "log" else 1.0
    lin_span = max(float(x_hi_disp - x_lo_disp), 1e-9)

    for b_idx, (b_name, b_lo, b_hi) in enumerate(band_items):
        x0 = max(b_lo, x_lo_disp)
        x1 = min(b_hi, x_hi_disp)
        if x1 <= x0:
            continue
        rule = ax.annotate(
            "",
            (x0, 0.96),
            (x1, 0.96),
            xycoords=ax.get_xaxis_transform(),
            textcoords=ax.get_xaxis_transform(),
            arrowprops=dict(arrowstyle="-", color=active.zero_v_color, lw=0.6, shrinkA=1.5, shrinkB=1.5),
            zorder=4,
        )
        tag("window", rule)
        x_mid = float(np.sqrt(x0 * x1)) if xscale == "log" else 0.5 * (x0 + x1)
        u_mid = (
            (float(np.log10(max(x_mid, 1e-12))) - log_lo) / log_span
            if xscale == "log"
            else (x_mid - x_lo_disp) / lin_span
        )
        half_u = (0.5 * len(str(b_name)) * band_fontsize * 0.68 + 3.0) / ax_w_pt
        if half_u < 0.45:
            u_clamped = min(1.0 - half_u - 0.012, max(u_mid, half_u + 0.012))
            if u_clamped != u_mid:
                u_mid = u_clamped
                x_mid = (
                    float(10.0 ** (log_lo + u_mid * log_span))
                    if xscale == "log"
                    else float(x_lo_disp + u_mid * lin_span)
                )
        iv_lo, iv_hi = u_mid - half_u, u_mid + half_u
        placed_row = None
        for r_idx, intervals in enumerate(row_intervals):
            if all(iv_hi <= prev_lo or iv_lo >= prev_hi for prev_lo, prev_hi in intervals):
                intervals.append((iv_lo, iv_hi))
                placed_row = r_idx
                break
        if placed_row is None:
            placed_row = len(row_intervals)
            row_intervals.append([(iv_lo, iv_hi)])
        y_lbl = max(0.72, (0.94) - placed_row * 0.095)
        name = ax.text(
            x_mid,
            y_lbl,
            b_name,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontproperties=house_font(band_fontsize),
            color=active.muted,
            zorder=4,
        )
        tag("window_name", name)

    if row_intervals:  # the curves stay below the band names
        y0, y1 = ax.get_ylim()
        top = ax.dataLim.y1
        ax.set_ylim(y0, max(y1, y0 + (top - y0) / (0.845 - 0.095 * (len(row_intervals) - 1))))

    if spatial_xy is not None and spatial_rgb is not None:
        from matplotlib.patches import Circle

        from ._scalp import _draw_head_outline

        # Choose the least-crowded corner for the spatial sensor color-key inset
        y_lo_ax, y_hi_ax = ax.get_ylim()
        y_span_ax = max(float(y_hi_ax - y_lo_ax), 1e-12)
        if xscale == "log":
            u_pts = (np.log10(np.maximum(f_plot, 1e-12)) - log_lo) / log_span
        else:
            u_pts = (f_plot - x_lo_disp) / lin_span
        v_pts = (y_plot - y_lo_ax) / y_span_ax
        candidates = [
            [0.77, 0.05, 0.21, 0.31],  # lower-right
            [0.03, 0.05, 0.21, 0.31],  # lower-left
        ]
        if labels is None:
            top_y = 0.56 if band_items else 0.64
            candidates.insert(0, [0.77, top_y, 0.21, 0.31])  # upper-right (below band labels if present)

        def _corner_crowding(rect: list[float]) -> int:
            rx0, ry0, rw, rh = rect
            in_x = (u_pts >= rx0 - 0.02) & (u_pts <= rx0 + rw + 0.02)
            if not np.any(in_x):
                return 0
            sub_v = v_pts[:, in_x]
            return int(np.sum((sub_v >= ry0 - 0.02) & (sub_v <= ry0 + rh + 0.02)))

        inset_rect = min(candidates, key=_corner_crowding)
        sensor_ax = ax.inset_axes(inset_rect, zorder=6)
        sensor_ax.set_facecolor("none")
        sensor_ax._brainplot_spatial_inset = True
        backdrop = Circle(
            (0.0, 0.0),
            1.06,
            facecolor=active.facecolor,
            edgecolor="none",
            alpha=0.94,
            zorder=0.5,
        )
        sensor_ax.add_patch(backdrop)
        _draw_head_outline(sensor_ax, active)
        sensor_ax.scatter(
            spatial_xy[:, 0],
            spatial_xy[:, 1],
            c=spatial_rgb,
            s=10,
            edgecolors="white",
            linewidths=0.25,
            zorder=4,
        )

    y_label = f"PSD ({unit})" if unit is not None else "PSD"
    ax.set_xlabel("Frequency (Hz)", fontproperties=house_font(), labelpad=2)
    ax.set_ylabel(y_label, fontproperties=house_font(), labelpad=2)
    if labels is not None:
        legend_above(ax, active)
    return ax


def plot_psd_topomap_row(
    freqs,
    psd_2d,
    info,
    *,
    bands=True,
    normalize=False,
    db=False,
    vlim=None,
    cmap=None,
    sensors=None,
    names=None,
    mask_params=None,
    highlight_channels=None,
    ax=None,
    cax=None,
    subfig=None,
    style=None,
):
    """Draw a multi-band row of PSD scalp topomaps with a shared colorbar."""
    from .._house import TOPO, common_sphere
    from .topomap import _picked_info, _resolve_sensor_kwargs, _row_axes, draw_topomap, level_with_head

    band_items = _normalize_psd_bands(bands)
    picked, idx, ch_kind = _picked_info(info, None, None)
    vals_2d = np.asarray(psd_2d, dtype=float)
    if vals_2d.ndim != 2 or vals_2d.shape[0] != len(info["ch_names"]):
        raise ValueError(
            f"psd_2d must have shape (n_channels, n_freqs) matching info ({len(info['ch_names'])}); got {vals_2d.shape}."
        )
    vals_picked = vals_2d[idx]
    band_maps = _integrate_psd_bands(freqs, vals_picked, band_items, normalize=normalize, db=db)

    all_vals = np.concatenate(band_maps)
    if vlim is None:
        if np.min(all_vals) >= 0:
            hi = float(np.max(all_vals)) or 1.0
            resolved_vlim = (0.0, hi)
            default_cmap = MAGNITUDE_CMAP
        else:
            peak = float(np.max(np.abs(all_vals))) or 1.0
            resolved_vlim = (-peak, peak)
            default_cmap = "brainplot_diverging"
    else:
        low, high = _limits(vlim)
        resolved_vlim = (low, high)
        default_cmap = "brainplot_diverging" if low < 0 < high else MAGNITUDE_CMAP

    active = resolve_style(style)
    fig, row, active_cax = _row_axes(ax, len(band_items), cax, subfig=subfig)

    sphere = common_sphere(picked)
    sensor_kw = _resolve_sensor_kwargs(
        picked,
        idx,
        len(info["ch_names"]),
        sensors=sensors,
        names=names,
        mask_params=mask_params,
        default_sensors=active.topomap_sensors,
    )
    hl_mask = None
    if highlight_channels is not None:
        hl_list = [highlight_channels] if isinstance(highlight_channels, str) else list(highlight_channels)
        hl_set = set(hl_list)
        hl_mask = np.array([ch in hl_set for ch in picked["ch_names"]], dtype=bool)

    last_im = None
    for ax_i, (b_name, b_lo, b_hi), b_vec in zip(row, band_items, band_maps):
        apply_style(ax_i, active, mode="topomap")
        im, _cn = draw_topomap(
            b_vec,
            picked,
            axes=ax_i,
            ch_type=ch_kind,
            vlim=resolved_vlim,
            cmap=default_cmap if cmap is None else cmap,
            sphere=sphere,
            extrapolate=TOPO["extrapolate"],
            image_interp=TOPO["image_interp"],
            contours=np.linspace(resolved_vlim[0], resolved_vlim[1], TOPO["contours"] + 1),
            mask=hl_mask,
            **sensor_kw,
        )
        last_im = im
        ax_i.set_title(
            f"{b_name}\n({b_lo:g}–{b_hi:g} Hz)",
            color=active.ink,
            fontproperties=house_font(5.8),
            pad=3,
        )

    cbar_lbl = "Power (dB)" if db else ("Rel. Power" if normalize else "Power")
    if active_cax is not None and last_im is not None:
        cb = fig.colorbar(last_im, cax=level_with_head(row, active_cax))
        style_colorbar(cb, vlim=resolved_vlim, label=cbar_lbl)

    return fig, row


def plot_psd_topomap(
    values,
    info=None,
    *,
    freqs=None,
    bands=None,
    normalize=False,
    db=False,
    band_label=None,
    vlim=None,
    cmap=None,
    sensors=None,
    names=None,
    mask_params=None,
    highlight_channels=None,
    ax=None,
    cax=None,
    subfig=None,
    style=None,
):
    """Draw a scalp topomap (or multi-band topomap row when ``bands`` is given) for PSD values."""
    from .topomap import plot_topomap

    # Direct MNE Spectrum / EpochsSpectrum support
    if hasattr(values, "freqs") and hasattr(values, "get_data"):
        from .._adapters import extract_spectrum

        spec_freqs, spec_psd, _sem, spec_info = extract_spectrum(values, average_channels=False)
        use_info = spec_info if info is None else info
        if bands is not None:
            fig, _row = plot_psd_topomap_row(
                spec_freqs,
                spec_psd,
                use_info,
                bands=bands,
                normalize=normalize,
                db=db,
                vlim=vlim,
                cmap=cmap,
                sensors=sensors,
                names=names,
                mask_params=mask_params,
                highlight_channels=highlight_channels,
                ax=ax,
                cax=cax,
                subfig=subfig,
                style=style,
            )
            return fig
        vals_1d = np.mean(spec_psd, axis=-1)
        if db:
            vals_1d = 10.0 * np.log10(np.maximum(vals_1d, 1e-30))
        values = vals_1d
        info = use_info

    if bands is not None:
        if freqs is None or info is None:
            raise ValueError("Multi-band plot_psd_topomap(..., bands=...) requires freqs= and info= for array inputs.")
        fig, _row = plot_psd_topomap_row(
            freqs,
            values,
            info,
            bands=bands,
            normalize=normalize,
            db=db,
            vlim=vlim,
            cmap=cmap,
            sensors=sensors,
            names=names,
            mask_params=mask_params,
            highlight_channels=highlight_channels,
            ax=ax,
            cax=cax,
            subfig=subfig,
            style=style,
        )
        return fig

    if info is None:
        raise ValueError("plot_psd_topomap requires info= (mne.Info) for array inputs.")
    vals = np.asarray(values, dtype=float)
    if vals.ndim != 1 or not np.isfinite(vals).all():
        raise ValueError("values must be a finite 1-D array with one value per EEG channel")
    if vlim is None:
        if np.min(vals) >= 0:
            hi = float(np.max(vals)) or 1.0
            vlim = (0.0, hi)
            default_cmap = MAGNITUDE_CMAP
        else:
            peak = float(np.max(np.abs(vals))) or 1.0
            vlim = (-peak, peak)
            default_cmap = "brainplot_diverging"
    else:
        low, high = _limits(vlim)
        vlim = (low, high)
        default_cmap = "brainplot_diverging" if low < 0 < high else MAGNITUDE_CMAP

    active = resolve_style(style)
    if ax is not None and subfig is not None:
        raise ValueError("Cannot specify both 'ax' and 'subfig'.")
    if cax is not None and ax is None and subfig is None:
        raise ValueError("Supply 'ax' or 'subfig' when passing an explicit colorbar 'cax'.")

    own_fig = ax is None and subfig is None
    auto_subfig_cax = None
    if subfig is not None:
        from matplotlib.figure import SubFigure

        if not isinstance(subfig, SubFigure):
            raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
        if cax is None:
            ax, auto_subfig_cax = subfig.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 0.08]})
        else:
            ax = subfig.add_subplot(111)
    else:
        ax = new_ax(ax, mode="topomap", style=style)

    active_cax = cax if cax is not None else auto_subfig_cax
    from .._pipeline import root_figure

    root_fig = root_figure(ax)
    if cax is not None:
        from matplotlib.axes import Axes

        cax_root = root_figure(cax)
        if not isinstance(cax, Axes) or cax is ax or cax_root is not root_fig:
            raise ValueError("cax must be a separate Matplotlib Axes in the same Figure as ax.")

    # Pass an already-created ax so plot_topomap never attaches its default "µV" colorbar.
    ax = plot_topomap(
        vals,
        info=info,
        unit="µV",
        vlim=vlim,
        cmap=default_cmap if cmap is None else cmap,
        sensors=sensors,
        names=names,
        mask_params=mask_params,
        highlight_channels=highlight_channels,
        ax=ax,
        style=style,
    )
    cbar_lbl = "Power (dB)" if db else ("Rel. Power" if normalize else (str(band_label) if band_label else "Power"))
    if active_cax is not None and ax.images:
        bar = root_fig.colorbar(ax.images[-1], cax=active_cax)
        style_colorbar(bar, vlim=vlim, label=cbar_lbl)
    elif own_fig and ax.images:
        from .._house import MM

        ax.figure.set_size_inches(*size_in((54.0 * MM, 40.0 * MM)), forward=True)
        ax.figure.set_layout_engine("constrained")
        own_colorbar(ax, ax.images[-1], vlim=vlim, label=cbar_lbl, shrink=0.72)
    if band_label:
        ax.set_title(
            str(band_label),
            color=active.ink,
            fontproperties=house_font(6.5),
            pad=3,
        )
    return ax
