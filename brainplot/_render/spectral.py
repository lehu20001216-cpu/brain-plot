"""Axes-local spectral and cluster renderers shared by both plotting interfaces."""

import numpy as np
from matplotlib.axes import Axes

from .._inputs import seconds, uniform_centers
from .._house import CLUSTER_CMAP, TFR_CMAP, TFR_HZ_TICKS, TFR_SHADING, TFR_ZERO_LEGACY
from .._style import resolve_style
from .._tokens import MULTI_CONDITION_DASHES
from ._axes import apply_style, check_time_unit, house_font, new_ax, style_colorbar, time_axis


def draw_tfr_mesh(ax, times, freqs, values, **kwargs):
    """Draw a prepared TFR using the caller's exact plotting coordinates and style."""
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
        ax.plot(
            np.concatenate(segs_x), np.concatenate(segs_y), color=color, lw=lw, solid_capstyle="projecting", zorder=4
        )


def draw_cluster_raster(ax, values, sig_mask, display, times, cmap, vmin, vmax, *, legacy=False):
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
        if legacy:
            if n_rows > 1 and len(times) > 1:
                ax.contour(
                    times, np.arange(n_rows), sig_mask.astype(float), levels=[0.5], colors="black", linewidths=0.4
                )
        else:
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


def _tfr_values(data, times, freqs, picks, reduce):
    if reduce not in (None, "mean"):
        raise ValueError("reduce must be None or 'mean'")
    # Don't import MNE just to draw an ordinary array.
    if not (hasattr(data, "times") and hasattr(data, "freqs") and hasattr(data, "info")):
        if picks is not None or reduce is not None:
            raise ValueError("picks and reduce apply only to MNE TFR objects; pass a prepared 2-D array")
        if times is None or freqs is None:
            raise ValueError("array input requires times (times 单位为秒 / times unit: seconds) and freqs in Hz")
        return _real_matrix(data, "data"), times, freqs

    from mne.time_frequency import AverageTFR, EpochsTFR

    if not isinstance(data, (AverageTFR, EpochsTFR)):
        raise TypeError("data must be an MNE AverageTFR/EpochsTFR or a frequency × time array")
    if times is not None or freqs is not None:
        raise ValueError("MNE TFR objects already supply times (times 单位为秒 / times unit: seconds) and freqs in Hz")
    obj = data.copy().pick(picks) if picks is not None else data
    if len(set(obj.get_channel_types())) > 1:
        raise ValueError("picks must select channels of one physical type before reducing TFR data")
    values = np.asarray(obj.data)
    expected_ndim = 4 if isinstance(obj, EpochsTFR) else 3
    if values.ndim != expected_ndim or values.shape[-2:] != (len(obj.freqs), len(obj.times)):
        raise ValueError("unsupported TFR dimensions; pass prepared 2-D values after reducing tapers/extra axes")
    if np.iscomplexobj(values):
        raise ValueError("TFR input is complex; compute power or ITC explicitly before plotting")
    if not all(values.shape):
        raise ValueError("TFR input must contain at least one observation, channel, frequency and time point")
    if reduce is None and any(n > 1 for n in values.shape[:-2]):
        raise ValueError("select one channel with picks and/or use reduce='mean' for channels and epochs")
    mat = values.mean(axis=tuple(range(values.ndim - 2))) if reduce == "mean" else values.reshape(values.shape[-2:])
    return _real_matrix(mat, "data"), obj.times, obj.freqs


def plot_tfr(
    data,
    *,
    times=None,
    freqs=None,
    picks=None,
    reduce=None,
    measure="power",
    unit=None,
    vlim=None,
    cmap=None,
    sig_mask=None,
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
        Strictly increasing sample times for arrays, in seconds (times 单位为秒),
        not milliseconds. MNE objects supply their own time grid.
    freqs : array-like of float | None
        Strictly increasing positive frequency bin centers in Hertz for
        arrays. Required with array input, as is ``times``. MNE objects
        supply their own frequencies.
    picks : str | array-like | None
        MNE channel selection. Select one physical channel type at a time.
        Applied to a copy; never changes the input.
    reduce : {'mean', None}
        With MNE objects, 'mean' computes an arithmetic mean over selected
        channels and, for EpochsTFR, over epochs. Without an explicit reducer,
        only singleton channel and epoch dimensions may be squeezed. The
        reducer acts on the supplied values, not on complex coefficients.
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
    if measure not in ("power", "itc"):
        raise ValueError("measure must be 'power' or 'itc'")
    if measure == "itc" and unit not in (None, "fraction"):
        raise ValueError("ITC must be a fraction, not a percent or dB; times 单位为秒 (seconds)")
    mat, times, freqs = _tfr_values(data, times, freqs, picks, reduce)
    times = seconds(times, size=mat.shape[1])
    freqs = np.asarray(freqs, dtype=float)
    if (
        freqs.ndim != 1
        or freqs.shape[0] != mat.shape[0]
        or not np.isfinite(freqs).all()
        or (freqs <= 0).any()
        or (np.diff(freqs) <= 0).any()
    ):
        raise ValueError("freqs must be strictly increasing positive Hz, with one value per data row")
    if measure == "itc" and (np.nanmin(mat) < -1e-12 or np.nanmax(mat) > 1 + 1e-12):
        raise ValueError("ITC values must be fractions between 0 and 1")
    sig = None
    if sig_mask is not None:
        raw_sig = np.asarray(sig_mask)
        if raw_sig.shape != mat.shape:
            raise ValueError(f"sig_mask shape {raw_sig.shape} must match data shape {mat.shape}")
        if raw_sig.dtype.kind == "b":
            sig = raw_sig
        elif np.issubdtype(raw_sig.dtype, np.number) and np.isin(raw_sig, [0, 1]).all():
            sig = raw_sig.astype(bool)
        else:
            raise ValueError("sig_mask must be boolean or binary (0/1)")
    if vlim is None:
        if measure == "power":
            peak = np.ceil(np.nanmax(np.abs(mat)) * 10) / 10 or 1.0
            vlim = (-peak, peak)
        else:
            peak = np.ceil(np.nanmax(mat) * 100) / 100 or 1.0
            vlim = (0, peak)
    low, high = _limits(vlim)
    ax = new_ax(ax, mode="tfr", style=style)
    _validate_colorbar(ax, cax)
    active = apply_style(ax, style, mode="tfr")
    is_legacy = active.name == "legacy"
    default_tfr_cmap = TFR_CMAP["itc"] if measure == "itc" else (TFR_CMAP["power"] if is_legacy else active.cmap)
    artist = draw_tfr_mesh(
        ax,
        times,
        freqs,
        mat,
        shading=TFR_SHADING if min(mat.shape) > 1 else "auto",
        cmap=default_tfr_cmap if cmap is None else cmap,
        vmin=low,
        vmax=high,
        rasterized=True,
    )
    from matplotlib.ticker import NullFormatter, NullLocator

    ax.set_yscale("log")
    if len(freqs) > 1:
        ax.set_ylim(freqs[0], freqs[-1])
    y_ticks = [f for f in TFR_HZ_TICKS if freqs[0] <= f <= freqs[-1]]
    if not y_ticks:
        y_ticks = sorted({float(freqs[0]), float(freqs[-1])})
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(y_ticks, [f"{f:g}" for f in y_ticks])
    time_axis(ax, times, time_unit, mode="tfr", legacy=is_legacy, style=active)
    ax.set_ylabel(
        "Frequency (Hz)",
        fontproperties=house_font(6 if is_legacy else active.tick_size, legacy=is_legacy),
        color=active.ink,
        labelpad=2,
    )
    if times[0] <= 0 <= times[-1]:
        zero_kw = (
            TFR_ZERO_LEGACY
            if is_legacy
            else dict(color=active.tfr_zero_color, lw=active.tfr_zero_lw, ls="--", zorder=2)
        )
        ax.axvline(0, **zero_kw)
    if sig is not None and sig.any():
        draw_tfr_mask_outline(ax, sig, times, freqs, color="black", lw=0.8)
    if cax is not None:
        label = "ITC" if measure == "itc" else (f"Power ({unit})" if unit else "Power")
        bar = ax.figure.colorbar(artist, cax=cax)
        style_colorbar(bar, vlim=None if active.name == "legacy" else (low, high), label=label)
    return ax


def plot_cluster_raster(
    values,
    *,
    times,
    channels,
    sig_mask=None,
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
    values : array-like, shape (n_channels, n_times)
        Prepared statistic/effect matrix. It is not subjected to a test,
        thresholding procedure or multiple-comparisons correction.
    times : array-like of float, shape (n_times,)
        Strictly increasing, equally spaced sample centers (at least two).
        Times are in seconds (times 单位为秒), not milliseconds.
    channels : sequence of str
        Unique channel labels in the supplied matrix's row order.
    sig_mask : array-like of bool | None
        Shape identical to values. True cells indicate significance in
        an externally computed result. The contour outlines the true cells.
    vlim : (float, float) | None
        Optional explicit lower and upper color limits. The default limits
        follow the displayed values, rounded up to 0.1 and symmetric except for F.
    display : {'full', 'masked'}
        Show all cells with an optional outline, or color only the true cells
        of a supplied significance mask. ``'masked'`` requires ``sig_mask``.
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
    ...                             times=[-0.1, 0, 0.1], channels=["Fz", "Cz"],
    ...                             sig_mask=[[False, True, True], [False, False, False]])
    """
    check_time_unit(time_unit)
    if statistic not in ("t", "F"):
        raise ValueError("statistic must be 't' (signed) or 'F'")
    mat = _real_matrix(values, "values")
    times = seconds(times, size=mat.shape[1])
    uniform_centers(times, name="times 单位为秒")
    if isinstance(channels, str):
        raise ValueError("channels must contain one unique string per matrix row")
    channels = tuple(channels)
    if (
        len(channels) != mat.shape[0]
        or not all(isinstance(ch, str) and ch for ch in channels)
        or (len(set(channels)) != len(channels))
    ):
        raise ValueError("channels must contain one unique string per matrix row")
    if display not in ("full", "masked"):
        raise ValueError("display must be 'full' or 'masked'")
    if sig_mask is None:
        if display == "masked":
            raise ValueError("display='masked' requires a significance mask")
        sig = np.zeros(mat.shape, dtype=bool)
    else:
        sig = np.asarray(sig_mask)
        if sig.shape != mat.shape or sig.dtype.kind != "b":
            raise ValueError("sig_mask must be boolean and have the same shape as values")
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

    is_legacy = active.name == "legacy"
    default_cluster_cmap = (
        CLUSTER_CMAP["F"] if statistic == "F" else (CLUSTER_CMAP["signed"] if is_legacy else active.cmap)
    )
    palette = colormaps.get_cmap(default_cluster_cmap if cmap is None else cmap)
    palette = palette.with_extremes(bad="white")
    artist = draw_cluster_raster(ax, mat, sig, display, times, palette, low, high, legacy=is_legacy)
    ytick_size = 5.0 if is_legacy else max(5.5, active.tick_size)
    n_ch = len(channels)
    if not is_legacy and n_ch > 20:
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
    time_axis(ax, times, time_unit, mode="cluster", legacy=is_legacy, style=active)
    ax.set_ylabel("Channel", fontproperties=house_font(active.font_size, legacy=is_legacy), color=active.ink)
    if cax is not None:
        bar = ax.figure.colorbar(artist, cax=cax)
        if is_legacy:
            style_colorbar(bar, size=5)
        else:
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


def plot_psd(
    freqs,
    psd,
    *,
    sem=None,
    labels=None,
    bands=None,
    fmin=None,
    fmax=None,
    db=True,
    unit=None,
    ax=None,
    style=None,
):
    """Draw 1-D power spectral density curve(s) with optional SEM ribbons and canonical band shading.

    Parameters
    ----------
    freqs : array-like of float, shape (n_freqs,)
        Strictly increasing non-negative frequencies in Hz.
    psd : array-like of float, shape (n_freqs,) or (n_curves, n_freqs)
        Prepared PSD values. When ``db=True`` and all finite values are strictly
        positive, values are converted via ``10 * log10(psd)``; if negative values
        are already present, values are treated as already in dB.
    sem : array-like of float | None
        Optional standard error matching ``psd`` shape for shaded uncertainty bands.
    labels : sequence of str | None
        Optional curve labels for the legend.
    bands : dict[str, tuple[float, float]] | sequence[tuple[str, float, float]] | bool | None
        Canonical frequency bands to shade. Pass ``True`` for Delta/Theta/Alpha/Beta/Gamma,
        or a dict/sequence of ``(name, lo_hz, hi_hz)``.
    fmin, fmax : float | None
        Optional frequency display limits in Hz.
    db : bool, default True
        Whether to display power in decibels (dB) or linear units.
    unit : str | None
        Optional y-axis unit string (defaults to ``'dB'`` when ``db=True`` else ``'µV²/Hz'``).
    ax : matplotlib.axes.Axes | None
        Target axes, or None to create one.
    style : brainplot.Style | str | None
        Per-call style or preset.
    """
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
    if sem is not None:
        sem_arr = np.asarray(sem, dtype=float)
        sem_2d = sem_arr[None, :] if sem_arr.ndim == 1 else sem_arr
        if sem_2d.shape != psd_2d.shape or not np.isfinite(sem_2d).all() or (sem_2d < 0).any():
            raise ValueError("sem must be non-negative finite and match psd shape")

    n_curves = psd_2d.shape[0]
    if labels is not None:
        if isinstance(labels, str):
            labels = [labels]
        labels = list(labels)
        if len(labels) != n_curves:
            raise ValueError(f"labels length ({len(labels)}) must match number of PSD curves ({n_curves})")

    lo_f = float(freqs_arr[0]) if fmin is None else float(fmin)
    hi_f = float(freqs_arr[-1]) if fmax is None else float(fmax)
    if not np.isfinite([lo_f, hi_f]).all() or lo_f >= hi_f:
        raise ValueError("fmin/fmax must be finite with fmin < fmax")
    keep = (freqs_arr >= lo_f) & (freqs_arr <= hi_f)
    if keep.sum() < 2:
        raise ValueError("fmin/fmax window must contain at least 2 frequency bins")
    f_plot = freqs_arr[keep]
    y_raw = psd_2d[:, keep]
    e_raw = sem_2d[:, keep] if sem_2d is not None else None

    already_db = bool(db and np.nanmin(y_raw) <= 0)
    if db and not already_db:
        eps = 1e-30
        y_plot = 10.0 * np.log10(np.maximum(y_raw, eps))
        if e_raw is not None:
            y_lo = 10.0 * np.log10(np.maximum(y_raw - e_raw, eps))
            y_hi = 10.0 * np.log10(np.maximum(y_raw + e_raw, eps))
        else:
            y_lo = y_hi = None
    else:
        y_plot = y_raw
        if e_raw is not None:
            y_lo = y_raw - e_raw
            y_hi = y_raw + e_raw
        else:
            y_lo = y_hi = None

    ax = new_ax(ax, mode="waveform", style=style)
    active = apply_style(ax, style)
    is_legacy = active.name == "legacy"
    palette = active.colors

    if bands is True:
        band_items = list(DEFAULT_PSD_BANDS)
    elif isinstance(bands, dict):
        band_items = [(str(k), float(v[0]), float(v[1])) for k, v in bands.items()]
    elif bands:
        band_items = [(str(b[0]), float(b[1]), float(b[2])) for b in bands]
    else:
        band_items = []

    for i in range(n_curves):
        color = palette[i % len(palette)]
        lbl = labels[i] if labels is not None else None
        ls = MULTI_CONDITION_DASHES[i % len(MULTI_CONDITION_DASHES)] if (not is_legacy and n_curves >= 4) else "-"
        ax.plot(f_plot, y_plot[i], color=color, lw=1.2 if is_legacy else active.linewidth, ls=ls, label=lbl, zorder=3)
        if y_lo is not None and y_hi is not None:
            ax.fill_between(
                f_plot, y_lo[i], y_hi[i], color=color, alpha=0.18 if is_legacy else active.sem_alpha, lw=0, zorder=2
            )

    ax.set_xlim(lo_f, hi_f)
    for b_idx, (b_name, b_lo, b_hi) in enumerate(band_items):
        x0 = max(b_lo, lo_f)
        x1 = min(b_hi, hi_f)
        if x1 <= x0:
            continue
        shade = "#E2E8F0" if b_idx % 2 == 0 else "#CBD5E1"
        ax.axvspan(x0, x1, color=shade, alpha=0.22, lw=0, zorder=0)
        ax.text(
            0.5 * (x0 + x1),
            0.98,
            b_name,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=5.5,
            color="#475569",
            zorder=4,
        )

    y_unit = unit if unit is not None else ("dB" if db else "µV²/Hz")
    ax.set_xlabel("Frequency (Hz)", fontproperties=house_font(legacy=is_legacy), labelpad=2)
    ax.set_ylabel(f"PSD ({y_unit})", fontproperties=house_font(legacy=is_legacy), labelpad=2)
    if labels is not None:
        ax.legend(frameon=False, fontsize=5.5, loc="upper right")
    return ax


def plot_psd_topomap(
    values,
    info,
    *,
    band_label=None,
    vlim=None,
    cmap=None,
    sensors=None,
    names=None,
    mask_params=None,
    highlight_channels=None,
    ax=None,
    cax=None,
    style=None,
):
    """Draw a scalp topomap for band-integrated PSD values."""
    from .topomap import plot_topomap

    vals = np.asarray(values, dtype=float)
    if vals.ndim != 1 or not np.isfinite(vals).all():
        raise ValueError("values must be a finite 1-D array with one value per EEG channel")
    if vlim is None:
        if np.min(vals) >= 0:
            hi = float(np.max(vals)) or 1.0
            vlim = (0.0, hi)
            default_cmap = "viridis"
        else:
            peak = float(np.max(np.abs(vals))) or 1.0
            vlim = (-peak, peak)
            default_cmap = "RdBu_r"
    else:
        low, high = _limits(vlim)
        vlim = (low, high)
        default_cmap = "RdBu_r" if low < 0 < high else "viridis"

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
    active = resolve_style(style)
    if cax is not None and ax.images:
        bar = ax.figure.colorbar(ax.images[-1], cax=cax)
        style_colorbar(bar, vlim=None if active.name == "legacy" else vlim, label=band_label or "Power")
    if band_label:
        ax.set_title(
            str(band_label),
            color=active.ink,
            fontproperties=house_font(6.5, legacy=(active.name == "legacy")),
            pad=3,
        )
    return ax
