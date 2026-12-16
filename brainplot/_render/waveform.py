"""ERP waveform primitives; importing this module does not configure Matplotlib."""

from collections.abc import Mapping

import numpy as np

from .._inputs import require_voltage, scale_eeg, seconds
from .._house import (
    ERP_BAND,
    ERP_WINDOW,
    LEGEND_KW,
    STYLE,
    cross_axes,
    data_ylim,
    journal_l_axes,
    legend_room,
)
from .._tokens import MULTI_CONDITION_DASHES
from ._axes import (
    apply_style,
    check_time_unit,
    house_families,
    house_font,
    measure_on,
    new_ax,
    set_tick_fonts,
    time_axis,
)


def draw_waveform_trace(ax, x, y, *, line_kw=None, band=None, fill_kw=None, band_first=True):
    """Draw the shared one-series artist, preserving each caller's artist order."""
    if band is not None and band_first:
        ax.fill_between(x, band[0], band[1], **(fill_kw or {}))
    line = ax.plot(x, y, **(line_kw or {}))[0]
    if band is not None and not band_first:
        ax.fill_between(x, band[0], band[1], **(fill_kw or {}))
    return line


def _pick_instance(inst, picks):
    if picks is None:
        if set(inst.get_channel_types()) != {"eeg"}:
            raise ValueError("Mixed or non-EEG channels: provide picks selecting only EEG channels.")
        good = [name for name in inst.ch_names if name not in inst.info["bads"]]
        if not good:
            raise ValueError("No usable EEG channels remain; provide valid EEG picks.")
        picked = inst.copy().pick(good)
    else:
        picked = inst.copy().pick(picks)
    if not picked.ch_names or set(picked.get_channel_types()) != {"eeg"}:
        raise ValueError("picks must select one or more EEG channels (MNE EEG is in volts).")
    require_voltage(picked.info)
    return picked


def _evoked_trace(evoked, picks, reduce):
    evoked = _pick_instance(evoked, picks)
    if reduce not in (None, "mean"):
        raise ValueError("Evoked waveform reduce must be None or 'mean' (EEG ROI average).")
    ts = seconds(evoked.times, size=evoked.data.shape[-1])
    curve = np.asarray(evoked.data, dtype=float).mean(axis=0) * scale_eeg("V")
    return ts, tuple(evoked.ch_names), curve


def _evoked_groups(data, mne, picks, reduce, band):
    if not data:
        raise ValueError("Provide at least one named Evoked condition.")
    tails = {"se", "ci95"}
    if isinstance(band, str) and band not in tails:
        raise ValueError("band must be 'se', 'ci95', None, or precomputed values.")
    output, limits, group_names = [], [], []
    if isinstance(band, str) and not any(isinstance(v, list) for v in data.values()):
        raise ValueError("An estimated band ('se' or 'ci95') requires a dict containing Evoked lists.")
    reference_times = reference_names = None
    for name, value in data.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Each Evoked condition name must be a non-empty string.")
        values = value if isinstance(value, list) else [value]
        if not values or any(not isinstance(item, mne.Evoked) for item in values):
            raise TypeError(f"Condition {name!r} must contain an Evoked or a non-empty list of Evoked objects.")
        curves = []
        for evoked in values:
            ts, names, curve = _evoked_trace(evoked, picks, reduce)
            if reference_times is None:
                reference_times, reference_names = ts, names
            elif ts.shape != reference_times.shape or not np.allclose(ts, reference_times, rtol=0, atol=1e-12):
                raise ValueError(
                    "All Evoked objects must share the same sample grid; times are in seconds (times 单位为秒)."
                )
            elif names != reference_names:
                raise ValueError("All Evoked objects must have identical ordered EEG channels after picks.")
            curves.append(curve)
        observations = np.asarray(curves)
        group_names.append(name)
        mean = observations.mean(axis=0)
        output.append(mean)
        if isinstance(band, str) and isinstance(value, list):
            n = len(observations)
            if n < 2:
                raise ValueError(f"Condition {name!r} needs at least two Evoked observations for band={band!r}.")
            se = observations.std(axis=0, ddof=1) / np.sqrt(n)
            if band == "ci95":
                from scipy.stats import t as student_t

                se = se * student_t.ppf(0.975, df=n - 1)
            limits.append((mean - se, mean + se))
        else:
            limits.append(None)
    return reference_times, reference_names, np.asarray(output), group_names, limits if isinstance(band, str) else None


def _array_channels(info, n_rows, picks):
    if info is None:
        if picks is not None:
            raise ValueError("Provide MNE info to select array channels with picks.")
        return list(range(n_rows)), None
    from mne import channel_type

    names = list(info["ch_names"])
    if len(names) != n_rows:
        raise ValueError("With info, data must have one row per channel in info['ch_names'].")
    types = [channel_type(info, i) for i in range(n_rows)]
    if isinstance(picks, str) and picks == "eeg":
        idx = [i for i in range(n_rows) if types[i] == "eeg" and names[i] not in info["bads"]]
    elif picks is None:
        if set(types) != {"eeg"}:
            raise ValueError("Mixed or non-EEG channels: provide picks selecting only EEG channels.")
        idx = [i for i in range(n_rows) if names[i] not in info["bads"]]
    elif isinstance(picks, slice):
        idx = list(range(n_rows))[picks]
    else:
        keys = [picks] if isinstance(picks, (str, int, np.integer)) else list(picks)
        idx = []
        for key in keys:
            if isinstance(key, str):
                if key not in names:
                    raise ValueError(f"Unknown EEG channel {key!r}.")
                idx.append(names.index(key))
            elif isinstance(key, (int, np.integer)) and not isinstance(key, (bool, np.bool_)):
                k = int(key)
                if not -n_rows <= k < n_rows:
                    raise ValueError(f"EEG channel index {k} is outside the data.")
                idx.append(k % n_rows)
            else:
                raise ValueError("Array picks must be EEG channel names, integer indices or a slice.")
    if not idx or len(set(idx)) != len(idx) or any(types[i] != "eeg" for i in idx):
        raise ValueError("picks must select unique EEG channels.")
    return idx, [names[i] for i in idx]


def _precomputed(band, y, scale):
    def as_matrix(raw):
        arr = np.asarray(raw, dtype=float)
        if y.shape[0] == 1 and arr.ndim == 1:
            arr = arr[np.newaxis, :]
        if arr.shape != y.shape or not np.isfinite(arr).all():
            raise ValueError("Precomputed band must have one finite value per plotted series and sample.")
        return arr * scale

    if band is None:
        return None
    if isinstance(band, str):
        raise ValueError("An estimated band ('se' or 'ci95') requires a dict of Evoked lists.")
    if isinstance(band, tuple) and len(band) == 2:
        lo, hi = map(as_matrix, band)
        if np.any(lo > hi):
            raise ValueError("Precomputed band lower bounds must not exceed upper bounds.")
        return lo, hi
    err = as_matrix(band)
    if np.any(err < 0):
        raise ValueError("Precomputed symmetric band errors must be non-negative.")
    return y - err, y + err


def _windows(windows, x):
    if windows is None:
        return []
    out = []
    for window in windows:
        if len(window) not in (2, 3):
            raise ValueError("Each window needs (start, stop[, label]); times are in seconds (times 单位为秒).")
        a, b = seconds(window[:2], size=2, name="windows")
        if a < x[0] or b > x[-1]:
            raise ValueError("Windows must fit the sample grid; times are in seconds (times 单位为秒).")
        out.append((a, b, None if len(window) == 2 else str(window[2])))
    return out


def plot_erp_waveform(
    data,
    *,
    times=None,
    info=None,
    picks=None,
    reduce=None,
    unit=None,
    labels=None,
    band=None,
    windows=None,
    polarity=None,
    invert_y=None,
    dash_redundancy=None,
    linestyles=None,
    legend_loc=None,
    time_unit="ms",
    roi_label=True,
    ax=None,
    style=None,
):
    """Plot ERP waveform lines and optional uncertainty on one Axes.

    Parameters
    ----------
    data : mne.Evoked, mne.BaseEpochs, mapping, or array-like
        An Evoked gives one mean waveform over its selected EEG channels.
        Epochs requires `reduce="mean"` and is first averaged over epochs.
        A mapping (for example, a dict) maps condition names to Evoked objects or non-empty lists of
        Evoked objects. Each list item is one independent, equally weighted
        observation; `nave` does not weight the condition mean or band. All
        selected channels and sample times must match across conditions.
        Array data are shaped `(n_times,)` or `(n_series, n_times)`.
    times : array-like, optional
        Strictly increasing sample times for arrays; do not pass for MNE
        objects, which provide their own time grid.
        Times are in seconds (times 单位为秒). See ``time_unit`` for display.
    info : mne.Info, optional
        For arrays with channel rows, supply one channel per row. Do not
        pass it when `data` already contains MNE metadata.
    picks : str, int, array-like, or slice, optional
        Select EEG channels. For mixed channel types an explicit selection
        is required. Arrays need `info` to resolve these picks.
    reduce : {"mean", None}, optional
        Compute an EEG ROI mean. Mandatory for Epochs; Evoked already
        averages the selected ROI. For arrays, the default retains each
        selected row, and "mean" averages selected rows into one series.
    unit : str, optional
        Physical unit of array input. Required for arrays. MNE objects
        naturally supply EEG values in volts. Output uses microvolts.
    labels : str or sequence of str, optional
        One legend label per plotted curve. Dict keys and array channel
        names (when provided) supply default labels.
    band : {"se", "ci95"}, array-like, tuple of array-like, or None, optional
        For each condition and time point, first average the selected
        channels within each Evoked. For a list of ``n`` independent Evoked
        objects, take the arithmetic mean of those ``n`` traces and compute
        ``SE = sample_sd / sqrt(n)``, using ``ddof=1``.
        ``"se"`` shades mean ± SE; ``"ci95"`` shades mean ±
        ``scipy.stats.t.ppf(0.975, df=n - 1) * SE``. The intervals
        are pointwise, not simultaneous or corrected across time. Both
        methods require two or more observations per list; a single Evoked
        in a mixed mapping is plotted without an estimated band.

        For precomputed bands, supply nonnegative symmetric half-widths as
        an array, or a ``(lower, upper)`` tuple of absolute bounds. Use the
        input amplitude unit (volts for MNE) and the shape of the final
        plotted series (rows follow plotting order; 1-D for one series is
        accepted). With None the means are plotted without a band.
    windows : iterable of tuple, optional
        ``(start, stop)`` or ``(start, stop, label)`` within the sample grid.
        Times are in seconds (times 单位为秒).
    polarity : {"negative_up", "positive_up"}, optional
        Direction of the physical EEG amplitude axis.
    time_unit : {"ms", "s"}, optional
        Display milliseconds (default) or seconds without changing the input
        time vector, windows, or plotted coordinates.
    ax : matplotlib.axes.Axes, optional
        Draw on this axes without clearing it; otherwise create one.
    style : str or Style, optional
        Override the current brainplot theme for this call.

    Returns
    -------
    matplotlib.axes.Axes
        The axes containing the waveform.

    Examples
    --------
    >>> import brainplot as bp
    >>> ax = bp.plot_erp_waveform([0, 2, 0], times=[-0.1, 0, 0.1],
    ...                           unit="uV", band=[0.1, 0.2, 0.1])

    >>> import mne
    >>> info = mne.create_info(["Cz"], sfreq=10, ch_types="eeg")
    >>> first = mne.EvokedArray([[0, 1e-6, 0]], info, tmin=-0.1)
    >>> second = mne.EvokedArray([[0, 2e-6, 0]], info, tmin=-0.1)
    >>> ax = bp.plot_erp_waveform({"Target": [first, second]}, band="ci95")
    """
    check_time_unit(time_unit)
    import mne

    if reduce not in (None, "mean"):
        raise ValueError("reduce must be None or 'mean'.")
    if polarity is not None and polarity not in ("negative_up", "positive_up"):
        raise ValueError("polarity must be 'negative_up' or 'positive_up'.")
    if invert_y is not None and not isinstance(invert_y, bool):
        raise ValueError("invert_y must be a boolean or None.")

    limits = default_labels = roi_names = None
    if isinstance(data, (Mapping, mne.Evoked, mne.BaseEpochs)):
        if times is not None or info is not None:
            raise ValueError("MNE data supply times and info; do not override the time grid (times 单位为秒).")
        if unit not in (None, "V"):
            raise ValueError(
                "MNE EEG data already use volts; omit unit or use 'V'; times 单位为秒 (times are in seconds)."
            )
        scale = scale_eeg("V")
        if isinstance(data, Mapping):
            ts, roi_names, y, default_labels, limits = _evoked_groups(data, mne, picks, reduce, band)
        else:
            if isinstance(data, mne.BaseEpochs):
                if reduce != "mean":
                    raise ValueError("Epochs waveform input requires reduce='mean' to average epochs.")
                selected = _pick_instance(data, picks)
                data = selected.average(picks=selected.ch_names)
                picks = data.ch_names
            ts, roi_names, curve = _evoked_trace(data, picks, reduce)
            y = curve[np.newaxis, :]
    else:
        if np.iscomplexobj(data):
            raise ValueError("ERP waveform amplitudes must be real.")
        raw = np.asarray(data, dtype=float)
        if raw.ndim == 1:
            raw = raw[np.newaxis, :]
        if raw.ndim != 2 or not raw.shape[0]:
            raise ValueError("Array data must be shaped (n_times,) or (n_series, n_times).")
        if times is None:
            raise ValueError("Array input needs a sample grid in seconds (times 单位为秒).")
        ts = seconds(times, size=raw.shape[-1])
        if unit is None:
            raise ValueError(
                "Array input needs an explicit EEG unit such as 'V' or 'uV'; times 单位为秒 (times are in seconds)."
            )
        scale = scale_eeg(unit)
        idx, default_labels = _array_channels(info, raw.shape[0], picks)
        y = raw[idx] * scale
        if reduce == "mean":
            roi_names = default_labels
            y = y.mean(axis=0, keepdims=True)
            default_labels = None
    if not np.isfinite(y).all():
        raise ValueError("ERP waveform values must be finite.")
    if limits is None:
        bounds = _precomputed(band, y, scale)
        limits = [None] * len(y) if bounds is None else list(zip(*bounds))
    labels = [labels] if isinstance(labels, str) else (list(labels) if labels is not None else default_labels)
    if labels is not None and (len(labels) != len(y) or any(not isinstance(s, str) for s in labels)):
        raise ValueError("labels must contain one string per plotted series.")
    window_list = _windows(windows, ts)

    ax = new_ax(ax, mode="erp", style=style)
    theme = apply_style(ax, style, n_series=len(y))
    is_legacy = theme.name == "legacy"
    font = {"fontfamily": house_families(legacy=is_legacy), "color": theme.ink}
    if roi_label and roi_names:
        if is_legacy:
            if not ax.get_title():
                ax.set_title(", ".join(roi_names), pad=11, fontsize=STYLE["axes.titlesize"], **font)
        else:
            ax.text(
                0.02,
                0.96,
                ", ".join(roi_names),
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=theme.title_size,
                fontweight="bold",
                **font,
            )
    if invert_y is not None:
        negative_up = bool(invert_y)
    elif polarity is not None:
        negative_up = polarity == "negative_up"
    else:
        negative_up = theme.polarity == "negative_up"

    win_style = ERP_WINDOW if is_legacy else dict(color=theme.window_color, alpha=theme.window_alpha, lw=0, zorder=0)
    for start, end, label in window_list:
        ax.axvspan(start, end, **win_style)
        if label:
            ax.text(
                (start + end) / 2,
                1.0 if is_legacy else 0.97,
                label,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom" if is_legacy else "top",
                fontsize=6.5 if is_legacy else max(6.0, theme.tick_size),
                fontweight="bold",
                **font,
            )
    low_env, high_env, series = [], [], []
    lw_use = 0.9 if is_legacy else theme.linewidth
    sem_alpha = ERP_BAND["alpha"] if is_legacy else theme.sem_alpha
    auto_dash = (not is_legacy) and (dash_redundancy is True or (dash_redundancy is None and len(y) >= 4))
    for i, curve in enumerate(y):
        color = theme.colors[i % len(theme.colors)]
        line_kw = {
            "color": color,
            "lw": lw_use,
            "label": labels[i] if labels else None,
        }
        if not is_legacy:
            line_kw["solid_capstyle"] = "round"
        if linestyles is not None:
            line_kw["ls"] = linestyles[i % len(linestyles)]
        elif theme.redundant:
            markers = ("o", "s", "^", "D", "P", "X")
            line_kw.update(
                ls=MULTI_CONDITION_DASHES[i % len(MULTI_CONDITION_DASHES)],
                marker=markers[i % len(markers)],
                markevery=max(1, len(ts) // 8),
                ms=3,
            )
        elif auto_dash:
            line_kw["ls"] = MULTI_CONDITION_DASHES[i % len(MULTI_CONDITION_DASHES)]
        draw_waveform_trace(
            ax, ts, curve, line_kw=line_kw, band=limits[i], fill_kw={"color": color, "alpha": sem_alpha, "lw": 0}
        )
        low, high = limits[i] if limits[i] is not None else (curve, curve)
        low, high = np.minimum(low, curve), np.maximum(high, curve)
        low_env.append(low)
        high_env.append(high)
        series.append(((high + low) / 2, (high - low) / 2))

    renderer = measure_on(ax)
    height_pt = ax.get_window_extent(renderer).height * 72 / ax.figure.dpi
    ylim = data_ylim(dict(enumerate(series)), height_pt, negative_up)
    lo, hi = ts[0], ts[-1]
    if labels and len(labels) > 1:
        use_top_strip = (not is_legacy) and (
            legend_loc == "top_strip" or (legend_loc is None and (len(labels) >= 4 or bool(window_list)))
        )
        if use_top_strip:
            legend = ax.legend(
                loc="lower left",
                bbox_to_anchor=(0.0, 1.02),
                ncol=min(len(labels), 4),
                prop=house_font(theme.legend_size),
                frameon=False,
                borderaxespad=0.0,
                handlelength=2.0,
                columnspacing=1.2,
                labelspacing=0.3,
            )
        elif legend_loc is not None:
            legend = ax.legend(
                loc=legend_loc,
                prop=house_font(theme.legend_size if not is_legacy else STYLE["legend.fontsize"]),
                frameon=False,
                **LEGEND_KW,
            )
        else:
            legend = ax.legend(
                loc="upper right",
                prop=house_font(theme.legend_size if not is_legacy else STYLE["legend.fontsize"]),
                frameon=STYLE["legend.frameon"],
                **LEGEND_KW,
            )
            if hi > lo:
                box = legend.get_window_extent(renderer).transformed(ax.transAxes.inverted())
                rooms = legend_room(series, ts, lo, hi, ylim, box.width, [w[:2] for w in window_list], 10 / height_pt)
                # Spec refuses an overlaid window in this strip. An in-memory
                # panel remains drawable: keep the measured right corner instead.
                if np.isfinite(rooms).any():
                    high = rooms[0] >= rooms[1]
                    need = min(box.height + 0.03, 0.95)
                    for _ in range(10):
                        free = legend_room(
                            series, ts, lo, hi, ylim, box.width, [w[:2] for w in window_list], 10 / height_pt
                        )[0 if high else 1]
                        if free >= need - 1e-3:
                            break
                        d = (need - free) * (ylim[1] - ylim[0]) / (1 - need)
                        ylim[1 if high else 0] += d if high else -d
                    legend.remove()
                    legend = ax.legend(
                        loc=("upper" if high != negative_up else "lower") + " right",
                        prop=house_font(theme.legend_size if not is_legacy else STYLE["legend.fontsize"]),
                        frameon=STYLE["legend.frameon"],
                        **LEGEND_KW,
                    )
        for text in legend.get_texts():
            text.set_color(theme.ink)

    if is_legacy and lo <= 0 <= hi and hi > lo:
        cross_axes(
            ax,
            ax.figure,
            lo,
            hi,
            ylim,
            negative_up,
            ts,
            np.min(low_env, axis=0),
            np.max(high_env, axis=0),
            scale=1000,
            ms_labels=time_unit == "ms",
            renderer=renderer,
            text_style=font,
        )
        set_tick_fonts(ax)
    elif not is_legacy:
        journal_l_axes(
            ax,
            ax.figure,
            lo,
            hi,
            ylim,
            negative_up,
            scale=1000,
            ms_labels=time_unit == "ms",
            renderer=renderer,
            text_style=font,
            ink=theme.ink,
            spine=theme.spine,
            muted=theme.muted,
            axes_linewidth=theme.axes_linewidth,
            tick_length=theme.tick_length,
            font_size=theme.font_size,
            zero_v_color=theme.zero_v_color,
            zero_v_lw=theme.zero_v_lw,
            zero_h_color=theme.zero_h_color,
            zero_h_lw=theme.zero_h_lw,
        )
        set_tick_fonts(ax)
    else:
        # Legacy windows that exclude the event cannot show a vertical axis at zero.
        ax.set_ylim(*(ylim[::-1] if negative_up else ylim))
        time_axis(ax, ts, time_unit, mode="tfr", legacy=True)
        ax.set_ylabel("Amplitude (µV)", fontproperties=house_font(6, legacy=True), labelpad=2)
    return ax
