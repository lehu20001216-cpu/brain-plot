"""ERP waveform primitives; importing this module does not configure Matplotlib."""

from collections.abc import Mapping
import warnings

import numpy as np

from .._inputs import require_voltage, scale_eeg, seconds
from .._house import (
    ERP_BAND,
    ERP_WINDOW,
    LEGEND_KW,
    MM,
    STYLE,
    common_sphere,
    cross_axes,
    data_ylim,
    format_tick_value,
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


def _root_figure(obj):
    """Return the root Matplotlib Figure for an Axes, SubFigure, or Figure."""
    fig = getattr(obj, "figure", obj)
    while getattr(fig, "figure", None) is not None and fig.figure is not fig:
        fig = fig.figure
    return fig


def _is_legacy_style(style_obj, *, legacy: bool | None = None) -> bool:
    """Resolve legacy rendering mode from an explicit flag or style attribute, with backwards-compatible fallback."""
    if legacy is not None:
        return bool(legacy)
    explicit = getattr(style_obj, "legacy", None)
    if explicit is not None:
        return bool(explicit)
    mode = getattr(style_obj, "mode", None)
    if mode is not None:
        return str(mode).strip().lower() == "legacy"
    return getattr(style_obj, "name", None) == "legacy"


def _normalize_significance_intervals(significance_mask, times) -> list[tuple[float, float]]:
    """Convert a 1D boolean mask or sequence of (t_start, t_end) pairs into time intervals (seconds)."""
    if significance_mask is None:
        return []
    ts = np.asarray(times, dtype=float) if times is not None else None
    t_lo = float(ts[0]) if ts is not None and ts.size > 0 else -np.inf
    t_hi = float(ts[-1]) if ts is not None and ts.size > 0 else np.inf

    # Distinguish sequence of (t0, t1) intervals from a 1D boolean/binary mask.
    if isinstance(significance_mask, (list, tuple)) and len(significance_mask) == 0:
        return []

    is_interval_seq = False
    if isinstance(significance_mask, (list, tuple)):
        first = significance_mask[0]
        if isinstance(first, (tuple, list, np.ndarray)) and len(first) == 2:
            is_interval_seq = True
    elif isinstance(significance_mask, np.ndarray) and significance_mask.ndim == 2 and significance_mask.shape[1] == 2:
        if significance_mask.dtype.kind != "b":
            is_interval_seq = True

    if is_interval_seq:
        intervals: list[tuple[float, float]] = []
        for item in significance_mask:
            if not isinstance(item, (tuple, list, np.ndarray)) or len(item) != 2:
                raise ValueError("Each significance_mask interval must be a (t_start, t_end) pair in seconds.")
            a, b = float(item[0]), float(item[1])
            if not (np.isfinite(a) and np.isfinite(b)) or a > b:
                raise ValueError(f"significance_mask interval ({a!r}, {b!r}) must be finite with t_start <= t_end.")
            if ts is not None and ts.size > 0:
                a_c = max(t_lo, a)
                b_c = min(t_hi, b)
                if a_c <= b_c:
                    intervals.append((a_c, b_c))
            else:
                intervals.append((a, b))
        return intervals

    arr = np.asarray(significance_mask)
    if arr.ndim != 1:
        raise ValueError(
            "significance_mask must be a 1D boolean mask matching times or a sequence of (t_start, t_end) tuples."
        )
    if arr.dtype.kind == "b":
        mask = arr
    elif np.issubdtype(arr.dtype, np.number) and np.isin(arr, [0, 1]).all():
        mask = arr.astype(bool)
    else:
        raise ValueError("1D significance_mask must contain boolean or binary (0/1) values.")
    if ts is None or mask.size != ts.size:
        raise ValueError(
            f"1D significance_mask length ({mask.size}) must match times length ({0 if ts is None else ts.size})."
        )
    if not mask.any():
        return []
    dt = float(np.median(np.diff(ts))) if ts.size > 1 else 0.01
    idx = np.flatnonzero(mask)
    splits = np.where(np.diff(idx) > 1)[0] + 1
    intervals = []
    for run in np.split(idx, splits):
        a = max(t_lo, float(ts[run[0]]) - 0.5 * dt)
        b = min(t_hi, float(ts[run[-1]]) + 0.5 * dt)
        intervals.append((a, b))
    return intervals


def draw_significance_mask_bar(
    ax,
    times,
    significance_mask,
    *,
    color: str = "#1E293B",
    lw: float = 2.4,
    y_frac: float = 0.04,
    zorder: float = 6.0,
):
    """Draw publication-grade horizontal significance bar(s) along the time axis without computing stats."""
    intervals = _normalize_significance_intervals(significance_mask, times)
    lines = []
    trans = ax.get_xaxis_transform()
    for a, b in intervals:
        if a == b:
            dt = float(np.median(np.diff(times))) if times is not None and len(times) > 1 else 0.005
            a, b = a - 0.25 * dt, b + 0.25 * dt
        ln = ax.plot(
            [a, b],
            [y_frac, y_frac],
            transform=trans,
            color=color,
            lw=lw,
            solid_capstyle="butt",
            zorder=zorder,
            label="_brainplot_sig_bar",
            clip_on=True,
            scalex=False,
            scaley=False,
        )[0]
        ln._brainplot_sig_bar = True
        lines.append(ln)
    return lines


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
    significance_mask=None,
    ax=None,
    subfig=None,
    style=None,
    legacy=None,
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

    if reduce not in (None, "mean"):
        raise ValueError("reduce must be None or 'mean'.")
    if polarity is not None and polarity not in ("negative_up", "positive_up"):
        raise ValueError("polarity must be 'negative_up' or 'positive_up'.")
    if invert_y is not None and not isinstance(invert_y, bool):
        raise ValueError("invert_y must be a boolean or None.")
    if ax is not None and subfig is not None:
        raise ValueError("Cannot specify both 'ax' and 'subfig'.")

    limits = default_labels = roi_names = None
    data_mod = (type(data).__module__ or "").split(".", 1)[0]
    is_mapping = isinstance(data, Mapping)
    is_mne_obj = False
    is_mne_mapping = False
    mne = None

    def _is_mne_evoked_like(obj):
        mod = (type(obj).__module__ or "").split(".", 1)[0]
        return mod == "mne"

    if is_mapping:
        vals = list(data.values())
        if vals:
            first_v = vals[0]
            if _is_mne_evoked_like(first_v) or (
                isinstance(first_v, list) and first_v and _is_mne_evoked_like(first_v[0])
            ):
                is_mne_mapping = True

    if is_mne_mapping or data_mod == "mne":
        import mne as _mne

        mne = _mne
        is_mne_obj = isinstance(data, (mne.Evoked, mne.BaseEpochs))

    if is_mne_mapping or is_mne_obj:
        if times is not None or info is not None:
            raise ValueError("MNE data supply times and info; do not override the time grid.")
        if unit not in (None, "V"):
            raise ValueError("MNE EEG data already use volts; omit unit or use 'V'.")
        scale = scale_eeg("V")
        if is_mne_mapping:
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
    elif is_mapping:
        if not data:
            raise ValueError("Condition mapping must not be empty.")
        if times is None:
            raise ValueError("Array input needs a sample grid in seconds (pass times=...).")
        if unit is None:
            raise ValueError("Array input needs an explicit EEG unit such as 'V' or 'uV'.")
        if isinstance(band, str) and band not in ("se", "ci95"):
            raise ValueError("String band must be 'se' or 'ci95'.")
        scale = scale_eeg(unit)
        ts = seconds(times)
        n_times = ts.size
        cond_names: list[str] = []
        cond_curves: list[np.ndarray] = []
        cond_limits: list[tuple[np.ndarray, np.ndarray] | None] = []
        for cond_name, val in data.items():
            if not isinstance(cond_name, str) or not cond_name.strip():
                raise ValueError("Condition keys must be non-empty strings.")
            if np.iscomplexobj(val):
                raise ValueError("ERP waveform amplitudes must be real.")
            arr = np.asarray(val, dtype=float)
            if arr.ndim == 1:
                if arr.size != n_times:
                    raise ValueError(
                        f"Condition {cond_name!r} length ({arr.size}) must match times length ({n_times})."
                    )
                if isinstance(band, str):
                    raise ValueError(
                        f"Condition {cond_name!r} needs a 2-D (n_observations, n_times) array for band={band!r}."
                    )
                cond_curves.append(arr * scale)
                cond_limits.append(None)
            elif arr.ndim == 2:
                if arr.shape[1] != n_times:
                    raise ValueError(
                        f"Condition {cond_name!r} time axis ({arr.shape[1]}) must match times length ({n_times})."
                    )
                if info is not None:
                    idx, ch_names = _array_channels(info, arr.shape[0], picks)
                    arr = arr[idx]
                    if roi_names is None:
                        roi_names = ch_names
                arr_s = arr * scale
                mean = arr_s.mean(axis=0)
                cond_curves.append(mean)
                if isinstance(band, str):
                    n_obs = arr_s.shape[0]
                    if n_obs < 2:
                        raise ValueError(f"Condition {cond_name!r} needs at least two observations for band={band!r}.")
                    se = arr_s.std(axis=0, ddof=1) / np.sqrt(n_obs)
                    if band == "ci95":
                        from scipy.stats import t as student_t

                        se = se * student_t.ppf(0.975, df=n_obs - 1)
                    cond_limits.append((mean - se, mean + se))
                else:
                    cond_limits.append(None)
            else:
                raise ValueError(
                    f"Condition {cond_name!r} must be 1-D (n_times,) or 2-D (n_obs, n_times); got shape {arr.shape}."
                )
            cond_names.append(cond_name)
        y = np.asarray(cond_curves, dtype=float)
        default_labels = cond_names
        limits = cond_limits if isinstance(band, str) else None
    else:
        if np.iscomplexobj(data):
            raise ValueError("ERP waveform amplitudes must be real.")
        raw = np.asarray(data, dtype=float)
        if raw.ndim == 1:
            raw = raw[np.newaxis, :]
        if raw.ndim != 2 or not raw.shape[0]:
            raise ValueError("Array data must be shaped (n_times,) or (n_series, n_times).")
        if times is None:
            raise ValueError("Array input needs a sample grid in seconds (pass times=...).")
        ts = seconds(times, size=raw.shape[-1])
        if unit is None:
            raise ValueError("Array input needs an explicit EEG unit such as 'V' or 'uV'.")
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

    if subfig is not None:
        from matplotlib.figure import SubFigure

        if not isinstance(subfig, SubFigure):
            raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
        ax = subfig.add_subplot(111)
    else:
        ax = new_ax(ax, mode="erp", style=style)
    theme = apply_style(ax, style, n_series=len(y))
    is_legacy = _is_legacy_style(theme, legacy=legacy)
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
    root_fig = _root_figure(ax)
    height_pt = ax.get_window_extent(renderer).height * 72 / root_fig.dpi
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
            root_fig,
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
            root_fig,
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
    if significance_mask is not None:
        draw_significance_mask_bar(ax, ts, significance_mask, color=theme.ink if not is_legacy else "#1E293B")
    return ax


def _pick_topo_eeg_instance(inst, picks):
    """Pick good EEG channels for topographic ERP layout (excluding non-EEG and info['bads'])."""
    if picks is None:
        ch_types = inst.get_channel_types()
        bads = set(inst.info["bads"])
        good_eeg = [name for name, ch_type in zip(inst.ch_names, ch_types) if ch_type == "eeg" and name not in bads]
        if not good_eeg:
            raise ValueError("No usable good EEG channels remain after excluding non-EEG and bad channels.")
        picked = inst.copy().pick(good_eeg)
    else:
        picked = _pick_instance(inst, picks)
    require_voltage(picked.info)
    return picked


def _project_scalp_positions(info):
    """Validate finite sensor montage coordinates on `info` and project to normalized 2D scalp coords."""
    import mne
    from mne.channels.layout import _find_topomap_coords

    if not isinstance(info, mne.Info) or not info["ch_names"]:
        raise ValueError("A non-empty mne.Info with EEG channel positions is required for topo_grid.")
    missing = []
    for ch in info["chs"]:
        loc = np.asarray(ch.get("loc", np.zeros(3))[:3], dtype=float)
        if not np.isfinite(loc).all() or float(np.linalg.norm(loc)) <= 1e-12:
            missing.append(ch["ch_name"])
    if missing:
        preview = ", ".join(missing[:6]) + (" ..." if len(missing) > 6 else "")
        raise ValueError(
            f"Missing or invalid montage sensor positions for EEG channel(s): {preview}. "
            "Attach a montage first, e.g. info.set_montage('standard_1020') or info.set_montage('biosemi64')."
        )
    sphere = common_sphere(info)
    pos_2d = np.asarray(
        _find_topomap_coords(info, picks=np.arange(len(info["ch_names"])), sphere=sphere),
        dtype=float,
    )
    if pos_2d.ndim != 2 or pos_2d.shape != (len(info["ch_names"]), 2) or not np.isfinite(pos_2d).all():
        raise ValueError(
            "Could not project EEG sensor positions into finite 2D scalp coordinates. "
            "Attach a valid montage with info.set_montage(...)."
        )
    radius = float(sphere[3])
    return pos_2d / radius, sphere


def _compute_topo_inset_boxes(xy_norm, avail_mm, fig_w_mm, fig_h_mm, target_aspect=1.35):
    """Compute guaranteed non-overlapping inset axis boxes inside `avail_mm = (x0, y0, w, h)`."""
    avail_x0, avail_y0, avail_w, avail_h = map(float, avail_mm)
    n_ch = len(xy_norm)
    cx0 = avail_x0 + 0.5 * avail_w
    cy0 = avail_y0 + 0.5 * avail_h
    r_head = 0.44 * min(avail_w, avail_h)

    pts = np.column_stack([cx0 + xy_norm[:, 0] * r_head, cy0 + xy_norm[:, 1] * r_head]).astype(float)
    gap_mm = max(0.6, min(1.6, 0.009 * min(avail_w, avail_h)))

    if n_ch == 1:
        bh = min(0.24 * avail_h, 24.0)
        bw = bh * target_aspect
    else:
        # Estimate a balanced inset height from typical nearest-neighbor spacing, then gently
        # separate any locally crowded pairs (e.g. peripheral P7/P9 on biosemi64) so dense
        # montages stay legible without shrinking the whole scalp to one tight outlier pair.
        dx_mat = np.abs(pts[:, 0:1] - pts[:, 0:1].T)
        dy_mat = np.abs(pts[:, 1:2] - pts[:, 1:2].T)
        pair_lim_mat = np.maximum((dx_mat - gap_mm) / target_aspect, dy_mat - gap_mm)
        np.fill_diagonal(pair_lim_mat, np.inf)
        nn_lims = np.min(pair_lim_mat, axis=1)
        target_bh = float(np.percentile(nn_lims, 25))
        # Cap box height based on montage density so sparse/dense montages look well-proportioned.
        density_cap = min(0.20 * avail_h, 22.0, 1.35 * np.sqrt((avail_w * avail_h * 0.42) / (n_ch * target_aspect)))
        bh = float(np.clip(target_bh, 2.2, max(2.2, density_cap)))
        bw = bh * target_aspect

        # Deterministic gentle repulsion pass to resolve local pairwise overlaps while preserving topology.
        need_x = bw + gap_mm
        need_y = bh + gap_mm
        for _ in range(80):
            moved = False
            for i in range(n_ch):
                for j in range(i + 1, n_ch):
                    dx = pts[j, 0] - pts[i, 0]
                    dy = pts[j, 1] - pts[i, 1]
                    ox = need_x - abs(dx)
                    oy = need_y - abs(dy)
                    if ox > 0.0 and oy > 0.0:
                        moved = True
                        if ox / target_aspect < oy:
                            sgn = 1.0 if dx >= 0 else -1.0
                            shift = 0.52 * ox * sgn
                            pts[i, 0] -= shift
                            pts[j, 0] += shift
                        else:
                            sgn = 1.0 if dy >= 0 else -1.0
                            shift = 0.52 * oy * sgn
                            pts[i, 1] -= shift
                            pts[j, 1] += shift
            if not moved:
                break

        # Final exact non-overlap safety clamp (guarantees zero overlap even on degenerate layouts).
        dx_f = np.abs(pts[:, 0:1] - pts[:, 0:1].T)
        dy_f = np.abs(pts[:, 1:2] - pts[:, 1:2].T)
        tri = np.triu_indices(n_ch, k=1)
        strict_lim = float(np.min(np.maximum((dx_f[tri] - 0.35) / target_aspect, dy_f[tri] - 0.35)))
        if strict_lim < bh:
            bh = max(0.5, strict_lim)
            bw = bh * target_aspect

    # Ensure every inset box plus head outline (nose & ears) fits strictly inside avail_mm.
    min_x = min(float(np.min(pts[:, 0] - 0.5 * bw)), cx0 - 1.07 * r_head)
    max_x = max(float(np.max(pts[:, 0] + 0.5 * bw)), cx0 + 1.07 * r_head)
    min_y = min(float(np.min(pts[:, 1] - 0.5 * bh)), cy0 - 1.03 * r_head)
    max_y = max(float(np.max(pts[:, 1] + 0.5 * bh)), cy0 + 1.11 * r_head)
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)
    scale = min(avail_w / span_x, avail_h / span_y) * 0.98
    if scale < 1.0:
        pts[:, 0] = cx0 + (pts[:, 0] - cx0) * scale
        pts[:, 1] = cy0 + (pts[:, 1] - cy0) * scale
        r_head *= scale
        bw *= scale
        bh *= scale
        min_x = min(float(np.min(pts[:, 0] - 0.5 * bw)), cx0 - 1.07 * r_head)
        max_x = max(float(np.max(pts[:, 0] + 0.5 * bw)), cx0 + 1.07 * r_head)
        min_y = min(float(np.min(pts[:, 1] - 0.5 * bh)), cy0 - 1.03 * r_head)
        max_y = max(float(np.max(pts[:, 1] + 0.5 * bh)), cy0 + 1.11 * r_head)

    # Center the bounding box inside avail_mm.
    shift_x = (avail_x0 + 0.5 * avail_w) - 0.5 * (min_x + max_x)
    shift_y = (avail_y0 + 0.5 * avail_h) - 0.5 * (min_y + max_y)
    cx_head = cx0 + shift_x
    cy_head = cy0 + shift_y
    pts[:, 0] += shift_x
    pts[:, 1] += shift_y

    boxes_mm = [
        (float(px - 0.5 * bw), float(py - 0.5 * bh), float(bw), float(bh)) for px, py in zip(pts[:, 0], pts[:, 1])
    ]
    boxes_fig = [[x0 / fig_w_mm, y0 / fig_h_mm, w / fig_w_mm, h / fig_h_mm] for x0, y0, w, h in boxes_mm]
    return boxes_fig, boxes_mm, (cx_head, cy_head, r_head), (bw, bh)


def _draw_head_outline(ax, style, *, legacy: bool | None = None):
    """Draw a clean 2D scalp head circle with nose and ear markers in normalized coordinates."""
    from matplotlib.patches import Circle

    edge = "#444444" if _is_legacy_style(style, legacy=legacy) else style.spine
    lw = max(0.6, style.axes_linewidth)
    head = Circle((0.0, 0.0), 1.0, fill=False, edgecolor=edge, linewidth=lw, alpha=0.5, zorder=1)
    ax.add_patch(head)
    # Nose triangle
    ax.plot([-0.08, 0.0, 0.08], [0.996, 1.09, 0.996], color=edge, linewidth=lw, alpha=0.5, zorder=1)
    # Left and right ear arcs
    theta = np.linspace(-0.35, 0.35, 25)
    ear_x = 1.0 + 0.055 * np.cos(theta * (np.pi / 0.7))
    ear_y = 0.14 * np.sin(theta * (np.pi / 0.7))
    ax.plot(ear_x, ear_y, color=edge, linewidth=lw, alpha=0.5, zorder=1)
    ax.plot(-ear_x, ear_y, color=edge, linewidth=lw, alpha=0.5, zorder=1)
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.10, 1.15)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


def render_erp_topo_grid(
    info,
    times,
    means,
    *,
    bands_err=None,
    labels=None,
    colors=None,
    linestyles=None,
    xlim=None,
    ylim=None,
    negative_up=False,
    windows=(),
    time_unit="ms",
    times_in_ms=False,
    title=None,
    figsize_mm=(180.0, 130.0),
    dpi=150,
    style=None,
    fig=None,
    subfig=None,
    ax=None,
    legacy=None,
):
    """Shared montage-aware 2D topographic ERP waveform grid renderer.

    Parameters
    ----------
    info : mne.Info
        Picked EEG channel metadata with valid montage positions.
    times : array-like, shape (n_times,)
        Time axis in seconds (or milliseconds when ``times_in_ms=True``).
    means : array-like, shape (n_series, n_channels, n_times)
        Grand-average ERP waveforms in µV.
    bands_err : sequence of (lo, hi) or None, optional
        Per-series uncertainty envelopes, each ``None`` or ``(lo_arr, hi_arr)``
        with shape ``(n_channels, n_times)`` in µV.
    """
    from matplotlib.axes import Axes
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure, SubFigure
    from .._style import resolve_style

    provided_targets = sum(x is not None for x in (fig, subfig, ax))
    if provided_targets > 1:
        raise ValueError("Specify at most one of 'fig', 'subfig', or 'ax'.")

    active_style = resolve_style(style)
    is_legacy = _is_legacy_style(active_style, legacy=legacy)
    ts = np.asarray(times, dtype=float)
    y_means = np.asarray(means, dtype=float)
    if y_means.ndim != 3:
        raise ValueError("means must have shape (n_series, n_channels, n_times).")
    n_series, n_ch, n_times = y_means.shape
    if n_ch != len(info["ch_names"]) or n_times != ts.size:
        raise ValueError("means shape must match (n_series, len(info.ch_names), len(times)).")

    xy_norm, sphere = _project_scalp_positions(info)

    lo_x, hi_x = (float(ts[0]), float(ts[-1])) if xlim is None else (float(xlim[0]), float(xlim[1]))
    if lo_x >= hi_x:
        raise ValueError("xlim must satisfy lo < hi.")

    if bands_err is None:
        bands_err = [None] * n_series
    if labels is None:
        labels = [f"Condition {i + 1}" for i in range(n_series)]
    if colors is None:
        colors = [active_style.colors[i % len(active_style.colors)] for i in range(n_series)]
    if linestyles is None:
        use_dash = (not is_legacy) and (n_series >= 4)
        linestyles = [
            MULTI_CONDITION_DASHES[i % len(MULTI_CONDITION_DASHES)] if use_dash else "-" for i in range(n_series)
        ]

    # Compute shared y-limits across all channels and uncertainty bands.
    if ylim is not None:
        y_lo, y_hi = float(ylim[0]), float(ylim[1])
        if y_lo >= y_hi:
            raise ValueError("ylim must satisfy ymin < ymax.")
    else:
        lo_vals = [float(np.min(y_means))]
        hi_vals = [float(np.max(y_means))]
        for b in bands_err:
            if b is not None:
                lo_vals.append(float(np.min(b[0])))
                hi_vals.append(float(np.max(b[1])))
        raw_lo, raw_hi = min(lo_vals), max(hi_vals)
        span = max(raw_hi - raw_lo, 1e-3)
        pad = 0.08 * span
        y_lo = min(raw_lo - pad, 0.0) if raw_lo <= 0 <= raw_hi else raw_lo - pad
        y_hi = max(raw_hi + pad, 0.0) if raw_lo <= 0 <= raw_hi else raw_hi + pad
        # Round to a clean step for legible shared scale ticks.
        raw_step = (y_hi - y_lo) / 4.0
        mag = 10.0 ** np.floor(np.log10(max(raw_step, 1e-6)))
        norm_step = raw_step / mag
        step = (1.0 if norm_step <= 1.5 else 2.0 if norm_step <= 3.0 else 5.0 if norm_step <= 7.0 else 10.0) * mag
        y_lo = float(np.floor(y_lo / step) * step)
        y_hi = float(np.ceil(y_hi / step) * step)
        if y_lo == y_hi:
            y_lo, y_hi = y_lo - 1.0, y_hi + 1.0

    w_mm, h_mm = float(figsize_mm[0]), float(figsize_mm[1])
    container = None
    host_ax = None
    if ax is not None:
        if not isinstance(ax, Axes):
            raise TypeError("ax must be a matplotlib.axes.Axes.")
        host_ax = ax
        root_fig = _root_figure(ax)
        pos_box = ax.get_position()
        fig_w_in, fig_h_in = root_fig.get_size_inches()
        w_mm = max(25.0, float(pos_box.width * fig_w_in) / MM)
        h_mm = max(25.0, float(pos_box.height * fig_h_in) / MM)
        ax.set_axis_off()
    elif subfig is not None:
        if not isinstance(subfig, SubFigure):
            raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
        container = subfig
        root_fig = _root_figure(subfig)
        fig_w_in, fig_h_in = root_fig.get_size_inches()
        rel = subfig.bbox_relative
        w_mm = max(25.0, float(rel.width * fig_w_in) / MM)
        h_mm = max(25.0, float(rel.height * fig_h_in) / MM)
    elif fig is None:
        fig = Figure(figsize=(w_mm * MM, h_mm * MM), dpi=dpi, facecolor=active_style.facecolor)
        FigureCanvasAgg(fig)
        container = fig
        root_fig = fig
    else:
        container = fig
        root_fig = _root_figure(fig)

    def _add_slot_axes(rect, *, zorder):
        if host_ax is not None:
            return host_ax.inset_axes(rect, zorder=zorder)
        return container.add_axes(rect, zorder=zorder)

    # Reserve margins for optional title (top) and shared legend (bottom).
    top_margin_mm = 9.0 if title else 3.5
    leg_cols = min(len(labels), 4) if labels else 1
    leg_rows = max(1, -(-len(labels) // leg_cols)) if labels else 0
    bottom_margin_mm = (5.0 + 4.5 * leg_rows) if labels else 3.5
    side_margin_mm = 4.0
    avail_mm = (
        side_margin_mm,
        bottom_margin_mm,
        max(20.0, w_mm - 2.0 * side_margin_mm),
        max(20.0, h_mm - top_margin_mm - bottom_margin_mm),
    )

    boxes_fig, boxes_mm, (cx_head, cy_head, r_head), (bw_mm, bh_mm) = _compute_topo_inset_boxes(
        xy_norm, avail_mm, w_mm, h_mm, target_aspect=1.35
    )

    layout_warnings = []
    if bh_mm < 4.0:
        msg = (
            f"topo_grid channel insets are {bh_mm:.1f} mm tall for {n_ch} channels on a "
            f"{w_mm:.0f}×{h_mm:.0f} mm canvas; increase figure width_mm/height_mm for more legible traces."
        )
        layout_warnings.append(msg)
        warnings.warn(msg, UserWarning, stacklevel=3)

    # 1. Background head outline Axes centered at (cx_head, cy_head) with radius r_head.
    head_half_x = 1.12 * r_head
    head_half_y_bot = 1.10 * r_head
    head_half_y_top = 1.15 * r_head
    head_rect = [
        (cx_head - head_half_x) / w_mm,
        (cy_head - head_half_y_bot) / h_mm,
        (2.0 * head_half_x) / w_mm,
        (head_half_y_bot + head_half_y_top) / h_mm,
    ]
    head_ax = _add_slot_axes(head_rect, zorder=0)
    head_ax.set_facecolor("none")
    _draw_head_outline(head_ax, active_style, legacy=is_legacy)

    # 2. Per-channel inset Axes.
    win_style = (
        ERP_WINDOW
        if is_legacy
        else dict(color=active_style.window_color, alpha=active_style.window_alpha, lw=0, zorder=0)
    )
    sem_alpha = ERP_BAND["alpha"] if is_legacy else active_style.sem_alpha
    lw_trace = float(np.clip(bh_mm * 0.065, 0.45, 0.95))
    ch_font_pt = float(np.clip(bh_mm * 0.42, 3.6, 6.2))
    font_kw = {"fontfamily": house_families(legacy=is_legacy), "color": active_style.ink}

    channel_axes = []
    legend_handles = []
    n_lines = 0
    for ch_idx, (ch_name, rect) in enumerate(zip(info["ch_names"], boxes_fig)):
        ax = _add_slot_axes(rect, zorder=2)
        ax.set_facecolor("none")
        ax._brainplot_topo_inset = True
        for start, end, _wlab in windows:
            ax.axvspan(start, end, **win_style)
        if lo_x <= 0.0 <= hi_x:
            ax.axvline(
                0.0, color=active_style.zero_v_color, lw=max(0.35, active_style.zero_v_lw * 0.6), ls="--", zorder=1
            )
        if y_lo <= 0.0 <= y_hi:
            ax.axhline(0.0, color=active_style.zero_h_color, lw=max(0.3, active_style.zero_h_lw * 0.6), zorder=1)
        for k in range(n_series):
            col = colors[k % len(colors)]
            ls = linestyles[k % len(linestyles)]
            band_k = None
            if bands_err[k] is not None:
                band_k = (bands_err[k][0][ch_idx], bands_err[k][1][ch_idx])
            ln = draw_waveform_trace(
                ax,
                ts,
                y_means[k, ch_idx],
                line_kw={"color": col, "ls": ls, "lw": lw_trace, "label": labels[k], "zorder": 3},
                band=band_k,
                fill_kw={"color": col, "alpha": sem_alpha, "lw": 0, "zorder": 2},
                band_first=True,
            )
            n_lines += 1
            if ch_idx == 0:
                legend_handles.append(ln)
        ax.set_xlim(lo_x, hi_x)
        ax.set_ylim(*((y_hi, y_lo) if negative_up else (y_lo, y_hi)))
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
        ax.text(
            0.03,
            0.96,
            ch_name,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=ch_font_pt,
            fontweight="bold",
            bbox={"boxstyle": "square,pad=0.06", "fc": active_style.facecolor, "ec": "none", "alpha": 1.0},
            clip_on=True,
            zorder=5,
            **font_kw,
        )
        channel_axes.append(ax)

    # 3. Shared scale reference Axes in the bottom-left corner (non-overlapping with channel insets).
    ref_w_mm = float(np.clip(0.14 * w_mm, 14.0, 24.0))
    ref_h_mm = float(np.clip(0.11 * h_mm, 10.0, 17.0))
    ref_x0 = side_margin_mm + 4.5
    ref_y0 = bottom_margin_mm + 4.5

    def _overlaps_any(rx0, ry0, rw, rh, pad=1.2):
        for bx0, by0, bw, bh in boxes_mm:
            if not (rx0 + rw + pad <= bx0 or bx0 + bw + pad <= rx0 or ry0 + rh + pad <= by0 or by0 + bh + pad <= ry0):
                return True
        return False

    for shrink in (1.0, 0.85, 0.72, 0.6):
        rw_try, rh_try = ref_w_mm * shrink, ref_h_mm * shrink
        if not _overlaps_any(ref_x0, ref_y0, rw_try, rh_try):
            ref_w_mm, ref_h_mm = rw_try, rh_try
            break
    else:
        ref_w_mm, ref_h_mm = ref_w_mm * 0.6, ref_h_mm * 0.6

    scale_ax = _add_slot_axes([ref_x0 / w_mm, ref_y0 / h_mm, ref_w_mm / w_mm, ref_h_mm / h_mm], zorder=3)
    scale_ax.set_facecolor(active_style.facecolor)
    scale_ax._brainplot_topo_scale = True
    for start, end, _wlab in windows:
        scale_ax.axvspan(start, end, **win_style)
    if lo_x <= 0.0 <= hi_x:
        scale_ax.axvline(0.0, color=active_style.zero_v_color, lw=active_style.zero_v_lw, ls="--", zorder=1)
    if y_lo <= 0.0 <= y_hi:
        scale_ax.axhline(0.0, color=active_style.zero_h_color, lw=active_style.zero_h_lw, zorder=1)
    scale_ax.set_xlim(lo_x, hi_x)
    scale_ax.set_ylim(*((y_hi, y_lo) if negative_up else (y_lo, y_hi)))
    scale_ax.spines["top"].set_visible(False)
    scale_ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        scale_ax.spines[side].set_color(active_style.spine)
        scale_ax.spines[side].set_linewidth(active_style.axes_linewidth)

    x_ticks_vals = [lo_x, 0.0, hi_x] if lo_x < 0.0 < hi_x else [lo_x, hi_x]
    scale_factor = 1.0 if times_in_ms else (1000.0 if time_unit == "ms" else 1.0)
    x_unit_lbl = "ms" if (times_in_ms or time_unit == "ms") else "s"
    scale_ax.set_xticks(x_ticks_vals)
    scale_ax.set_xticklabels(
        [format_tick_value(v * scale_factor) for v in x_ticks_vals],
        fontsize=4.8,
        fontfamily=house_families(legacy=is_legacy),
        color=active_style.muted,
    )
    y_ticks_vals = [y_lo, 0.0, y_hi] if y_lo < 0.0 < y_hi else [y_lo, y_hi]
    scale_ax.set_yticks(y_ticks_vals)
    scale_ax.set_yticklabels(
        [format_tick_value(v) for v in y_ticks_vals],
        fontsize=4.8,
        fontfamily=house_families(legacy=is_legacy),
        color=active_style.muted,
    )
    scale_ax.tick_params(length=1.8, width=0.45, pad=1.2, colors=active_style.muted)
    scale_ax.set_xlabel(f"Time ({x_unit_lbl})", fontsize=5.0, labelpad=1.2, **font_kw)
    pol_lbl = "−µV up" if negative_up else "+µV up"
    scale_ax.set_ylabel(f"µV ({pol_lbl})", fontsize=5.0, labelpad=1.2, **font_kw)

    # 4. Shared legend centered at the bottom.
    if legend_handles and labels:
        leg_target = host_ax if host_ax is not None else container
        leg_target.legend(
            legend_handles,
            list(labels),
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0 / h_mm),
            ncol=leg_cols,
            prop=house_font(active_style.legend_size if not is_legacy else STYLE["legend.fontsize"], legacy=is_legacy),
            **LEGEND_KW,
        )

    # 5. Optional title.
    if title:
        if host_ax is not None:
            host_ax.text(
                0.5,
                1.0 - 2.5 / h_mm,
                str(title),
                transform=host_ax.transAxes,
                ha="center",
                va="top",
                fontsize=active_style.title_size + 0.5,
                fontweight="bold",
                **font_kw,
            )
        else:
            container.text(
                0.5,
                1.0 - 2.5 / h_mm,
                str(title),
                ha="center",
                va="top",
                fontsize=active_style.title_size + 0.5,
                fontweight="bold",
                **font_kw,
            )

    return root_fig, {
        "channel_axes": channel_axes,
        "head_ax": head_ax,
        "scale_ax": scale_ax,
        "n_lines": n_lines,
        "ylim": (y_lo, y_hi),
        "xlim": (lo_x, hi_x),
        "sphere": sphere,
        "box_size_mm": (bw_mm, bh_mm),
        "warnings": layout_warnings,
    }


def _evoked_topo_groups(data, mne, picks, band):
    """Extract per-channel condition means and optional SE/CI95 bands from a Mapping of Evoked(s)."""
    if not data:
        raise ValueError("Provide at least one named Evoked condition.")
    tails = {"se", "ci95"}
    if isinstance(band, str) and band not in tails:
        raise ValueError("band must be 'se', 'ci95', or None for topo_grid.")
    if isinstance(band, str) and not any(isinstance(v, list) for v in data.values()):
        raise ValueError("An estimated band ('se' or 'ci95') requires a dict containing Evoked lists.")
    scale = scale_eeg("V")
    reference_times = reference_info = reference_names = None
    means_list, bands_list, group_names = [], [], []
    for name, value in data.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Each Evoked condition name must be a non-empty string.")
        values = value if isinstance(value, list) else [value]
        if not values or any(not isinstance(item, mne.Evoked) for item in values):
            raise TypeError(f"Condition {name!r} must contain an Evoked or a non-empty list of Evoked objects.")
        obs = []
        for evoked in values:
            picked = _pick_topo_eeg_instance(evoked, picks)
            ts = seconds(picked.times, size=picked.data.shape[-1])
            names = tuple(picked.ch_names)
            if reference_times is None:
                reference_times, reference_info, reference_names = ts, picked.info, names
            elif ts.shape != reference_times.shape or not np.allclose(ts, reference_times, rtol=0, atol=1e-12):
                raise ValueError(
                    "All Evoked objects must share the same sample grid; times are in seconds (times 单位为秒)."
                )
            elif names != reference_names:
                raise ValueError("All Evoked objects must have identical ordered EEG channels after picks.")
            obs.append(np.asarray(picked.data, dtype=float) * scale)
        arr = np.asarray(obs, dtype=float)  # (n_subj, n_ch, n_times)
        mean = arr.mean(axis=0)
        means_list.append(mean)
        group_names.append(name)
        if isinstance(band, str) and isinstance(value, list):
            n = len(arr)
            if n < 2:
                raise ValueError(f"Condition {name!r} needs at least two Evoked observations for band={band!r}.")
            se = arr.std(axis=0, ddof=1) / np.sqrt(n)
            if band == "ci95":
                from scipy.stats import t as student_t

                se = se * student_t.ppf(0.975, df=n - 1)
            bands_list.append((mean - se, mean + se))
        else:
            bands_list.append(None)
    return (
        reference_times,
        reference_info,
        np.asarray(means_list, dtype=float),
        group_names,
        bands_list if isinstance(band, str) else None,
    )


def plot_erp_topo_grid(
    data,
    *,
    times=None,
    info=None,
    picks=None,
    unit=None,
    labels=None,
    band=None,
    windows=None,
    polarity=None,
    invert_y=None,
    xlim=None,
    ylim=None,
    dash_redundancy=None,
    linestyles=None,
    time_unit="ms",
    title=None,
    figsize=None,
    ax=None,
    subfig=None,
    style=None,
    legacy=None,
):
    """Plot multi-condition ERP waveforms arranged at 2D scalp electrode coordinates."""
    check_time_unit(time_unit)
    from .._style import resolve_style

    if polarity is not None and polarity not in ("negative_up", "positive_up"):
        raise ValueError("polarity must be 'negative_up' or 'positive_up'.")
    if invert_y is not None and not isinstance(invert_y, bool):
        raise ValueError("invert_y must be a boolean or None.")

    bands_err = None
    default_labels = None
    data_mod = (type(data).__module__ or "").split(".", 1)[0]
    is_mapping = isinstance(data, Mapping)
    is_mne_obj = False
    mne = None
    if is_mapping or data_mod == "mne":
        import mne as _mne

        mne = _mne
        is_mne_obj = isinstance(data, (mne.Evoked, mne.BaseEpochs))

    if is_mapping or is_mne_obj:
        if times is not None or info is not None:
            raise ValueError("MNE data supply times and info; do not override the time grid (times 单位为秒).")
        if unit not in (None, "V"):
            raise ValueError(
                "MNE EEG data already use volts; omit unit or use 'V'; times 单位为秒 (times are in seconds)."
            )
        if is_mapping:
            ts, picked_info, means, default_labels, bands_err = _evoked_topo_groups(data, mne, picks, band)
        else:
            if isinstance(data, mne.BaseEpochs):
                picked_ep = _pick_topo_eeg_instance(data, picks)
                ev = picked_ep.average(picks=picked_ep.ch_names)
            else:
                ev = _pick_topo_eeg_instance(data, picks)
            if band is not None:
                raise ValueError("An estimated band ('se' or 'ci95') requires a dict containing Evoked lists.")
            ts = seconds(ev.times, size=ev.data.shape[-1])
            picked_info = ev.info
            means = (np.asarray(ev.data, dtype=float) * scale_eeg("V"))[np.newaxis, :, :]
            default_labels = [ev.comment] if ev.comment else ["ERP"]
    else:
        if np.iscomplexobj(data):
            raise ValueError("ERP waveform amplitudes must be real.")
        import mne as _mne

        mne = _mne
        if info is None or not isinstance(info, mne.Info):
            raise ValueError("Array input for topo_grid requires an mne.Info with montage positions.")
        if times is None:
            raise ValueError("Array input needs a sample grid in seconds (times 单位为秒).")
        if unit is None:
            raise ValueError("Array input needs an explicit EEG unit such as 'V' or 'uV'.")
        raw = np.asarray(data, dtype=float)
        if raw.ndim == 2:
            raw = raw[np.newaxis, :, :]
        if raw.ndim != 3 or not raw.shape[0]:
            raise ValueError(
                "Array data for topo_grid must have shape (n_channels, n_times) or (n_conds, n_channels, n_times)."
            )
        ts = seconds(times, size=raw.shape[-1])
        scale = scale_eeg(unit)
        if picks is None:
            if raw.shape[1] != len(info["ch_names"]):
                raise ValueError(
                    f"Array data channel count ({raw.shape[1]}) must match len(info['ch_names']) ({len(info['ch_names'])})."
                )
            ch_types = info.get_channel_types()
            bads = set(info["bads"])
            idx = [i for i, (n, t_) in enumerate(zip(info["ch_names"], ch_types)) if t_ == "eeg" and n not in bads]
            if not idx:
                raise ValueError("No usable good EEG channels remain after excluding non-EEG and bad channels.")
        else:
            idx, _ = _array_channels(info, raw.shape[1], picks)
        picked_info = mne.pick_info(info, idx, copy=True)
        means = raw[:, idx, :] * scale
        default_labels = [f"Condition {i + 1}" for i in range(means.shape[0])]
        if band is not None:
            raise ValueError("An estimated band ('se' or 'ci95') requires a dict containing Evoked lists.")

    if not np.isfinite(means).all():
        raise ValueError("ERP waveform values must be finite.")

    use_labels = [labels] if isinstance(labels, str) else (list(labels) if labels is not None else default_labels)
    if len(use_labels) != means.shape[0] or any(not isinstance(s, str) for s in use_labels):
        raise ValueError("labels must contain one string per plotted condition.")

    window_list = _windows(windows, ts)
    active_style = resolve_style(style)
    if invert_y is not None:
        negative_up = bool(invert_y)
    elif polarity is not None:
        negative_up = polarity == "negative_up"
    else:
        negative_up = active_style.polarity == "negative_up"

    is_legacy = _is_legacy_style(active_style, legacy=legacy)
    n_series = means.shape[0]
    auto_dash = (not is_legacy) and (dash_redundancy is True or (dash_redundancy is None and n_series >= 4))
    if linestyles is not None:
        use_ls = list(linestyles)
    else:
        use_ls = [
            MULTI_CONDITION_DASHES[i % len(MULTI_CONDITION_DASHES)] if auto_dash else "-" for i in range(n_series)
        ]

    if figsize is not None:
        figsize_mm = (float(figsize[0]) / MM, float(figsize[1]) / MM)
    else:
        n_ch = len(picked_info["ch_names"])
        figsize_mm = (210.0, 165.0) if n_ch >= 64 else (180.0, 140.0)

    fig, _meta = render_erp_topo_grid(
        picked_info,
        ts,
        means,
        bands_err=bands_err,
        labels=use_labels,
        linestyles=use_ls,
        xlim=xlim,
        ylim=ylim,
        negative_up=negative_up,
        windows=window_list,
        time_unit=time_unit,
        times_in_ms=False,
        title=title,
        figsize_mm=figsize_mm,
        style=active_style,
        ax=ax,
        subfig=subfig,
        legacy=is_legacy,
    )
    return fig
