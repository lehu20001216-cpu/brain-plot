"""ERP waveform primitives; importing this module does not configure Matplotlib."""

from collections.abc import Mapping
import warnings

import numpy as np
from matplotlib.colors import is_color_like

from .._color import tint
from .._inputs import require_voltage, scale_eeg, seconds
from .._house import (
    ERP_BAND,
    ERP_WINDOW,
    LEGEND_KW,
    MM,
    STYLE,
    cross_axes,
    data_ylim,
    format_tick_value,
    journal_l_axes,
    legend_room,
    row_major,
)
from .._parts import MPL_LINE, note, note_counts, part_looks, picked, tag, with_colors
from .._tokens import MULTI_CONDITION_DASHES, TWO_FACTOR_DASHES
from ._axes import (
    apply_style,
    check_time_unit,
    house_families,
    house_font,
    measure_on,
    new_ax,
    panel_name,
    set_tick_fonts,
    time_axis,
)


_ROI_SPOTS = {
    "upper left": (0.02, 0.96, "left", "top"),
    "upper right": (0.98, 0.96, "right", "top"),
    "lower left": (0.02, 0.04, "left", "bottom"),
    "lower right": (0.98, 0.04, "right", "bottom"),
    "above": (1.0, 1.02, "right", "bottom"),
}


def _place_roi_label(ax, text, renderer):
    """Keep the in-axes ROI label off the onset line and curves: left corner, right of onset, then above."""
    ab = ax.get_window_extent(renderer)
    curves = []
    for ln in ax.lines:
        if len(ln.get_xdata()) > 2:
            xy = ln.get_transform().transform(ln.get_xydata())
            curves.append(xy[np.isfinite(xy).all(axis=1)])
    lo, hi = ax.get_xlim()
    onset_px = ax.transData.transform((0.0, 0.0))[0] if lo < 0 < hi else None
    pad = 1.5 * _root_figure(ax).dpi / 72.0
    others = [t.get_window_extent(renderer) for t in ax.texts if t is not text and t.get_text().strip()]

    def _clear():
        b = text.get_window_extent(renderer)
        if onset_px is not None and b.x0 - pad < onset_px < b.x1 + pad:
            return False
        if b.x1 > ab.x1 or any(b.overlaps(o) for o in others):
            return False
        return not any(
            ((c[:, 0] > b.x0 - pad) & (c[:, 0] < b.x1 + pad) & (c[:, 1] > b.y0 - pad) & (c[:, 1] < b.y1 + pad)).any()
            for c in curves
        )

    if _clear():
        return
    if onset_px is not None:
        text.set_x((onset_px + 2.0 * pad - ab.x0) / ab.width)
        if _clear():
            return
    text.set(x=1.0, y=1.02, ha="right", va="bottom")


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
    two_factor=None,
    group_label=None,
    ylim=None,
    legend_loc=None,
    time_unit="ms",
    roi_label=True,
    roi_loc=None,
    legend=None,
    colors=None,
    band_alpha=None,
    band_label=None,
    window_color=None,
    window_alpha=None,
    significance_mask=None,
    significance_color=None,
    significance_lw=None,
    significance_y=None,
    compose=False,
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
    roi_label : bool or str, optional
        True shows the averaged channel names, a string shows that text, False hides it.
    roi_loc : {"upper left", "upper right", "lower left", "lower right", "above"}, optional
        Where the channel label goes; by default the first free place.
    legend : bool or str, optional
        False leaves the condition names out; a place such as ``"upper right"`` puts the key there (as ``legend_loc``).
    colors : sequence or mapping, optional
        One color per condition, in order or as ``{name: color}``.
    band_label : str, optional
        What a precomputed ``band`` is, e.g. ``"95% CI, within subjects"``; written into the automatic caption.
    band_alpha : float, optional
        Opacity of the uncertainty band, 0 to 1.
    window_color, window_alpha : color or list of colors, float, optional
        Colour of the time windows, one for all or one per window, and their opacity (0.2 for a colour of your own).
    significance_mask : array-like, optional
        Boolean mask over time, or ``(start, stop)`` intervals; drawn as a bar, not computed here.
    significance_color, significance_lw, significance_y : color, float, float, optional
        Colour, thickness in points and height (0 is the bottom of the panel, 1 the top) of that bar.

    Every part can also be styled or left out with ``parts=`` of ``bp.erp.waveform``: line, band, event_line,
    zero_line, window, window_label, significance, label (channel names) and legend.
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
    for name, value in (("band_alpha", band_alpha), ("window_alpha", window_alpha), ("significance_y", significance_y)):
        if value is not None and not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1; got {value!r}.")
    if band_label is not None and band is None:
        raise ValueError("band_label names the band; pass band= as well.")
    if isinstance(legend, str):
        legend, legend_loc = None, legend
    if roi_loc is not None and roi_loc not in _ROI_SPOTS:
        raise ValueError(f"roi_loc must be one of {sorted(_ROI_SPOTS)}; got {roi_loc!r}.")
    one_color = window_color is None or is_color_like(window_color)
    window_colors = [window_color] * len(window_list) if one_color else list(window_color)
    if len(window_colors) != len(window_list):
        raise ValueError(f"window_color needs one color per window ({len(window_list)}); got {len(window_colors)}.")

    if subfig is not None:
        from matplotlib.figure import SubFigure

        if not isinstance(subfig, SubFigure):
            raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
        ax = subfig.add_subplot(111)
    else:
        ax = new_ax(ax, mode="erp", style=style)
    theme = with_colors(apply_style(ax, style, n_series=len(y)), colors, labels or range(len(y)))
    is_legacy = _is_legacy_style(theme, legacy=legacy)
    look = part_looks("waveform", theme)
    font = {"fontfamily": house_families(legacy=is_legacy), "color": theme.ink}
    roi_text = roi_label if isinstance(roi_label, str) else (", ".join(roi_names) if roi_label and roi_names else "")
    roi_artist, roi_look = None, look("label", loc=roi_loc) if roi_text and not is_legacy else {}
    if roi_look and roi_look["loc"] not in (None, *_ROI_SPOTS):
        raise ValueError(f"label loc must be one of {sorted(_ROI_SPOTS)}; got {roi_look['loc']!r}.")
    if roi_text and roi_look is not None:
        if is_legacy:
            if not ax.get_title():
                ax.set_title(roi_text, pad=4 if compose else 11, fontsize=theme.tick_size, **font)
                ax._brainplot_keep_title = compose
        else:
            roi_artist = ax.text(
                0.02,
                0.96,
                roi_text,
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=roi_look["font_size"],
                fontweight=roi_look["font_weight"],
                **{**font, "color": roi_look["color"]},
            )
            tag("label", roi_artist)
    if invert_y is not None:
        negative_up = bool(invert_y)
    elif polarity is not None:
        negative_up = polarity == "negative_up"
    else:
        negative_up = theme.polarity == "negative_up"

    for i, ((start, end, label), own) in enumerate(zip(window_list, window_colors)):
        shade = look("window", base={"alpha": None}, color=own, alpha=window_alpha)
        if shade is not None:
            shade = picked(shade, i, len(window_list), "window")
            if shade["alpha"] is None:  # a colour of the caller's own at full strength would hide the curves
                shade["alpha"] = theme.window_alpha if shade["color"] == theme.window_color else 0.2
            tag("window", ax.axvspan(start, end, lw=0, zorder=0, **shade))
        name = look("window_label") if label else None
        if name is not None:
            text = ax.text(
                (start + end) / 2,
                0.97,
                label,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=name["font_size"],
                fontweight=name["font_weight"],
                **{**font, "color": name["color"]},
            )
            tag("window_label", text)
    low_env, high_env, series = [], [], []
    stroke = look("line")
    shade = look("band", alpha=band_alpha) if any(b is not None for b in limits) else None
    use_two_factor = (
        bool(two_factor)
        if two_factor is not None
        else (linestyles is None and colors is None and not theme.redundant and len(y) >= 4)
    )
    n_cond = (len(y) // 2 if len(y) % 2 == 0 else min(3, len(y))) if use_two_factor else len(theme.colors)
    auto_dash = dash_redundancy is True
    for i, curve in enumerate(y):
        color = (
            theme.colors[(i % n_cond) % len(theme.colors)] if use_two_factor else theme.colors[i % len(theme.colors)]
        )
        line_kw = {
            "color": color,
            "lw": theme.linewidth,
            "label": labels[i] if labels else None,
        }
        if not is_legacy:
            line_kw["solid_capstyle"] = "round"
        if linestyles is not None:
            line_kw["ls"] = linestyles[i % len(linestyles)]
        elif use_two_factor:
            if is_legacy:
                line_kw["ls"] = TWO_FACTOR_DASHES[(i // n_cond) % len(TWO_FACTOR_DASHES)]
            elif i >= n_cond:  # second factor: a lighter tint reads calmer than six tangled dash patterns
                line_kw["color"] = color = tint(color)
        elif theme.redundant:
            markers = ("o", "s", "^", "D", "P", "X")
            line_kw.update(
                ls=MULTI_CONDITION_DASHES[i % len(MULTI_CONDITION_DASHES)],
                marker=markers[i % len(markers)],
                markevery=max(1, len(ts) // 8),
                ms=3,
            )
        elif auto_dash:
            line_kw["ls"] = TWO_FACTOR_DASHES[i % len(TWO_FACTOR_DASHES)]
        own = {} if stroke is None else picked(stroke, i, len(y), "line")
        line_kw.update({MPL_LINE[k]: v for k, v in own.items() if v is not None})
        fill = None if shade is None else picked(shade, i, len(y), "band")
        if fill is not None and limits[i] is not None:
            fill = {"color": fill["color"] or line_kw["color"], "alpha": fill["alpha"], "lw": fill["linewidth"]}
            tag("band", ax.fill_between(ts, *limits[i], **fill))
        if stroke is not None:
            tag("line", ax.plot(ts, curve, **line_kw)[0])
        low, high = limits[i] if limits[i] is not None else (curve, curve)
        low, high = np.minimum(low, curve), np.maximum(high, curve)
        low_env.append(low)
        high_env.append(high)
        series.append(((high + low) / 2, (high - low) / 2))

    renderer = measure_on(ax)
    root_fig = _root_figure(ax)
    height_pt = ax.get_window_extent(renderer).height * 72 / root_fig.dpi
    if ylim is not None:
        ylim = [float(min(ylim)), float(max(ylim))]
    else:
        ylim = data_ylim(dict(enumerate(series)), height_pt, negative_up)
    lo, hi = ts[0], ts[-1]
    key = look("legend", show=legend, loc=legend_loc) if not compose and labels and len(labels) > 1 and stroke else None
    if key is not None:
        legend_loc = key["loc"]
        key_font = house_font(key["font_size"], legacy=is_legacy)
        use_top_strip = legend_loc in ("top_strip", "above") or (legend_loc is None and not is_legacy)
        if use_top_strip:
            ncol = key["ncol"] or min(len(labels), 3)
            legend = ax.legend(
                handles=row_major(ax.get_legend_handles_labels()[0], ncol),
                loc="lower left",
                bbox_to_anchor=(0.0, 1.05 if is_legacy else 1.02),
                ncol=ncol,
                prop=key_font,
                frameon=False,
                borderaxespad=0.0,
                handlelength=1.6,
                columnspacing=0.9,
                labelspacing=0.25,
                borderpad=0.4 if is_legacy else 0.0,
            )
        elif legend_loc is not None:
            legend = ax.legend(
                loc=legend_loc,
                ncol=key["ncol"] or 1,
                prop=key_font if not is_legacy else house_font(STYLE["legend.fontsize"]),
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
        tag("legend", legend)
        for text in legend.get_texts():
            text.set_color(key["color"])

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
            windows=[w[:2] for w in window_list],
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
            zero_lines=False,
        )
        for name, draw, there in (("zero_line", ax.axhline, True), ("event_line", ax.axvline, lo <= 0 <= hi)):
            rule = look(name) if there else None
            if rule is not None:
                tag(name, draw(0.0, zorder=1, **{MPL_LINE[k]: v for k, v in rule.items()}))
        set_tick_fonts(ax)
    else:
        # Legacy windows that exclude the event cannot show a vertical axis at zero.
        ax.set_ylim(*(ylim[::-1] if negative_up else ylim))
        time_axis(ax, ts, time_unit, mode="tfr", legacy=True)
        ax.set_ylabel("Amplitude (µV)", fontproperties=house_font(theme.tick_size, legacy=True), labelpad=2)
    if significance_mask is not None:
        base = {"color": "#1E293B"} if is_legacy else None
        bar = look("significance", base=base, color=significance_color, linewidth=significance_lw, y=significance_y)
        if bar is not None:
            bars = draw_significance_mask_bar(
                ax, ts, significance_mask, color=bar["color"], lw=bar["linewidth"], y_frac=bar["y"]
            )
            tag("significance", *bars)
            for ln in bars:
                ln.set_alpha(bar["alpha"])
            note("Bars along the time axis: time points marked as significant by the author's test.")
    if roi_artist is not None and roi_look["loc"] is not None:
        x, y, ha, va = _ROI_SPOTS[roi_look["loc"]]
        roi_artist.set(x=x, y=y, ha=ha, va=va)
    elif roi_artist is not None:
        _place_roi_label(ax, roi_artist, renderer)
    if group_label and compose and not is_legacy:
        panel_name(ax, group_label, size=theme.title_size, color=theme.ink)
    elif group_label:
        below_pt = 26.0 if not is_legacy else 10.0
        ax.annotate(
            str(group_label),
            (0.5, 0.0),
            xycoords="axes fraction",
            xytext=(0, -below_pt),
            textcoords="offset points",
            ha="center",
            va="top",
            fontproperties=house_font(theme.title_size, legacy=is_legacy),
            fontweight="bold",
            color=theme.ink,
        )
    if shade is not None:
        _note_band(data, band, band_label)
    return ax


def _note_band(data, band, band_label):
    """Say in the caption what the shading is and how many observations each curve averages."""
    known = {"se": "standard error of the mean", "ci95": "95% confidence interval of the mean, pointwise"}
    kind = known[band] if isinstance(band, str) else band_label
    note(f"Shading: {kind or 'interval supplied by the author (name it with band_label=)'}.")
    if isinstance(band, str) and isinstance(data, Mapping):
        note_counts({k: len(v) for k, v in data.items() if isinstance(v, (list, np.ndarray)) and len(v) > 1})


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


from ._scalp import (
    _compute_topo_inset_boxes,
    _draw_topo_grid_head_background,
    _place_topo_scale_axes,
    _project_scalp_positions,
    _resolve_topo_grid_canvas,
)


def _is_interactive_backend() -> bool:
    """Return True when the active Matplotlib backend is interactive (Jupyter widget / GUI window)."""
    import matplotlib

    be = str(matplotlib.get_backend() or "").lower()
    if not be:
        return False
    non_interactive = ("agg", "svg", "pdf", "ps", "cairo", "template", "pgf", "inline")
    # Note: 'module://ipympl.backend_nbagg' and 'widget'/'nbagg' are interactive.
    if any(tok in be for tok in ("ipympl", "widget", "nbagg")):
        return True
    if any(be == tok or be.endswith(tok) for tok in non_interactive):
        return False
    return True


def _attach_topo_grid_click_handler(
    root_fig,
    channel_axes,
    ch_names,
    ts,
    y_means,
    *,
    bands_err=None,
    labels=None,
    colors=None,
    linestyles=None,
    windows=(),
    negative_up=False,
    time_unit="ms",
    times_in_ms=False,
    style=None,
    legacy=None,
):
    """Connect button_press_event so clicking any channel inset pops up its full ERP waveform."""
    ch_ax_to_idx = {a: i for i, a in enumerate(channel_axes)}
    t_sec = ts / 1000.0 if times_in_ms else ts
    popups = []

    def _on_click(event):
        if event.inaxes not in ch_ax_to_idx:
            return None
        ch_idx = ch_ax_to_idx[event.inaxes]
        ch_name = ch_names[ch_idx]
        curves = y_means[:, ch_idx, :]
        band_arg = None
        if bands_err is not None and any(b is not None for b in bands_err):
            lo_list = [b[0][ch_idx] if b is not None else curves[k] for k, b in enumerate(bands_err)]
            hi_list = [b[1][ch_idx] if b is not None else curves[k] for k, b in enumerate(bands_err)]
            band_arg = (np.asarray(lo_list), np.asarray(hi_list))
        win_sec = (
            [(float(w[0]) / 1000.0, float(w[1]) / 1000.0, *w[2:]) for w in windows] if times_in_ms else list(windows)
        )
        zoom_ax = plot_erp_waveform(
            curves,
            times=t_sec,
            unit="uV",
            labels=list(labels) if labels is not None else None,
            band=band_arg,
            windows=win_sec or None,
            linestyles=list(linestyles) if linestyles is not None else None,
            polarity="negative_up" if negative_up else "positive_up",
            time_unit=time_unit,
            style=style,
            legacy=legacy,
        )
        zoom_fig = _root_figure(zoom_ax)
        zoom_ax.set_title(
            str(ch_name),
            fontproperties=house_font(style.title_size if style is not None else 7.0, legacy=bool(legacy)),
            fontweight="bold",
            pad=10,
        )
        zoom_fig._brainplot_zoom_channel = str(ch_name)
        popups.append(zoom_fig)
        root_fig._brainplot_last_popup = zoom_fig
        if _is_interactive_backend():
            try:
                zoom_fig.show()
            except Exception:
                pass
        return zoom_fig

    cid = root_fig.canvas.mpl_connect("button_press_event", _on_click)
    root_fig._brainplot_topo_click_cid = cid
    root_fig._brainplot_topo_popups = popups
    root_fig._brainplot_topo_click_callback = _on_click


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
    interactive=None,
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

    w_mm, h_mm, container, host_ax, root_fig, _add_slot_axes = _resolve_topo_grid_canvas(
        fig,
        subfig,
        ax,
        figsize_mm=figsize_mm,
        dpi=dpi,
        style=active_style,
    )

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
        xy_norm, avail_mm, w_mm, h_mm, target_aspect=1.55, min_box_mm=(14.0, 9.0)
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
    head_ax = _draw_topo_grid_head_background(
        _add_slot_axes,
        cx_head=cx_head,
        cy_head=cy_head,
        r_head=r_head,
        w_mm=w_mm,
        h_mm=h_mm,
        style=active_style,
        legacy=is_legacy,
    )

    # 2. Per-channel inset Axes.
    win_style = (
        ERP_WINDOW
        if is_legacy
        else dict(color=active_style.window_color, alpha=active_style.window_alpha, lw=0, zorder=0)
    )
    sem_alpha = ERP_BAND["alpha"] if is_legacy else active_style.sem_alpha
    lw_trace = float(np.clip(bh_mm * 0.065, 0.45, 0.95))
    ch_font_pt = 5.0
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
    scale_ax = _place_topo_scale_axes(
        _add_slot_axes,
        boxes_mm=boxes_mm,
        w_mm=w_mm,
        h_mm=h_mm,
        origin_x_mm=side_margin_mm + 4.5,
        origin_y_mm=bottom_margin_mm + 4.5,
        width_frac=0.14,
        width_bounds_mm=(14.0, 24.0),
        height_frac=0.11,
        height_bounds_mm=(10.0, 17.0),
        style=active_style,
    )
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

    # Sampling rarely ends on a round time: label the last tenth of a second inside the range.
    tenth = 100.0 if times_in_ms else 0.1
    x0_t, x1_t = np.ceil(lo_x / tenth - 0.05) * tenth, np.floor(hi_x / tenth + 0.05) * tenth
    if x0_t >= x1_t:
        x0_t, x1_t = lo_x, hi_x
    x_ticks_vals = [x0_t, 0.0, x1_t] if x0_t < 0.0 < x1_t else [x0_t, x1_t]
    scale_factor = 1.0 if times_in_ms else (1000.0 if time_unit == "ms" else 1.0)
    x_unit_lbl = "ms" if (times_in_ms or time_unit == "ms") else "s"
    scale_ax.set_xticks(x_ticks_vals)
    scale_ax.set_xticklabels(
        [format_tick_value(v * scale_factor) for v in x_ticks_vals],
        fontsize=active_style.tick_size,
        fontfamily=house_families(legacy=is_legacy),
        color=active_style.muted,
    )
    y_ticks_vals = [y_lo, 0.0, y_hi] if y_lo < 0.0 < y_hi else [y_lo, y_hi]
    scale_ax.set_yticks(y_ticks_vals)
    scale_ax.set_yticklabels(
        [format_tick_value(v) for v in y_ticks_vals],
        fontsize=active_style.tick_size,
        fontfamily=house_families(legacy=is_legacy),
        color=active_style.muted,
    )
    scale_ax.tick_params(length=1.8, width=0.45, pad=2.8, colors=active_style.muted)
    scale_ax.set_xlabel(f"Time ({x_unit_lbl})", fontsize=active_style.tick_size, labelpad=1.5, **font_kw)
    pol_lbl = "−µV up" if negative_up else "+µV up"
    scale_ax.set_ylabel(f"µV ({pol_lbl})", fontsize=active_style.tick_size, labelpad=1.5, **font_kw)
    from ._axes import avoid_corner_tick_overlap

    avoid_corner_tick_overlap(scale_ax, min_pad_px=0.5)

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
                fontsize=active_style.title_size,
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
                fontsize=active_style.title_size,
                fontweight="bold",
                **font_kw,
            )

    use_interactive = _is_interactive_backend() if interactive is None else bool(interactive)
    if use_interactive and channel_axes:
        _attach_topo_grid_click_handler(
            root_fig,
            channel_axes,
            list(info["ch_names"]),
            ts,
            y_means,
            bands_err=bands_err,
            labels=labels,
            colors=colors,
            linestyles=linestyles,
            windows=windows,
            negative_up=negative_up,
            time_unit=time_unit,
            times_in_ms=times_in_ms,
            style=active_style,
            legacy=is_legacy,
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
    size=None,
    ax=None,
    subfig=None,
    style=None,
    legacy=None,
    interactive=None,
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
    elif str(size).lower() == "full":
        figsize_mm = (180.0, 240.0)
    else:
        figsize_mm = (180.0, 180.0)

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
        interactive=interactive,
    )
    return fig
