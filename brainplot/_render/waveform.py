"""ERP waveform primitives; importing this module does not configure Matplotlib."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
import warnings

from matplotlib.ticker import MaxNLocator
import numpy as np

from .._guides import name_width_mm
from .._aliases import current_caller
from .._design import design_dashes, shown
from .._inputs import check_channels, check_mne_volts, parse_eeg_unit, require_voltage, scale_eeg, seconds
from .._masks import (
    check_multi_channel_picks,
    check_volts_array,
    ci_caption_text,
    ci_half_width,
    titled_windows,
    parse_ci_spec,
    resolve_mask,
    validate_combine,
    validate_picks,
)
from .._pipeline import _parse_axis_limits
from .._house import (
    LEGEND_KW,
    MM,
    data_ylim,
    names_apart,
    room_for_names,
    format_tick_value,
    journal_l_axes,
)
from .._parts import MPL_LINE, note, note_counts, part_looks, picked, resolve_linestyles, tag, with_colors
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
    styled_legend,
)


_ROI_SPOTS = {
    "upper left": (0.02, 0.96, "left", "top"),
    "upper right": (0.98, 0.96, "right", "top"),
    "lower left": (0.02, 0.04, "left", "bottom"),
    "lower right": (0.98, 0.04, "right", "bottom"),
    "above": (0.5, 1.02, "center", "bottom"),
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


def _normalize_significance_intervals(
    mask, times, *, alpha: float = 0.05
) -> tuple[list[tuple[float, float]], str | None]:
    """Convert a 1D boolean mask, ``(t_start, t_end)`` intervals, or MNE cluster result into intervals (seconds)."""
    if mask is None:
        return [], None
    ts = np.asarray(times, dtype=float) if times is not None else None
    t_lo = float(ts[0]) if ts is not None and ts.size > 0 else -np.inf
    t_hi = float(ts[-1]) if ts is not None and ts.size > 0 else np.inf
    n_t = int(ts.size) if ts is not None else 0
    resolved, caption = resolve_mask(mask, expected_shape=(n_t,), times=ts, alpha=alpha, allow_intervals=True)
    if resolved is None:
        return [], caption
    if isinstance(resolved, list):
        return resolved, caption
    if not resolved.any():
        return [], caption
    dt = float(np.median(np.diff(ts))) if ts is not None and ts.size > 1 else 0.01
    idx = np.flatnonzero(resolved)
    splits = np.where(np.diff(idx) > 1)[0] + 1
    intervals = []
    for run in np.split(idx, splits):
        a = max(t_lo, float(ts[run[0]]) - 0.5 * dt)
        b = min(t_hi, float(ts[run[-1]]) + 0.5 * dt)
        intervals.append((a, b))
    return intervals, caption


def draw_significance_mask_bar(
    ax,
    times,
    mask,
    *,
    alpha: float = 0.05,
    color: str = "#1E293B",
    lw: float = 2.4,
    y_frac: float = 0.04,
    zorder: float = 6.0,
):
    """Draw publication-grade horizontal significance bar(s) along the time axis without computing stats."""
    intervals, caption = _normalize_significance_intervals(mask, times, alpha=alpha)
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
    if caption is not None:
        note(caption)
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
        who = f"bp.{current_caller.get()}" if current_caller.get() else "bp.erp.waveform"
        validate_picks(inst, picks, caller=who)
        picked = inst.copy().pick(picks, exclude="bads")  # a bad channel stays only if picks names it
    if not picked.ch_names or set(picked.get_channel_types()) != {"eeg"}:
        raise ValueError("picks must select one or more EEG channels (MNE EEG is in volts).")
    require_voltage(picked.info)
    return picked


def _evoked_trace(evoked, picks, combine, *, scale=1e6, check_volts=True):
    validate_combine(combine)
    who = f"bp.{current_caller.get()}" if current_caller.get() else "bp.erp.waveform"
    check_multi_channel_picks(evoked, picks, combine, caller=who)
    evoked = _pick_instance(evoked, picks)
    if check_volts:
        check_mne_volts(evoked.data, who)
    ts = seconds(evoked.times, size=evoked.data.shape[-1])
    check_channels(evoked.data, evoked.ch_names, "Waveform")
    curve = np.asarray(evoked.data, dtype=float).mean(axis=0) * scale
    return ts, tuple(evoked.ch_names), curve


@dataclass
class _Curves:
    """What a waveform shows: a row of µV values per condition or channel."""

    times: np.ndarray
    values: np.ndarray
    names: Any = None  # of the rows
    limits: list | None = None  # lower and upper bound of each row, estimated from its observations
    channels: Any = None  # those averaged into the curves
    scale: float = 1.0  # from the unit of the input to µV
    unit_label: str = "µV"


def _limits_around(observations, ci, what):
    """Mean of the rows minus and plus the requested interval ('se', True, or confidence level in (0, 1))."""
    half = ci_half_width(observations, ci, what=what)
    mean = observations.mean(axis=0)
    return mean - half, mean + half


def _evoked_groups(data, mne, picks, combine, ci, *, scale=1e6, check_volts=True):
    if not data:
        raise ValueError("Provide at least one named Evoked condition.")
    ci_kind, _ = parse_ci_spec(ci)
    estimated = ci_kind in ("se", "ci")
    output, limits, group_names = [], [], []
    if estimated and not any(isinstance(v, list) for v in data.values()):
        raise ValueError("An estimated ci ('se', True, or confidence level) requires a dict containing Evoked lists.")
    reference_times = reference_names = None
    reference_bads: set[str] | None = None
    reference_cond: str | None = None
    for name, value in data.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Each Evoked condition name must be a non-empty string.")
        values = value if isinstance(value, list) else [value]
        if not values or any(not isinstance(item, mne.Evoked) for item in values):
            raise TypeError(f"Condition {name!r} must contain an Evoked or a non-empty list of Evoked objects.")
        curves = []
        for subj_i, evoked in enumerate(values):
            ts, names, curve = _evoked_trace(evoked, picks, combine, scale=scale, check_volts=check_volts)
            selected_bads = set(evoked.info.get("bads") or []) & set(names)
            if reference_times is None:
                reference_times, reference_names = ts, names
                reference_bads, reference_cond = selected_bads, name
            elif ts.shape != reference_times.shape or not np.allclose(ts, reference_times, rtol=0, atol=1e-12):
                raise ValueError("All Evoked objects must share the same sample grid; times are in seconds.")
            elif names != reference_names:
                raise ValueError("All Evoked objects must have identical ordered EEG channels after picks.")
            elif selected_bads != reference_bads:
                diff_bads = sorted(selected_bads ^ (reference_bads or set()))
                raise ValueError(
                    f"Condition {name!r} (subject {subj_i}) and {reference_cond!r} disagree on bad channels "
                    f"within selected picks (differing: {diff_bads}). "
                    "Interpolate bad channels, drop them from picks, or align info['bads']."
                )
            curves.append(curve)
        observations = np.asarray(curves)
        group_names.append(name)
        output.append(observations.mean(axis=0))
        if estimated and isinstance(value, list):
            what = f"Condition {name!r} needs at least two Evoked observations"
            limits.append(_limits_around(observations, ci, what))
        else:
            limits.append(None)
    return reference_times, reference_names, np.asarray(output), group_names, limits if estimated else None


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


def _precomputed(ci, y, scale):
    def as_matrix(raw):
        arr = np.asarray(raw, dtype=float)
        if y.shape[0] == 1 and arr.ndim == 1:
            arr = arr[np.newaxis, :]
        if arr.shape != y.shape or not np.isfinite(arr).all():
            raise ValueError("Precomputed ci must have one finite value per plotted series and sample.")
        return arr * scale

    ci_kind, _ = parse_ci_spec(ci)
    if ci_kind == "none":
        return None
    if ci_kind in ("se", "ci"):
        raise ValueError(
            "An estimated ci ('se', True, or confidence level) requires a dict of Evoked lists or 2-D arrays."
        )
    if isinstance(ci, tuple) and len(ci) == 2:
        lo, hi = map(as_matrix, ci)
        if np.any(lo > hi):
            raise ValueError("Precomputed ci lower bounds must not exceed upper bounds.")
        return lo, hi
    err = as_matrix(ci)
    if np.any(err < 0):
        raise ValueError("Precomputed symmetric ci errors must be non-negative.")
    return y - err, y + err


def _windows(windows, x, titles=None):
    norm = titled_windows(windows, titles)
    if norm is None:
        return []
    out = []
    for window in norm:
        if len(window) not in (2, 3):
            raise ValueError("Each window needs (start, stop[, label]); times are in seconds.")
        a, b = seconds(window[:2], size=2, name="mask_window")
        if a < x[0] or b > x[-1]:
            raise ValueError("Windows must fit the sample grid; times are in seconds.")
        out.append((a, b, None if len(window) == 2 else str(window[2])))
    return out


def _read_mne(data, picks, combine, ci, *, scale=1e6, check_volts=True):
    import mne

    if isinstance(data, Mapping):
        ts, channels, values, names, limits = _evoked_groups(
            data, mne, picks, combine, ci, scale=scale, check_volts=check_volts
        )
        return _Curves(ts, values, names, limits, channels, scale)
    if isinstance(data, mne.BaseEpochs):
        if combine != "mean":
            raise ValueError("Epochs waveform input requires combine='mean' to average epochs.")
        selected = _pick_instance(data, picks)
        data = selected.average(picks=selected.ch_names)
        picks = data.ch_names
    ts, channels, curve = _evoked_trace(data, picks, combine, scale=scale, check_volts=check_volts)
    return _Curves(ts, curve[np.newaxis, :], channels=channels, scale=scale)


def _read_conditions(data, ts, info, picks, ci, scale):
    """A mapping of arrays: a curve, or observations (channels with ``info``) in rows, per condition."""
    ci_kind, _ = parse_ci_spec(ci)
    estimated = ci_kind in ("se", "ci")
    channels, values, limits = None, [], []
    for name, value in data.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Condition keys must be non-empty strings.")
        if np.iscomplexobj(value):
            raise ValueError("ERP waveform amplitudes must be real.")
        arr = np.asarray(value, dtype=float)
        if arr.ndim not in (1, 2):
            raise ValueError(
                f"Condition {name!r} must be 1-D (n_times,) or 2-D (n_obs, n_times); got shape {arr.shape}."
            )
        if arr.shape[-1] != ts.size:
            size = "length" if arr.ndim == 1 else "time axis"
            raise ValueError(f"Condition {name!r} {size} ({arr.shape[-1]}) must match times length ({ts.size}).")
        if arr.ndim == 1 and estimated:
            raise ValueError(f"Condition {name!r} needs a 2-D (n_observations, n_times) array for ci={ci!r}.")
        if arr.ndim == 2 and info is not None:
            idx, names = _array_channels(info, arr.shape[0], picks)
            arr, channels = arr[idx], channels or names
        rows = np.atleast_2d(arr * scale)
        values.append(rows.mean(axis=0))
        if estimated:
            limits.append(_limits_around(rows, ci, f"Condition {name!r} needs at least two observations"))
    return _Curves(ts, np.asarray(values, dtype=float), list(data), limits or None, channels, scale)


def _read_rows(data, times, info, picks, combine, scale):
    """An array with a series per row."""
    raw = np.atleast_2d(np.asarray(data, dtype=float))
    ts = seconds(times, size=raw.shape[-1])
    idx, names = _array_channels(info, raw.shape[0], picks)
    if combine == "mean":
        return _Curves(ts, raw[idx].mean(axis=0, keepdims=True) * scale, channels=names, scale=scale)
    return _Curves(ts, raw[idx] * scale, names, scale=scale)


def _from_mne(data):
    """An MNE object, or a mapping of them or of lists of them."""
    if isinstance(data, Mapping):
        first = next(iter(data.values()), None)
        data = first[0] if isinstance(first, list) and first else first
    return (type(data).__module__ or "").split(".", 1)[0] == "mne"


def _read(data, *, times, info, picks, combine, unit, ci):
    """The curves in µV with their bounds."""
    validate_combine(combine)
    if isinstance(data, (list, tuple)) and data and (type(data[0]).__module__ or "").split(".", 1)[0] == "mne":
        who = f"bp.{current_caller.get()}" if current_caller.get() else "bp.erp.waveform"
        raise TypeError(
            f"{who}() takes a dict mapping condition names to Evoked objects, "
            'such as {"Face": ev1, "Car": ev2} (or {"Face": [ev_sub1, ev_sub2]} for multiple subjects); '
            f"got a {type(data).__name__} of {type(data[0]).__name__}."
        )
    who = f"bp.{current_caller.get()}" if current_caller.get() else "bp.erp.waveform"
    from .._inputs import check_flat_evoked_dict

    check_flat_evoked_dict(data, who)
    if _from_mne(data):
        if times is not None or info is not None:
            raise ValueError("MNE data supply times and info; do not override the time grid.")
        scale, unit_label, is_voltage = parse_eeg_unit(unit, is_evoked=True)
        curves = _read_mne(data, picks, combine, ci, scale=scale, check_volts=is_voltage)
        curves.unit_label = unit_label
    else:
        conditions = isinstance(data, Mapping)
        if conditions and not data:
            raise ValueError("Condition mapping must not be empty.")
        if not conditions:
            if np.iscomplexobj(data):
                raise ValueError("ERP waveform amplitudes must be real.")
            shape = np.shape(np.asarray(data, dtype=float))
            if len(shape) not in (1, 2) or len(shape) == 2 and not shape[0]:
                raise ValueError("Array data must be shaped (n_times,) or (n_series, n_times).")
        if times is None:
            raise ValueError("Array input needs a sample grid in seconds (pass times=...).")
        if unit is None:
            raise ValueError("Array input needs an explicit EEG unit such as 'V' or 'uV'.")
        who = f"bp.{current_caller.get()}" if current_caller.get() else "bp.erp.waveform"
        scale, unit_label, is_voltage = parse_eeg_unit(unit, is_evoked=False)
        if is_voltage and unit in ("V", "mV", "uV", "µV", "μV"):
            check_volts_array(data, unit, caller=who)
        if conditions:
            curves = _read_conditions(data, seconds(times), info, picks, ci, scale)
        else:
            curves = _read_rows(data, times, info, picks, combine, scale)
        curves.unit_label = unit_label
    if not np.isfinite(curves.values).all():
        raise ValueError("ERP waveform values must be finite.")
    if curves.limits is None:
        bounds = _precomputed(ci, curves.values, curves.scale)
        curves.limits = [None] * len(curves.values) if bounds is None else list(zip(*bounds))
    return curves


# ---------------------------------------------------------------- drawing


def _draw_windows(ax, windows, look, name_look, theme, font, span):
    """Shaded time windows with their names above, moved apart where they would touch."""
    panel_pt = ax.get_window_extent().width * 72 / _root_figure(ax).dpi
    middles = names_apart(windows, name_look["size"] if name_look else 0.0, panel_pt, span)[0]
    shade = look("window", base={"alpha": None}) if windows else None
    for i, (start, end, label) in enumerate(windows):
        if shade is not None:
            own = picked(shade, i, len(windows), "window")
            if own["alpha"] is None:  # a colour of the caller's own at full strength would hide the curves
                own["alpha"] = theme.window_alpha if own["color"] == theme.window_color else 0.2
            tag("window", ax.axvspan(start, end, lw=0, zorder=0, **own))
        if name_look and label:
            text = ax.text(
                middles[i],
                0.97,
                label,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=name_look["size"],
                fontweight=name_look["weight"],
                **{**font, "color": name_look["color"]},
            )
            tag("window_name", text)


def _styles_in_order(linestyles, names):
    """``linestyles=`` as one per curve: a list, one style for all, or ``{name_or_level: style}`` as in MNE."""
    return resolve_linestyles(linestyles, names)


def _line_kinds(n, theme, names, colors, linestyles, dash_redundancy):
    """How each curve is told apart from the others: dashes, and markers where the style asks for them."""
    if linestyles is not None:
        linestyles = _styles_in_order(linestyles, names)
        return [{"ls": linestyles[i % len(linestyles)]} for i in range(n)]
    if theme.redundant:
        markers, dashes = ("o", "s", "^", "D", "P", "X"), MULTI_CONDITION_DASHES
        return [{"ls": dashes[i % len(dashes)], "marker": markers[i % len(markers)], "ms": 3} for i in range(n)]
    if dash_redundancy is True:
        return [{"ls": TWO_FACTOR_DASHES[i % len(TWO_FACTOR_DASHES)]} for i in range(n)]
    return [{"ls": d} for d in design_dashes(names or range(n), theme.colors if colors is None else range(n))]


def _draw_curves(ax, curves, kinds, names, theme, stroke, shade):
    """The curves with their bands; returns the lowest and highest value of each at every time."""
    ts, n, reach = curves.times, len(curves.values), []
    for i, (curve, bounds, kind) in enumerate(zip(curves.values, curves.limits, kinds)):
        line = {
            "color": theme.colors[i % len(theme.colors)],
            "lw": theme.linewidth,
            "label": names[i] if names else None,
            "solid_capstyle": "round",
            **kind,
        }
        if "marker" in line:
            line["markevery"] = max(1, len(ts) // 8)
        own = {} if stroke is None else picked(stroke, i, n, "line")
        line |= {MPL_LINE[k]: v for k, v in own.items() if v is not None}
        low, high = bounds or (curve, curve)
        if bounds and shade is not None:
            fill = picked(shade, i, n, "band")
            look = {"color": fill["color"] or line["color"], "alpha": fill["alpha"], "lw": fill["edge_width"]}
            tag("band", ax.fill_between(ts, low, high, **look))
        if stroke is not None:
            tag("line", ax.plot(ts, curve, **line)[0])
        reach.append((np.minimum(low, curve), np.maximum(high, curve)))
    return reach


def _name_group(ax, name, theme, electrodes, renderer, inside):
    """The name of the panel: beside its letter in a combined figure, else below the axis."""
    if inside:
        title = panel_name(ax, name, size=theme.title_size, color=theme.ink)
        if electrodes and title.get_window_extent(renderer).overlaps(electrodes.get_window_extent(renderer)):
            electrodes.set(x=1.0, ha="right")
        return
    ax.annotate(
        str(name),
        (0.5, 0.0),
        xycoords="axes fraction",
        xytext=(0, -26.0),
        textcoords="offset points",
        ha="center",
        va="top",
        fontproperties=house_font(theme.title_size),
        fontweight="bold",
        color=theme.ink,
    )


def _axes_in(ax, subfig, style):
    """The axes to draw in: the caller's, those of the caller's SubFigure, or new ones."""
    if subfig is None:
        return new_ax(ax, mode="erp", style=style)
    from matplotlib.figure import SubFigure

    if not isinstance(subfig, SubFigure):
        raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
    return subfig.add_subplot(111)


def _draw_place(ax, where, look, font):
    """The electrodes the curves were recorded at; the caller moves the text to its place."""
    if look["loc"] not in (None, *_ROI_SPOTS):
        raise ValueError(f"name_loc must be one of {sorted(_ROI_SPOTS)}; got {look['loc']!r}.")
    own = {**font, "color": look["color"], "fontsize": look["size"], "fontweight": look["weight"]}
    text = ax.text(0.02, 0.96, where, transform=ax.transAxes, ha="left", va="top", **own)
    tag("name", text)
    return text


def _room_for(ax, ts, reach, names, renderer, negative_up):
    """Voltage limits that hold the curves, their bands, and the names of the windows above them."""
    box, dpi = ax.get_window_extent(renderer), _root_figure(ax).dpi
    width_pt, height_pt = (v * 72 / dpi for v in (box.width, box.height))
    centred = {i: ((high + low) / 2, (high - low) / 2) for i, (low, high) in enumerate(reach)}
    ylim = data_ylim(centred, height_pt, negative_up)
    if names is None:
        return ylim
    windows, size = names
    low, high = np.min([r[0] for r in reach], axis=0), np.max([r[1] for r in reach], axis=0)
    return room_for_names(ylim, ts, low, high, windows, size, (width_pt, height_pt), negative_up)


def _draw_significance(ax, ts, mask, look, alpha=0.05):
    from .._parts import notes as _notes

    n_before = len(_notes())
    bars = draw_significance_mask_bar(
        ax, ts, mask, alpha=alpha, color=look["color"], lw=look["width"], y_frac=look["y"]
    )
    tag("significance", *bars)
    for line in bars:
        line.set_alpha(look["alpha"])
    if len(_notes()) == n_before and bars:
        note("Bars along the time axis: time points marked as significant by the author's test.")


def _draw_waveform_guides(ax, ts, look):
    """Draw horizontal zero and vertical onset reference lines when enabled by the style."""
    for part, draw, there in (("zero_line", ax.axhline, True), ("event_line", ax.axvline, ts[0] <= 0 <= ts[-1])):
        rule = look(part) if there else None
        if rule is not None:
            tag(part, draw(0.0, zorder=1, **{MPL_LINE[k]: v for k, v in rule.items()}))


def _place_waveform_labels(ax, electrodes, name, group_label, theme, renderer, *, compose):
    """Position the ROI electrode label and optional group/panel label."""
    if electrodes is not None and (compose or name["loc"] is not None):
        x, y, ha, va = _ROI_SPOTS[name["loc"] or "above"]  # one spot in every combined figure, whatever the data
        electrodes.set(x=x, y=y, ha=ha, va=va)
    elif electrodes is not None:
        _place_roi_label(ax, electrodes, renderer)
    if group_label:
        _name_group(ax, group_label, theme, electrodes, renderer, inside=compose)


def plot_erp_waveform(
    data,
    *,
    times=None,
    info=None,
    picks=None,
    combine=None,
    unit=None,
    labels=None,
    ci=None,
    mask_window=None,
    mask_title=None,
    invert_y=None,
    dash_redundancy=None,
    linestyles=None,
    group_label=None,
    ylim=None,
    time_unit="ms",
    roi_label=True,
    colors=None,
    band_label=None,
    mask=None,
    alpha=0.05,
    compose=False,
    ax=None,
    subfig=None,
    style=None,
):
    """Plot ERP waveform lines and optional uncertainty on one Axes.

    Parameters
    ----------
    data : mne.Evoked, mne.BaseEpochs, mapping, or array-like
        An Evoked gives one mean waveform over its selected EEG channels.
        Epochs requires `combine="mean"` and is first averaged over epochs.
        A mapping (for example, a dict) maps condition names to Evoked objects or non-empty lists of
        Evoked objects. Each list item is one independent, equally weighted
        observation; `nave` does not weight the condition mean or ci. All
        selected channels and sample times must match across conditions.
        Array data are shaped `(n_times,)` or `(n_series, n_times)`.
    times : array-like, optional
        Strictly increasing sample times for arrays; do not pass for MNE
        objects, which provide their own time grid.
        Times are in seconds. See ``time_unit`` for display.
    info : mne.Info, optional
        For arrays with channel rows, supply one channel per row. Do not
        pass it when `data` already contains MNE metadata.
    picks : str, int, array-like, or slice, optional
        Select EEG channels. Required for multi-channel MNE EEG data unless
        `combine="mean"` is explicitly passed. Arrays need `info` to resolve picks.
    combine : {"mean", None}, optional
        Compute an EEG ROI mean. Mandatory for Epochs; Evoked already
        averages explicit channel picks, and requires `combine="mean"` to average
        all channels when `picks` is omitted or selects a channel type. For arrays,
        the default retains each selected row, and "mean" averages selected rows.
    unit : str, optional
        Physical unit of array input. Required for arrays. MNE objects
        naturally supply EEG values in volts. Output uses microvolts.
    labels : str or sequence of str, optional
        One legend label per plotted curve. Dict keys and array channel
        names (when provided) supply default labels.
    ci : bool, float, {"se"}, array-like, tuple of array-like, or None, optional
        Confidence interval or error band around each curve. ``False`` or ``None``
        draws no band; ``True`` draws a 95% confidence interval; a float between 0
        and 1 sets the confidence level (e.g. ``0.95`` or ``0.90``); ``"se"`` draws
        mean ± SE. Precomputed symmetric half-widths or ``(lower, upper)`` bounds
        are also accepted in the input amplitude unit.
    mask_window : tuple or iterable of tuple, optional
        Shade ``(start, stop)`` or several such windows, in seconds. Nothing is shaded without it.
    mask_title : str or sequence of str, optional
        Name above each shaded window, such as ``"N400"``. Without it the windows have no name.
    invert_y : bool | None, optional
        When True, draw negative voltages upward. Defaults to the active style polarity.
    time_unit : {"ms", "s"}, optional
        Display milliseconds (default) or seconds without changing the input
        time vector, windows, or plotted coordinates.
    roi_label : bool or str, optional
        True shows the averaged channel names, a string shows that text, False hides it.
    colors : sequence or mapping, optional
        One color per condition, in order or as ``{name: color}``.
    band_label : str, optional
        What a precomputed ``ci`` is, e.g. ``"95% CI, within subjects"``; written into the automatic caption.
    mask : array-like, sequence of (start, stop), or MNE cluster result, optional
        1-D boolean mask over time, ``(start, stop)`` intervals, or MNE cluster test output
        ``(clusters, p_values)`` / ``(t_obs, clusters, p_values, h0)`` (filtered at ``p < alpha``).
    alpha : float, default 0.05
        Significance threshold used when ``mask`` is an MNE cluster test result.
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
    ...                           unit="uV", ci=[0.1, 0.2, 0.1])

    >>> import mne
    >>> info = mne.create_info(["Cz"], sfreq=10, ch_types="eeg")
    >>> first = mne.EvokedArray([[0, 1e-6, 0]], info, tmin=-0.1)
    >>> second = mne.EvokedArray([[0, 2e-6, 0]], info, tmin=-0.1)
    >>> ax = bp.plot_erp_waveform({"Target": [first, second]}, ci=0.95)
    """
    check_time_unit(time_unit)
    if invert_y is not None and not isinstance(invert_y, bool):
        raise ValueError("invert_y must be a boolean or None.")
    if ax is not None and subfig is not None:
        raise ValueError("Cannot specify both 'ax' and 'subfig'.")
    curves = _read(data, times=times, info=info, picks=picks, combine=combine, unit=unit, ci=ci)
    ts, n = curves.times, len(curves.values)
    labels = [labels] if isinstance(labels, str) else (list(labels) if labels is not None else curves.names)
    if labels is not None and (len(labels) != n or any(not isinstance(s, str) for s in labels)):
        raise ValueError("labels must contain one string per plotted series.")
    window_list = _windows(mask_window, ts, mask_title)
    ci_kind, _ = parse_ci_spec(ci)
    if band_label is not None and ci_kind == "none":
        raise ValueError("band_label names the band; pass ci= as well.")

    ax = _axes_in(ax, subfig, style)
    theme = with_colors(apply_style(ax, style, n_series=n), colors, labels or range(n))
    look = part_looks("waveform", theme)
    font = {"fontfamily": house_families(), "color": theme.ink}
    negative_up = invert_y if invert_y is not None else theme.polarity == "negative_up"

    where = roi_label if isinstance(roi_label, str) else ", ".join(curves.channels or ()) if roi_label else ""
    name = look("name") if where else None
    electrodes = _draw_place(ax, where, name, font) if name else None
    window_name = look("window_name") if any(w[2] for w in window_list) else None
    _draw_windows(ax, window_list, look, window_name, theme, font, ts[-1] - ts[0])
    stroke = look("line")
    shade = look("band") if any(b is not None for b in curves.limits) else None
    kinds = _line_kinds(n, theme, labels, colors, linestyles, dash_redundancy)
    reach = _draw_curves(ax, curves, kinds, shown(labels) if labels else None, theme, stroke, shade)

    renderer = measure_on(ax)
    root_fig = _root_figure(ax)
    if ylim is None:
        names = (window_list, window_name["size"]) if window_name else None
        ylim = _room_for(ax, ts, reach, names, renderer, negative_up)
    else:
        lo_y, hi_y = _parse_axis_limits(ylim, "ylim")
        ylim = [min(lo_y, hi_y), max(lo_y, hi_y)]
    key = look("legend") if not compose and labels and n > 1 and stroke else None
    if key is not None:
        styled_legend(ax, theme, key, labelspacing=0.25)

    journal_l_axes(
        ax,
        root_fig,
        ts[0],
        ts[-1],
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
    if curves.unit_label != "µV":
        ax.set_ylabel(curves.unit_label, fontsize=theme.font_size, color=theme.ink)
    _draw_waveform_guides(ax, ts, look)
    set_tick_fonts(ax)
    bar = look("significance") if mask is not None else None
    if bar is not None:
        _draw_significance(ax, ts, mask, bar, alpha=alpha)
    _place_waveform_labels(ax, electrodes, name, group_label, theme, renderer, compose=compose)
    if shade is not None:
        counts = data.items() if ci_kind in ("se", "ci") and isinstance(data, Mapping) else ()
        note_band(ci, band_label, {k: len(v) for k, v in counts if isinstance(v, (list, np.ndarray)) and len(v) > 1})
    return ax


def note_band(ci, band_label, counts):
    """Say in the caption what the shading is, if there is any, and how many observations each curve averages."""
    ci_kind, _ = parse_ci_spec(ci, allow_spread=True)
    if ci_kind != "none":
        desc = band_label or ci_caption_text(ci) or "interval supplied by the author (name it with band_label=)"
        note(f"Shading: {desc}.")
    note_counts(counts)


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
    _draw_topo_grid_head_background,
    _electrode_grid,
    _fit_electrodes,
    _name_electrode,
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
            ci=band_arg,
            mask_window=win_sec or None,
            linestyles=linestyles,
            invert_y=bool(negative_up),
            time_unit=time_unit,
            style=style,
        )
        zoom_fig = _root_figure(zoom_ax)
        zoom_ax.set_title(
            str(ch_name),
            fontproperties=house_font(style.title_size if style is not None else 7.0),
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


def _space_scale_ticks(scale_ax):
    from ._axes import avoid_corner_tick_overlap

    # Give taller fallback fonts room at the corner before dropping a round time.
    renderer = measure_on(scale_ax)
    left = scale_ax.get_xticklabels()[0].get_window_extent(renderer)
    bottom = min((t.get_window_extent(renderer) for t in scale_ax.get_yticklabels()), key=lambda b: b.y0)
    if left.x0 < bottom.x1 + 0.5 and left.y1 > bottom.y0 - 0.5:
        scale_ax.tick_params(axis="x", pad=1.5 + (left.y1 - bottom.y0 + 1.0) * 72 / scale_ax.figure.dpi)
    avoid_corner_tick_overlap(scale_ax, renderer=renderer, min_pad_px=0.5)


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
    figsize_mm=None,
    dpi=150,
    style=None,
    fig=None,
    subfig=None,
    ax=None,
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
        use_dash = n_series >= 4
        linestyles = [
            MULTI_CONDITION_DASHES[i % len(MULTI_CONDITION_DASHES)] if use_dash else "-" for i in range(n_series)
        ]

    # Every row gets the range it needs, at one scale; a ylim holds for all of them.
    grid = _electrode_grid(info["ch_names"], xy_norm)
    if ylim is not None:
        y_lo, y_hi = float(ylim[0]), float(ylim[1])
        if y_lo >= y_hi:
            raise ValueError("ylim must satisfy ymin < ymax.")
        lows, highs = np.full(n_ch, y_lo), np.full(n_ch, y_hi)
    else:
        inside = (ts >= lo_x) & (ts <= hi_x)
        drawn = np.concatenate([y_means, *(np.asarray(b, dtype=float) for b in bands_err if b is not None)])[
            ..., inside
        ]
        lows, highs = np.minimum(drawn.min((0, 2)), 0.0), np.maximum(drawn.max((0, 2)), 0.0)
        full = max(highs.max() - lows.min(), 1e-3)
        rows = [grid[:, 1] == r for r in np.unique(grid[:, 1])]
        for here in rows:
            lows[here], highs[here] = lows[here].min(), highs[here].max()
        least = 0.65 * (highs - lows).max()  # rows of very different height look ragged
        for here in rows:
            spare = max(0.0, least - (highs - lows)[here][0]) / 2
            lows[here] -= spare
            highs[here] += spare
        lows, highs = lows - 0.04 * full, highs + 0.04 * full
        y_lo, y_hi = float(lows.min()), float(highs.max())

    # The scale and the key take the two bottom corners, outside the head.
    names = [str(n) for n in labels] if n_series > 1 else []
    key_mm = (name_width_mm(names, active_style.legend_size) + 9.0, 3.2 * len(names) + 1.5) if names else (0.0, 0.0)
    top_mm = 7.0 if title else 1.5
    axis_mm = (8.0, 7.0)  # room for the scale's tick and axis labels
    tallest = int(np.argmax(highs - lows))

    def _fit(size_mm=None):
        spans = np.array([(highs - lows)[grid[:, 1] == r][0] for r in range(grid[:, 1].max() + 1)])
        return _fit_electrodes(grid, spans, scale_mm=axis_mm, key_mm=key_mm, top_mm=top_mm, size_mm=size_mm)

    w_mm, h_mm, container, host_ax, root_fig, _add_slot_axes = _resolve_topo_grid_canvas(
        fig, subfig, ax, figsize_mm=figsize_mm or _fit()[0], dpi=dpi, style=active_style
    )
    _, head, boxes_mm = _fit((w_mm, h_mm))
    bw_mm, bh_mm = map(float, boxes_mm[tallest, 2:])

    layout_warnings = []
    if bh_mm < 3.0:
        msg = (
            f"The panels are {bh_mm:.1f} mm tall for {n_ch} electrodes on a {w_mm:.0f}×{h_mm:.0f} mm canvas; "
            "a larger figsize or fewer picks makes the waveforms readable."
        )
        layout_warnings.append(msg)
        warnings.warn(msg, UserWarning, stacklevel=3)

    head_ax = _draw_topo_grid_head_background(
        _add_slot_axes,
        cx_head=head[0],
        cy_head=head[1],
        r_head=head[2],
        w_mm=w_mm,
        h_mm=h_mm,
        style=active_style,
    )

    font_kw = {"fontfamily": house_families(), "color": active_style.ink}
    sem_alpha = active_style.sem_alpha
    lw_trace = float(np.clip(bw_mm * 0.05, 0.45, 0.9))

    def _panel(x, y, w, h, low, high):
        """One panel with its axes through zero; the scale and every electrode share it."""
        panel = _add_slot_axes([x / w_mm, y / h_mm, w / w_mm, h / h_mm], zorder=2)
        panel.set_facecolor("none")
        for start, end, _name in windows:
            panel.axvspan(start, end, color=active_style.window_color, alpha=active_style.window_alpha, lw=0, zorder=0)
        zero = {"color": active_style.zero_h_color, "lw": 0.5, "zorder": 1}
        if lo_x <= 0.0 <= hi_x:
            panel.axvline(0.0, **zero)
        if low <= 0.0 <= high:
            panel.axhline(0.0, **zero)
        panel.set(xlim=(lo_x, hi_x), ylim=(high, low) if negative_up else (low, high), xticks=[], yticks=[])
        panel.spines[:].set_visible(False)
        return panel

    channel_axes = []
    for ch_idx, ch_name in enumerate(info["ch_names"]):
        ch_ax = _panel(*boxes_mm[ch_idx], lows[ch_idx], highs[ch_idx])
        ch_ax._brainplot_topo_inset = True
        for k in range(n_series):
            col = colors[k % len(colors)]
            draw_waveform_trace(
                ch_ax,
                ts,
                y_means[k, ch_idx],
                line_kw={"color": col, "ls": linestyles[k % len(linestyles)], "lw": lw_trace, "label": labels[k]},
                band=None if bands_err[k] is None else (bands_err[k][0][ch_idx], bands_err[k][1][ch_idx]),
                fill_kw={"color": col, "alpha": sem_alpha, "lw": 0, "zorder": 1.5},
            )
        _name_electrode(ch_ax, ch_name, active_style)
        channel_axes.append(ch_ax)

    y_lo, y_hi = float(lows[tallest]), float(highs[tallest])
    scale_ax = _panel(*axis_mm, bw_mm, bh_mm, y_lo, y_hi)
    scale_ax._brainplot_topo_scale = True
    for side in ("left", "bottom"):
        scale_ax.spines[side].set(visible=True, color=active_style.spine, linewidth=active_style.axes_linewidth)

    # Sampling rarely ends on a round time: label the last tenth of a second inside the range.
    tenth = 100.0 if times_in_ms else 0.1
    x0_t, x1_t = np.ceil(lo_x / tenth - 0.05) * tenth, np.floor(hi_x / tenth + 0.05) * tenth
    if x0_t >= x1_t:
        x0_t, x1_t = lo_x, hi_x
    x_ticks = [x0_t, 0.0, x1_t] if x0_t < 0.0 < x1_t else [x0_t, x1_t]
    if len(x_ticks) == 3 and -x0_t / (hi_x - lo_x) * bw_mm < 3.2:  # no room for both labels
        x_ticks = x_ticks[1:]
    y_ticks = [v for v in MaxNLocator(4, steps=[1, 2, 5, 10]).tick_values(y_lo, y_hi) if y_lo <= v <= y_hi]
    ends = {y_ticks[0], y_ticks[-1]}
    if 0.0 in y_ticks and min(abs(v) for v in ends) / (y_hi - y_lo) * bh_mm > 2.6:  # room for a label between them
        ends.add(0.0)
    y_ticks = sorted(ends)
    in_ms = times_in_ms or time_unit == "ms"
    factor = 1000.0 if in_ms and not times_in_ms else 1.0
    tick_kw = {"fontsize": active_style.tick_size, "fontfamily": font_kw["fontfamily"], "color": active_style.muted}
    scale_ax.set_xticks(x_ticks, [format_tick_value(v * factor) for v in x_ticks], **tick_kw)
    scale_ax.set_yticks(y_ticks, [format_tick_value(v) for v in y_ticks], **tick_kw)
    scale_ax.tick_params(length=1.8, width=active_style.axes_linewidth, pad=1.5, colors=active_style.muted)
    scale_ax.set_xlabel(f"Time ({'ms' if in_ms else 's'})", fontsize=active_style.tick_size, labelpad=1.0, **font_kw)
    scale_ax.set_ylabel("µV", fontsize=active_style.tick_size, labelpad=1.0, **font_kw)
    _space_scale_ticks(scale_ax)

    whole = host_ax if host_ax is not None else container
    if names:
        whole.legend(
            channel_axes[0].lines[-n_series:],
            names,
            loc="lower right",
            bbox_to_anchor=(1.0 - 1.0 / w_mm, 1.0 / h_mm),
            prop=house_font(active_style.legend_size),
            **LEGEND_KW,
        )
    if title:
        whole.text(
            0.5,
            1.0 - 1.5 / h_mm,
            str(title),
            ha="center",
            va="top",
            fontsize=active_style.title_size,
            **({"transform": host_ax.transAxes} if host_ax is not None else {}),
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
        )

    return root_fig, {
        "channel_axes": channel_axes,
        "head_ax": head_ax,
        "scale_ax": scale_ax,
        "n_lines": n_series * n_ch,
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
                raise ValueError("All Evoked objects must share the same sample grid; times are in seconds.")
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
    mask_window=None,
    mask_title=None,
    polarity=None,
    invert_y=None,
    xlim=None,
    ylim=None,
    dash_redundancy=None,
    linestyles=None,
    colors=None,
    time_unit="ms",
    title=None,
    figsize=None,
    size=None,
    ax=None,
    subfig=None,
    style=None,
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
            raise ValueError("MNE data supply times and info; do not override the time grid.")
        if unit not in (None, "V"):
            raise ValueError("MNE EEG data already use volts; omit unit or use 'V'; times are in seconds.")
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
            raise ValueError("Array input needs a sample grid in seconds.")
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

    window_list = _windows(mask_window, ts, mask_title)
    active_style = resolve_style(style)
    if invert_y is not None:
        negative_up = bool(invert_y)
    elif polarity is not None:
        negative_up = polarity == "negative_up"
    else:
        negative_up = active_style.polarity == "negative_up"

    active_style = with_colors(active_style, colors, use_labels)
    n_series = means.shape[0]
    auto_dash = dash_redundancy is True or (dash_redundancy is None and n_series >= 4)
    if linestyles is not None:
        use_ls = _styles_in_order(linestyles, use_labels)
    else:
        use_ls = [
            MULTI_CONDITION_DASHES[i % len(MULTI_CONDITION_DASHES)] if auto_dash else "-" for i in range(n_series)
        ]

    if figsize is not None:
        figsize_mm = (float(figsize[0]) / MM, float(figsize[1]) / MM)
    elif str(size).lower() == "full":
        figsize_mm = (180.0, 240.0)
    else:
        figsize_mm = None  # as small as the panels allow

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
        interactive=interactive,
    )
    return fig
