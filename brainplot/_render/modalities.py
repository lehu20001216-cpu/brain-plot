"""Axes-level renderers for ERP image, behavior, connectivity, distribution,
sequence, stats, grammar, source, and neuroimaging map modalities.

All functions accept ``ax=`` and ``style=``, return ``matplotlib.axes.Axes``,
and never mutate global Matplotlib rcParams or import heavy optional dependencies
(``pyvista``, ``nilearn``, ``nibabel``) at import time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import product
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba

from .._adapters import (
    extract_epochs_matrix,
    extract_source_data,
    normalize_2d_array,
    normalize_dataframe,
    validate_times,
)
from .._design import ERRORS, LEVELS, NOTE, factors_of
from .._guides import peak_limit
from .._house import ERP_CMAP, MM, PANEL_SIZE_MM, STYLE
from .._source_data import attach_categories, mean_marks, median_marks
from .._parts import (
    MPL_LINE,
    note,
    note_counts,
    part_looks,
    picked,
    remind,
    size_in,
    tag,
    with_colors,
    with_colors_and_dashes,
)
from .._slide_helpers import default_state_order, state_palette
from .._tokens import LAYOUT_TOKENS, MAGNITUDE_CMAP
from .._style import contrast_ratio, resolve_active_style
from ._axes import (
    apply_style,
    check_time_unit,
    house_font,
    legend_above,
    measure_on,
    new_ax,
    style_colorbar,
    styled_legend,
    time_axis,
    zero_lines,
)
from .summary import note_unlabelled, plot_heatmap

if TYPE_CHECKING:
    from .._style import Style


def _validate_cax(ax: Axes, cax: Axes | None) -> None:
    if cax is not None and (not isinstance(cax, Axes) or cax is ax or cax.figure is not ax.figure):
        raise ValueError("cax must be a separate Matplotlib Axes in the same Figure as ax.")


def _axis_label(name: Any) -> str:
    """Readable default axis title from a column name (``amplitude_uv`` -> ``Amplitude (µV)``)."""
    s = str(name)
    unit = ""
    for suffix, txt in (("_uv", " (µV)"), ("_ms", " (ms)"), ("_hz", " (Hz)"), ("_db", " (dB)"), ("_pct", " (%)")):
        if s.lower().endswith(suffix):
            s, unit = s[: -len(suffix)], txt
            break
    s = s.replace("_", " ").strip()
    return (s[:1].upper() + s[1:] if s.islower() else s) + unit


def _only_value_column(data: Any, x: str | None, name: str) -> str:
    """The one column of numbers that is neither the people nor ``x``; with several, the caller has to say."""
    numbers = [c for c in data.select_dtypes(include=[np.number]).columns if c not in (x, subject_column(data))]
    if not numbers:
        raise ValueError(f"{name} DataFrame has no numeric columns.")
    if len(numbers) > 1:
        option = "x" if name == "distribution data" else "y"
        raise ValueError(f"Several columns hold numbers ({numbers}); say which to draw with {option}=.")
    return numbers[0]


def _check_numeric_y(data: Any, x: str | None, y: str, name: str) -> None:
    import pandas as pd

    if not pd.api.types.is_numeric_dtype(data[y]):
        hint = (
            " x= and y= may be swapped."
            if x is not None and x in data.columns and pd.api.types.is_numeric_dtype(data[x])
            else ""
        )
        raise ValueError(f"y={y!r} must be a numeric column in {name}.{hint}")


def _grouped_arrays(
    data: Any,
    *,
    x: str | None = None,
    y: str | None = None,
    order: Sequence[str] | None = None,
    name: str = "data",
) -> tuple[list[str], list[np.ndarray], str, str]:
    """Normalize DataFrame, dict of arrays, or 1D/2D array into (group_names, arrays, x_label, y_label)."""
    if isinstance(data, Mapping) and not any(hasattr(v, "dtype") and getattr(v, "ndim", 0) > 1 for v in data.values()):
        if not data:
            raise ValueError(f"{name} mapping must not be empty.")
        # Check if this is a columnar DataFrame dict with explicit x/y
        if x is not None and y is not None and x in data and y in data:
            df = normalize_dataframe(data, required_cols=[x, y], name=name)
            groups = list(order) if order is not None else list(dict.fromkeys(df[x].astype(str)))
            arrays = [np.asarray(df.loc[df[x].astype(str) == g, y], dtype=float) for g in groups]
            return groups, arrays, str(x), str(y)
        groups = list(order) if order is not None else [str(k) for k in data.keys()]
        arrays = []
        for g in groups:
            if g not in data:
                raise ValueError(f"Group {g!r} not found in {name}.")
            arr = np.asarray(data[g], dtype=float).ravel()
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                raise ValueError(f"Group {g!r} has no finite observations.")
            arrays.append(arr)
        return groups, arrays, x or "Group", y or "Value"

    mod = (type(data).__module__ or "").split(".", 1)[0]
    if mod == "pandas":
        import pandas as pd

        if isinstance(data, pd.DataFrame):
            if data.empty:
                raise ValueError(f"{name} DataFrame must not be empty.")
            if y is None:
                y = _only_value_column(data, x, name)
            elif y not in data.columns:
                raise ValueError(f"Column {y!r} not found in {name}; available: {list(data.columns)}.")
            _check_numeric_y(data, x, y, name)
            if x is None:
                non_num = [c for c in data.columns if c != y]
                if non_num and not pd.api.types.is_numeric_dtype(data[non_num[0]]):
                    x = str(non_num[0])
            if x is not None:
                if x not in data.columns:
                    raise ValueError(f"Column {x!r} not found in {name}; available: {list(data.columns)}.")
                groups = list(order) if order is not None else list(dict.fromkeys(data[x].astype(str)))
                arrays = []
                for g in groups:
                    vals = np.asarray(data.loc[data[x].astype(str) == str(g), y], dtype=float)
                    vals = vals[np.isfinite(vals)]
                    if vals.size == 0:
                        raise ValueError(f"Group {g!r} has no finite values in column {y!r}.")
                    arrays.append(vals)
                return groups, arrays, str(x), str(y)
            vals = np.asarray(data[y], dtype=float)
            vals = vals[np.isfinite(vals)]
            return [str(y)], [vals], "", str(y)

    arr = normalize_2d_array(data, name=name, allow_1d=True, finite=True)
    if arr.ndim == 1:
        return [y or "Series 1"], [arr], x or "", y or "Value"
    groups = list(order) if order is not None else [f"Group {i + 1}" for i in range(arr.shape[0])]
    if len(groups) != arr.shape[0]:
        raise ValueError(f"order length ({len(groups)}) must match number of rows ({arr.shape[0]}).")
    return groups, [arr[i] for i in range(arr.shape[0])], x or "Group", y or "Value"


def plot_erp_image(
    data: Any,
    *,
    times: Any = None,
    picks: Any = None,
    combine: Any = None,
    unit: str | None = None,
    sort_by: Sequence[float] | np.ndarray | None = None,
    overlay_times: Sequence[float] | np.ndarray | None = None,
    show_sort_curve: bool | None = None,
    sigma: float | None = None,
    vlim: tuple[float, float] | None = None,
    cmap: str | Any | None = None,
    time_unit: str = "ms",
    ax: Axes | None = None,
    cax: Axes | None = None,
    style: str | Style | None = None,
) -> Axes:
    """Draw a single-trial ERP image (trials × time) on one Axes.

    Parameters
    ----------
    data : mne.BaseEpochs | array-like
        Epoched MNE object or 2-D array of shape ``(n_trials, n_times)``.
    times : array-like of float | None, optional
        Strictly increasing sample times in seconds (required for arrays).
    picks : str | sequence | None, optional
        Channel selection for MNE ``Epochs`` (defaults to all EEG channels).
    unit : {'V', 'mV', 'uV', 'µV'} | None, optional
        Amplitude unit for array input; MNE ``Epochs`` default to volts.
    sort_by : array-like of float | None, optional
        Optional 1-D vector of length ``n_trials`` used to sort trials in ascending order.
    overlay_times : array-like of float | None, optional
        Optional 1-D vector of per-trial event/RT latencies (in seconds) to overlay across
        trial rows. Reordered by ``sort_by`` when ``sort_by`` is provided.
    show_sort_curve : bool | None, optional
        Whether to draw the overlaid event/RT curve. Defaults to ``True`` when
        ``overlay_times`` is supplied or when ``sort_by`` values fall within the epoch time
        window (i.e. represent latencies in seconds).
    sigma : float or None, optional
        Standard deviation, in trials, of the Gaussian that smooths neighbouring trials. The default is one
        twenty-fifth of the trials, at most 3; 0 draws the raw trials.
    vlim : tuple[float, float] | None, optional
        Explicit symmetric or custom color limits ``(vmin, vmax)`` in µV.
    cmap : str | Colormap | None, optional
        Colormap override (defaults to ``'RdBu_r'``).
    time_unit : {'ms', 's'}, default 'ms'
        Display unit for time ticks (input ``times`` is always in seconds).
    ax, cax : matplotlib.axes.Axes | None, optional
        Target plotting Axes and optional colorbar Axes in the same Figure.
    style : str | Style | None, optional
        Per-call brainplot style preset override.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes containing the ERP image.

    Examples
    --------
    >>> import numpy as np
    >>> import brainplot as bp
    >>> t = np.linspace(-0.2, 0.6, 81)
    >>> trials = np.sin(2 * np.pi * 2 * t)[None, :] + np.zeros((20, 1))
    >>> ax = bp.plot_erp_image(trials, times=t, unit="uV")
    """
    check_time_unit(time_unit)
    from .._aliases import current_caller
    from .._inputs import check_mne_volts
    from .._masks import check_volts_array

    who = f"bp.{current_caller.get()}" if current_caller.get() else "bp.erp.erpimage"
    mat, t_sec = extract_epochs_matrix(data, times=times, picks=picks, unit=unit, combine=combine)
    is_mne_epochs = (type(data).__module__ or "").startswith("mne.") and hasattr(data, "get_data")
    if is_mne_epochs:
        check_mne_volts(mat / 1e6, who)
    elif unit not in ("a.u.", "au"):
        check_volts_array(data, unit, caller=who)
    n_trials = mat.shape[0]
    sort_idx = None
    sorted_sort_vals = None
    if sort_by is not None:
        order_vals = np.asarray(sort_by, dtype=float).ravel()
        if order_vals.shape != (n_trials,) or not np.isfinite(order_vals).all():
            raise ValueError(f"sort_by must be a finite 1-D array of length {n_trials}.")
        sort_idx = np.argsort(order_vals)
        sorted_sort_vals = order_vals[sort_idx]
        mat = mat[sort_idx]

    overlay_curve = None
    if overlay_times is not None:
        ov_vals = np.asarray(overlay_times, dtype=float).ravel()
        if ov_vals.shape != (n_trials,) or not np.isfinite(ov_vals).all():
            raise ValueError(f"overlay_times must be a finite 1-D array of length {n_trials}.")
        ov_ordered = ov_vals[sort_idx] if sort_idx is not None else ov_vals
        if show_sort_curve is not False:
            overlay_curve = ov_ordered
    elif sorted_sort_vals is not None:
        t_span = max(float(t_sec[-1] - t_sec[0]), 1e-6)
        in_time_range = bool(
            np.min(sorted_sort_vals) >= float(t_sec[0]) - 0.15 * t_span
            and np.max(sorted_sort_vals) <= float(t_sec[-1]) + 0.15 * t_span
        )
        if show_sort_curve is True or (show_sort_curve is None and in_time_range):
            overlay_curve = sorted_sort_vals

    if sigma is None:
        sigma = min(3.0, n_trials / 25)
        if sigma:
            note(f"Neighbouring trials are smoothed (Gaussian, SD {sigma:.2g} trials).")
    if sigma < 0 or not np.isfinite(sigma):
        raise ValueError("sigma must be a finite non-negative float.")
    if sigma > 0 and n_trials > 1:
        from scipy.ndimage import gaussian_filter1d

        # "nearest" would repeat the first and last trial into a band at each edge.
        mat = gaussian_filter1d(mat, sigma=float(sigma), axis=0, mode="reflect")

    if vlim is None:
        peak = peak_limit(np.max(np.abs(mat)), 1)
        lo, hi = -peak, peak
    else:
        lo, hi = map(float, vlim)
        if not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError("vlim must be a pair of finite increasing limits (vmin, vmax).")

    ax = new_ax(ax, mode="tfr", style=style)
    _validate_cax(ax, cax)
    active = apply_style(ax, style, mode="tfr")

    dt = float(t_sec[1] - t_sec[0]) if len(t_sec) > 1 else 0.01
    extent = [t_sec[0] - dt / 2, t_sec[-1] + dt / 2, 0.5, n_trials + 0.5]
    im = ax.imshow(
        mat,
        aspect="auto",
        origin="lower",
        extent=extent,
        interpolation="nearest",
        cmap=ERP_CMAP if cmap is None else cmap,
        vmin=lo,
        vmax=hi,
        rasterized=True,
    )
    tag("image", im)
    if t_sec[0] <= 0.0 <= t_sec[-1]:
        tag("event_line", ax.axvline(0.0, color="0.45", lw=0.6, ls="--", zorder=3))
    if overlay_curve is not None:
        row_y = np.arange(1.0, n_trials + 1.0, dtype=float)
        # Draw a subtle light halo beneath the dark ink curve for crisp readability on any colormap
        ax.plot(overlay_curve, row_y, color="white", lw=1.5, alpha=0.65, zorder=4, clip_on=True)
        curve = ax.plot(overlay_curve, row_y, color=active.ink, lw=0.75, zorder=5, clip_on=True, label="_sort_curve")
        tag("overlay", *curve)
    time_axis(ax, t_sec, time_unit, mode="tfr", style=active)
    ax.set_ylabel("Trials" + (" (sorted)" if sort_by is not None else ""), fontproperties=house_font())
    if cax is not None:
        bar = ax.figure.colorbar(im, cax=cax)
        cbar_label = "a.u." if unit in ("a.u.", "au") else "µV"
        style_colorbar(bar, vlim=(lo, hi), label=cbar_label)
    return ax


def _mean_ci95(vals: np.ndarray, ci: Any = True) -> tuple[float, float]:
    """Return (mean, half_width) for finite 1-D observations according to ``ci`` (default 95% CI)."""
    from .._masks import parse_ci_spec

    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        return np.nan, 0.0
    m = float(np.mean(arr))
    kind, level = parse_ci_spec(ci)
    if n < 2 or kind == "none":
        return m, 0.0
    se = float(np.std(arr, ddof=1) / np.sqrt(n))
    if kind == "se":
        return m, se
    if kind == "ci":
        lvl = float(level or 0.95)
        try:
            from scipy.stats import t as student_t

            crit = float(student_t.ppf(0.5 + 0.5 * lvl, df=n - 1))
        except Exception:
            crit = 1.96
        return m, crit * se
    return m, 0.0


def _quartile_mark(ax, at: float, vals: np.ndarray, col: str, i: int) -> None:
    """Middle half of the values as a bar with the median as an open dot."""
    q25, med, q75 = np.percentile(vals, [25, 50, 75])
    tag("box", *ax.plot([at, at], [q25, q75], color=col, lw=2.6, solid_capstyle="round", zorder=4), item=i)
    tag("median", ax.scatter([at], [med], s=18, color="white", edgecolor=col, lw=1.0, zorder=5), item=i)


def _dots(ax, xs, vals, look, i: int, n: int, col) -> None:
    """One dot per observation of condition ``i``."""
    p = picked(look, i, n, "point")
    tag("point", ax.scatter(xs, vals, s=p["size"] ** 2, color=p["color"] or col, alpha=p["alpha"], lw=0, zorder=2))


def _estimate(ax, xs, means, halves, mean, bar, i: int, n: int, col, *, z: float, line=None, label=None) -> list[Any]:
    """Means with their intervals and, for ordered x levels, the line joining them. Returns what the key shows."""
    if mean is not None:
        mean = picked(mean, i, n, "estimate")
    if bar is not None:
        bar = picked(bar, i, n, "errorbar")
        parts = ax.errorbar(
            xs,
            means,
            yerr=halves,
            fmt="none",
            ecolor=bar["color"] or col,
            elinewidth=bar["width"],
            capsize=bar["cap_size"],
            capthick=bar["cap_width"],
            zorder=z,
        )
        tag("errorbar", *parts[1], *parts[2])
    drawn = []
    if line is not None:
        line = picked(line, i, n, "line")
        kw = {MPL_LINE[k]: v for k, v in line.items() if v is not None}
        drawn += ax.plot(xs, means, **{"color": col, **kw}, zorder=z + 0.1)
        tag("line", *drawn)
    if mean is not None:
        dots = ax.plot(
            xs,
            means,
            color=mean["color"] or col,
            ls="none",
            marker=mean["marker"],
            ms=mean["size"],
            mec=mean["edge_color"],
            mew=mean["edge_width"],
            zorder=z + 0.1,
        )
        tag("estimate", *dots)
        drawn += dots
    if drawn and label:
        drawn[0].set_label(label)  # a combined figure reads its shared key from here
    return [tuple(drawn)] if drawn else []


def _note_points(dots, mean, bar, counts: Mapping[str, int], data: Any = None, ci: Any = True) -> None:
    from .._masks import parse_ci_spec

    attrs = getattr(data, "attrs", {})
    if attrs.get(NOTE):
        note(attrs[NOTE])
    if dots is not None:
        note("Small dots: single observations.")
    if mean is not None or bar is not None:
        what = {
            (True, True): "Large dots and bars: mean and",
            (False, True): "Error bars:",
            (True, False): "Large dots: mean",
        }
        text = what[mean is not None, bar is not None]
        inside = " within subjects (Cousineau–Morey)" if ERRORS in getattr(data, "columns", ()) else ""
        ci_kind, ci_level = parse_ci_spec(ci)
        if ci_kind == "se":
            desc = " SE" + inside
        else:
            pct = f"{(ci_level or 0.95) * 100:g}%"
            desc = f" {pct} confidence interval of the mean" + inside
        note(f"{text}{desc if bar is not None else ''}.")
    note_counts(counts)


def subject_column(df: Any, subject: str | None = None) -> str | None:
    """The column naming the subjects: ``subject`` if given, else the first usual name found."""
    from .._people import _subject_column

    if subject is not None:
        if subject not in df.columns:
            raise ValueError(f"Column {subject!r} not found; available: {list(df.columns)}.")
        return subject
    return _subject_column(df)


def _values_per_person(data: Any, x: str, y: str, groups: Sequence[str], arrays: Any, subject: Any) -> np.ndarray:
    """One row per person and one column per group. A table must name its people; arrays hold them in the same order."""
    if len(groups) < 2:
        raise ValueError(f"paired compares two or more conditions; got only {groups}. Use points instead.")
    if not hasattr(data, "columns"):
        if isinstance(data, Mapping) and all(g in data for g in groups):  # as given: a missing value keeps its place
            arrays = [np.asarray(data[g], dtype=float).ravel() for g in groups]
        if len({v.size for v in arrays}) > 1:
            sizes = ", ".join(f"{v.size} ({g})" for g, v in zip(groups, arrays))
            raise ValueError(
                "paired joins the values of one person, so every condition needs the same people in the same order; "
                f"got {sizes} values. Write np.nan for a missing value, or give a table with a subject column. "
                "For different people use points instead."
            )
        return np.stack(arrays, axis=1)
    who = subject_column(data, subject)
    if who is None:
        raise ValueError(
            "paired joins the values of one person, and no column is known to name the people: say which with "
            f"subject=. Columns: {list(data.columns)}."
        )
    table = data.assign(**{x: data[x].astype(str)}).pivot_table(index=who, columns=x, values=y, aggfunc="mean")
    _check_paired(table, x)
    return table.reindex(columns=[str(g) for g in groups]).to_numpy(dtype=float)


def _check_paired(per_person: Any, x: Any) -> None:
    """Refuse lines between levels in which nobody is twice; ``per_person`` has a row per person."""
    if per_person.shape[1] > 1 and not (per_person.notna().sum(axis=1) > 1).any():
        raise ValueError(
            f"paired joins the values of one person, but nobody is in two levels of {x!r}: "
            "they are different people. Use points instead."
        )


def _figsize(
    groups: Sequence[str], step_mm: float = LAYOUT_TOKENS.behavior_cond_step_mm, least_mm: float = 54.0
) -> tuple[float, float]:
    """Wider than high, in inches: ``step_mm`` for each category, more where their names need it."""
    margin = LAYOUT_TOKENS.behavior_margin_mm
    width = min(88.0, max(least_mm, len(groups) * step_mm + margin))
    if factors := factors_of(groups):
        from .._guides import name_width_mm

        # a line per factor under each category, so no name can wrap
        widest = name_width_mm([line for parts in factors for line in parts], 6.0) + 1.5
        width = max(width, min(180.0, len(groups) * widest + margin))
    return width * MM, LAYOUT_TOKENS.behavior_height_mm * MM


def _split_two_lines(name: str) -> str:
    if "\n" in name:
        return name
    gaps = [i for i, c in enumerate(name) if c == " "]
    if gaps:
        at = min(gaps, key=lambda i: abs(i - len(name) / 2))
        return name[:at] + "\n" + name[at + 1 :]
    return name


def _ticks_touch(ax: Axes, renderer: Any, min_gap_px: float = 2.0) -> bool:
    boxes = [t.get_window_extent(renderer) for t in ax.get_xticklabels() if t.get_text().strip()]
    return any(boxes[i].x1 + min_gap_px >= boxes[i + 1].x0 for i in range(len(boxes) - 1))


def fit_category_xticks(ax: Axes, raw_names: Sequence[str], pitch_px: float, *, wrap_at: float = 0.9) -> None:
    """Keep horizontal labels when they fit, wrap once at a space, else rotate without shrinking text."""
    renderer = measure_on(ax)
    if not raw_names or (
        all(t.get_window_extent(renderer).width <= wrap_at * pitch_px for t in ax.get_xticklabels())
        and not _ticks_touch(ax, renderer)
    ):
        return
    two = [_split_two_lines(s) for s in raw_names]
    if two != list(raw_names):
        ax.set_xticks(range(len(two)), two)
        if not _ticks_touch(ax, renderer):
            return
    elif not _ticks_touch(ax, renderer):
        return
    flat = [" ".join(str(s).splitlines()) for s in raw_names]
    ax.set_xticks(range(len(flat)), flat)
    dpi = float(ax.figure.dpi)
    line_px = max((t.get_fontsize() for t in ax.get_xticklabels()), default=6.0) * dpi / 72.0
    max_w_mm = max((t.get_window_extent(renderer).width for t in ax.get_xticklabels()), default=0.0) * 25.4 / dpi
    if max_w_mm <= 24.0 and pitch_px * 0.64 >= 1.65 * line_px:
        ax.set_xticks(range(len(flat)), flat, rotation=40, ha="right", rotation_mode="anchor")
    elif pitch_px >= 2.55 * line_px and two != flat:
        ax.set_xticks(range(len(two)), two, rotation=90, ha="center", va="top")
    else:
        ax.set_xticks(range(len(flat)), flat, rotation=90, ha="center", va="top")


def _name_categories(ax: Axes, names: Sequence[str]) -> None:
    """Names under the categories: a line per factor, two lines, or rotated where neighbours would touch."""
    names = ["\n".join(p) for p in factors_of(names) or [(str(n),) for n in names]]
    ax.set_xticks(range(len(names)), names)
    room = ax.get_window_extent().width / max(len(names), 1)
    fit_category_xticks(ax, names, room)


def _ci_bar(look: Any, ci: Any) -> Any:
    return None if ci in (False, None) else look("errorbar")


def _check_two_factors(data: Any, x: Any, y: Any, hue: Any) -> None:
    if x is None or y is None or hue is None:
        has = f"; the table varies only in {x!r}" if x is not None and data[x].nunique() > 1 else ""
        raise ValueError(f"interaction crosses two factors, x= and hue={has}. Use points for one factor.")


def _no_hue_error(kind: str) -> ValueError:
    from .._design import splits

    fig_name = "paired" if kind == "paired_points" else kind
    also = "split= for one panel per level, or " if splits(fig_name) else ""
    return ValueError(
        f"kind={kind!r} draws one group per x value and has no hue=; use {also}kind='points' or 'interaction'."
    )


def _note_repeated_rows(kind: str, data: Any) -> None:
    if kind in ("raincloud", "box", "violin", "paired_points") and (said := getattr(data, "attrs", {}).get(NOTE)):
        note(said)


def _groups_with_ci(data: Any, x: Any, y: Any, order: Any, ci: Any = True):
    """Groups, their values, half of each interval (within subjects when asked for), and the axis names."""
    groups, arrays, x_name, y_name = _grouped_arrays(data, x=x, y=y, order=order, name="behavior data")
    own = ERRORS in getattr(data, "columns", ())
    spread = _grouped_arrays(data, x=x, y=ERRORS, order=order, name="behavior data")[1] if own else arrays
    return groups, arrays, [_mean_ci95(v, ci)[1] for v in spread], x_name, y_name


def _groups_by_hue(data: Any, x: Any, y: Any, hue: Any, order: Any, hue_order: Any, ci: Any):
    """Levels of ``x`` and of ``hue``, then for each pair with values: their places, the values and half the interval."""
    _check_two_factors(data, x, y, hue)
    df = data.dropna(subset=[x, y, hue])
    groups = [str(g) for g in order] if order is not None else list(dict.fromkeys(df[x].astype(str)))
    hues = [str(h) for h in hue_order] if hue_order is not None else list(dict.fromkeys(df[hue].astype(str)))
    cells, spread = [], ERRORS if ERRORS in df.columns else y
    for g, h in product(range(len(groups)), range(len(hues))):
        cell = df[(df[x].astype(str) == groups[g]) & (df[hue].astype(str) == hues[h])]
        vals = np.asarray(cell[y], dtype=float)
        if (vals := vals[np.isfinite(vals)]).size:
            cells.append((g, h, vals, _mean_ci95(cell[spread], ci)[1]))
    return groups, hues, cells


def _boxes(ax: Axes, shown: tuple[Any, ...], show_points: bool) -> list[Any]:
    pos, arrays, series, cols, width = shown
    look = {"widths": width, "patch_artist": True, "showfliers": not show_points, "manage_ticks": False}
    drawn = ax.boxplot(arrays, positions=pos, **look)  # fliers: points past the whiskers
    for k, (i, col, patch) in enumerate(zip(series, cols, drawn["boxes"])):
        patch.set(facecolor=to_rgba(col, 0.35), edgecolor=col, linewidth=0.9, zorder=1)
        tag("box", patch, item=i)
        for part in (*drawn["whiskers"][2 * k : 2 * k + 2], *drawn["caps"][2 * k : 2 * k + 2]):
            part.set(color=col, linewidth=0.9)
            tag("whisker", part, item=i)
        drawn["medians"][k].set(color=col, linewidth=1.8, solid_capstyle="butt", zorder=3)
        tag("median", drawn["medians"][k], item=i)
        if not show_points:
            drawn["fliers"][k].set(marker="o", ms=2.6, mfc=col, mec="none", alpha=0.6)
            tag("point", drawn["fliers"][k], item=i)
    return drawn["boxes"]


def _bars(ax: Axes, shown: tuple[Any, ...], halves: Sequence[float], ink: Any) -> list[Any]:
    pos, arrays, series, cols, width = shown
    means, faces = [float(np.mean(v)) for v in arrays], [to_rgba(c, 0.35) for c in cols]
    bars = list(ax.bar(pos, means, width=width, color=faces, edgecolor=cols, lw=0.9, zorder=1))
    for i, bar in zip(series, bars):
        tag("bar", bar, item=i)
    if min(np.min(v) for v in arrays) < 0:  # they stand on the zero line, so it is the axis and there is no second one
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0)
        side = ax.spines["left"]
        ax.axhline(0.0, color=side.get_edgecolor(), lw=side.get_linewidth(), zorder=2)
    spread = ax.errorbar(pos, means, yerr=halves, fmt="none", ecolor=ink, elinewidth=1.1, capsize=2.2, zorder=4)
    tag("errorbar", *spread[1], *spread[2])
    return bars


def _room(kind: str, n: int) -> tuple[float, float | None]:
    """Width of a box or bar, where categories are 1 apart, and the room beside the first and last, None for automatic."""
    if kind == "bar" and n < 3:
        return 0.36, 0.75  # no wider than four bars
    return (0.45, 0.5) if kind == "box" else (0.55, None)


def _every_dot(ax: Axes, shown: tuple[Any, ...]) -> None:
    pos, arrays, series, cols, width = shown
    rng = np.random.default_rng(0)
    for at, vals, i, col in zip(pos, arrays, series, cols):
        jitter = rng.uniform(-0.25 * width, 0.25 * width, size=vals.size)
        tag("point", ax.scatter(at + jitter, vals, s=6, color=col, alpha=0.38, lw=0, zorder=2), item=i)


def _named(shapes: Sequence[Any], series: Sequence[int], names: Sequence[str]) -> list[Any]:
    """The first shape of each level, which stands for it in the key."""
    first = [shapes[series.index(i)] for i in sorted(set(series))]
    for shape, i in zip(first, sorted(set(series))):
        shape.set_label(names[i])
    return first


def _note_spread_kind(
    kind: str, groups: Sequence[str], arrays: Sequence[np.ndarray], data: Any, show_points: bool
) -> None:
    counts = {g: v.size for g, v in zip(groups, arrays)}
    if kind == "raincloud":
        note(
            "Points show each observation; dot shows the median, thick bar the interquartile range, and shaded shape the kernel density."
        )
        note_counts(counts)
    elif kind == "box":
        note(
            "Boxes span the interquartile range around the median; whiskers extend to the furthest points within 1.5 IQR."
        )
        note("Dots: single observations." if show_points else "Dots: observations beyond the whiskers.")
        note_counts(counts)
    elif kind == "violin":
        note("Shaded shapes show the kernel density; dot shows the median and thick bar the interquartile range.")
        note_counts(counts)


def _draw_behavior_brackets(
    ax: Axes,
    p_values: Any,
    stars: bool,
    active: Any,
    kind: str,
    groups: Sequence[Any],
    pos: Any,
    *,
    hues: Sequence[Any] | None = None,
    offsets: Any = None,
    apart: int = 0,
    cells: Sequence[Any] | None = None,
) -> None:
    """Resolve condition x-positions for *kind* and draw user-supplied p-value brackets."""
    if p_values is None:
        return
    from .._brackets import draw_p_brackets

    fig_name = {"point_ci": "points", "paired_points": "paired"}.get(kind, kind)
    caller = f"bp.behavior.{fig_name}"
    fallback: dict[str, float] | None = None
    if cells is not None and hues is not None:
        positions = {f"{groups[g]}/{hues[h]}": float(p) for (g, h, *_), p in zip(cells, pos)}
        fallback = {str(g): float(i) for i, g in enumerate(groups)}
    elif hues is not None and offsets is not None:
        positions = {
            f"{groups[g]}/{hues[h]}": float(pos[g] + apart * offsets[h])
            for g in range(len(groups))
            for h in range(len(hues))
        }
        fallback = {str(g): float(p) for g, p in zip(groups, pos)}
    else:
        positions = {str(g): float(p) for g, p in zip(groups, pos)}
    draw_p_brackets(ax, p_values, positions, active, stars=stars, fallback_positions=fallback, caller=caller)


def plot_behavior(
    data: Any,
    *,
    x: str | None = None,
    y: str | None = None,
    hue: str | None = None,
    subject: str | None = None,
    kind: str = "point_ci",
    order: Sequence[str] | None = None,
    hue_order: Sequence[str] | None = None,
    show_points: bool = True,
    ci: bool | float | str | None = True,
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    p_values: Mapping[Any, float] | Any = None,
    stars: bool = False,
    ax: Axes | None = None,
    style: str | Style | None = None,
) -> Axes:
    """Draw a behavioral summary plot on one Axes.

    ``points``, ``interaction``, ``bar``, and ``paired`` show the 95% CI of the mean by default (change with ``ci=``).
    ``raincloud``, ``box``, and ``violin`` show the median, interquartile range, whiskers/outliers, or kernel density.
    ``paired`` links the dots of one person and adds the mean (``ci=False`` leaves the mean out); a table names the
    people in ``subject``, and arrays of equal size hold them in the same order. ``points`` shows every person beside
    the mean. ``points``, ``bar`` and ``box`` draw the levels of ``hue`` side by side. ``interaction`` shows the means of group (``hue``) × condition (``x``).

    ``colors`` gives one color per condition, in order or by name.

    ``p_values`` draws user-supplied significance brackets above the data without running any test. Pass a dict
    mapping condition pairs to p values — ``{("met", "lit"): 0.001}`` for one factor,
    ``{("met/HWM", "met/LWM"): 0.01}`` with ``hue=``, or ``{("HWM", "met", "lit"): 0.001}`` with ``split=`` — or a
    DataFrame with columns ``a``, ``b``, ``p`` (or ``emmeans`` ``contrast``, ``p.value``). Set ``stars=True`` for
    significance stars instead of numeric p values.
    """
    if kind == "line" and colors is not None:
        raise ValueError("kind='line' draws one line in one colour; use palette=.")
    valid_kinds = (
        "paired_points",
        "point_ci",
        "interaction",
        "raincloud",
        "box",
        "bar",
        "line",
        "violin",
        "scatter",
    )
    if kind not in valid_kinds:
        raise ValueError(f"kind must be one of {valid_kinds}; got {kind!r}.")

    # Resolve DataFrame directly for paired_points and interaction
    mod = (type(data).__module__ or "").split(".", 1)[0]
    is_df = mod == "pandas" and hasattr(data, "columns")

    dodge = kind == "point_ci" and hue is not None and hue != x
    if hue is not None and hue != x and kind not in ("interaction", "point_ci", "scatter", "bar", "box"):
        raise _no_hue_error(kind)
    beside = kind in ("bar", "box") and hue is not None and hue != x  # the levels of hue stand side by side
    if kind == "interaction" or dodge or beside:
        if not is_df:
            raise ValueError(f"kind={kind!r} with hue requires a pandas DataFrame with x, y, and hue columns.")
        _check_two_factors(data, x, y, hue)
        for col in (x, y, hue):
            if col not in data.columns:
                raise ValueError(f"Column {col!r} not found in behavior DataFrame; available: {list(data.columns)}.")
        _check_numeric_y(data, x, y, "behavior DataFrame")
    if kind == "interaction" or dodge:
        df = data.dropna(subset=[x, y, hue]).copy()
        groups = list(order) if order is not None else list(dict.fromkeys(df[x].astype(str)))
        hues = list(hue_order) if hue_order is not None else list(dict.fromkeys(df[hue].astype(str)))

        ax = new_ax(ax, figsize=_figsize(groups, 14.0, 66.0 if len(hues) > 2 else 54.0), mode="behavior", style=style)
        active = with_colors(apply_style(ax, style, n_series=len(hues)), colors, hues)
        look = part_looks("points by hue" if dodge else "interaction", active)
        dots = look("point") if show_points else None
        mean, bar = look("estimate"), _ci_bar(look, ci)
        joined = None if dodge else look("line")  # x levels without an order are not joined
        pos = np.arange(len(groups), dtype=float)
        rng = np.random.default_rng(0)
        # nearer to each other than to the next category; lines side by side would seem to cross where the means do not
        half, apart = (min(0.27, 0.08 * len(hues)), 1) if dodge else (0.14, 0)
        offsets = np.linspace(-half, half, len(hues)) if len(hues) > 1 else np.array([0.0])

        counts, keys, spread = {}, [], ERRORS if ERRORS in df.columns else y
        drawn: list[tuple[str, np.ndarray, float]] = []
        for h_i, h_val in enumerate(hues):
            col = active.colors[h_i % len(active.colors)]
            xs_h = pos + offsets[h_i]
            means_h, cis_h = [], []
            for g_i, g_val in enumerate(groups):
                cell = df[(df[x].astype(str) == str(g_val)) & (df[hue].astype(str) == str(h_val))]
                vals = np.asarray(cell[y], dtype=float)
                vals = vals[np.isfinite(vals)]
                counts[f"{g_val}, {h_val}"] = vals.size
                if dots is not None and vals.size > 0:
                    jitter = (
                        rng.uniform(-0.075, 0.075, size=vals.size)
                        if dodge
                        else rng.uniform(-0.045, 0.045, size=vals.size)
                    )
                    _dots(ax, xs_h[g_i] + jitter, vals, dots, h_i, len(hues), col)
                m, ci_w = np.mean(vals) if vals.size else np.nan, _mean_ci95(cell[spread], ci)[1]
                means_h.append(m)
                cis_h.append(ci_w)
                drawn.append((f"{g_val}, {h_val}", vals, ci_w))
            at = pos + apart * offsets[h_i]
            keys += _estimate(
                ax, at, means_h, cis_h, mean, bar, h_i, len(hues), col, z=4, line=joined, label=str(h_val)
            )
        cells, seen, halves = zip(*drawn)
        attach_categories(ax, cells, seen, mean_marks(seen, halves, bar is not None), y, points=dots is not None)

        ax.set_xlim(-0.45, len(groups) - 0.55)
        _name_categories(ax, groups)
        ax.set_xlabel(_axis_label(x), fontproperties=house_font(active.font_size))
        ax.set_ylabel(_axis_label(y), fontproperties=house_font(active.font_size))
        key = look("legend") if keys else None
        if key is not None:
            styled_legend(ax, active, key, handles=keys, labels=[str(h) for h in hues])
        note(f"Colours: {hue}.")
        _note_points(dots, mean, bar, counts, data, ci=ci)
        _draw_behavior_brackets(ax, p_values, stars, active, kind, groups, pos, hues=hues, offsets=offsets, apart=apart)
        return ax

    if kind == "paired_points":
        groups, arrays, halves, x_lbl, y_lbl = _groups_with_ci(data, x, y, order, ci=ci)
        people = _values_per_person(data, x_lbl, y_lbl, groups, arrays, subject)

        ax = new_ax(ax, figsize=_figsize(groups), mode="behavior", style=style)
        active = with_colors(apply_style(ax, style, n_series=len(groups)), colors, groups)
        pos = np.arange(len(groups), dtype=float)

        # Draw within-subject connecting lines
        line_kw = dict(color="#B0B0B0", lw=0.45, alpha=0.45, zorder=2)
        for person in people:
            has = np.isfinite(person)
            if has.sum() > 1:
                tag("link", *ax.plot(pos[has], person[has], **line_kw))
                note("Grey lines join the values of one subject.")

        for i, vals in enumerate(arrays):
            col = active.colors[i % len(active.colors)]
            dots = ax.scatter(np.full(vals.size, pos[i]), vals, s=8, color=col, alpha=0.38, lw=0, zorder=3)
            tag("point", dots, item=i)
            if not ci:
                continue
            m, half = float(np.mean(vals)), halves[i]
            mean = ax.errorbar(  # ink bars: in the group colour they would sink into the column of dots
                [pos[i]],
                [m],
                yerr=[half],
                color=active.ink,
                marker="o",
                markersize=4.8,
                markerfacecolor=col,
                markeredgecolor=active.ink,
                markeredgewidth=0.6,
                ecolor=active.ink,
                elinewidth=1.4,
                capsize=2.2,
                capthick=1.1,
                zorder=5,
            )
            tag("estimate", mean[0], item=i)
            tag("errorbar", *mean[1], *mean[2], item=i)
        _note_points(
            True, True if ci else None, True if ci else None, {g: v.size for g, v in zip(groups, arrays)}, data, ci=ci
        )

        ax.set_xlim(-0.42, len(groups) - 0.58)
        _name_categories(ax, groups)
        ax.set_xlabel(_axis_label(x_lbl), fontproperties=house_font(active.font_size))
        ax.set_ylabel(_axis_label(y_lbl), fontproperties=house_font(active.font_size))
        _draw_behavior_brackets(ax, p_values, stars, active, kind, groups, pos)
        return ax

    if kind == "point_ci":
        groups, arrays, halves, x_lbl, y_lbl = _groups_with_ci(data, x, y, order, ci=ci)

        ax = new_ax(ax, figsize=_figsize(groups), mode="behavior", style=style)
        active = with_colors(apply_style(ax, style, n_series=len(groups)), colors, groups)
        look = part_looks("points", active)
        dots, mean, bar = look("point") if show_points else None, look("estimate"), _ci_bar(look, ci)
        pos = np.arange(len(groups), dtype=float)
        rng = np.random.default_rng(0)

        for i, vals in enumerate(arrays):
            col = active.colors[i % len(active.colors)]
            if dots is not None and vals.size > 0:
                jitter = rng.uniform(-0.14, 0.14, size=vals.size)
                _dots(ax, pos[i] + jitter, vals, dots, i, len(groups), col)
            m, half = float(np.mean(vals)), halves[i]
            _estimate(ax, [pos[i]], [m], [half], mean, bar, i, len(groups), col, z=5)
        marks = mean_marks(arrays, halves, bar is not None)
        attach_categories(ax, groups, arrays, marks, y_lbl, points=dots is not None)
        _note_points(dots, mean, bar, {str(g): v.size for g, v in zip(groups, arrays)}, data, ci=ci)

        ax.set_xlim(-0.45, len(groups) - 0.55)
        _name_categories(ax, groups)
        ax.set_xlabel(_axis_label(x_lbl), fontproperties=house_font(active.font_size))
        ax.set_ylabel(_axis_label(y_lbl), fontproperties=house_font(active.font_size))
        _draw_behavior_brackets(ax, p_values, stars, active, kind, groups, pos)
        return ax

    if beside:
        groups, hues, cells = _groups_by_hue(data, x, y, hue, order, hue_order, ci)
        _, series, arrays, halves = zip(*cells)
        step = 0.76 / len(hues)
        pos = np.array([g + step * (h - 0.5 * (len(hues) - 1)) for g, h, *_ in cells])
        width, names, x_lbl, y_lbl = 0.86 * step, [f"{groups[g]}, {hues[h]}" for g, h, *_ in cells], x, y
        bracket_extra: dict[str, Any] = {"hues": hues, "cells": cells}
        side: float | None = 0.5
    else:
        groups, arrays, halves, x_lbl, y_lbl = _groups_with_ci(data, x, y, order, ci=ci)
        hues, series, names, pos = groups, range(len(groups)), groups, np.arange(len(groups), dtype=float)
        width, side = _room(kind, len(groups))
        bracket_extra = {}

    step_mm = 13.0 if kind == "raincloud" else 8.0 * len(hues) if beside else LAYOUT_TOKENS.behavior_cond_step_mm
    ax = new_ax(ax, figsize=_figsize(groups, step_mm), mode="behavior", style=style)
    active = with_colors(apply_style(ax, style, n_series=len(hues)), colors, hues)
    cols = [active.colors[i % len(active.colors)] for i in series]
    rng = np.random.default_rng(0)

    if kind == "raincloud":
        for i, vals in enumerate(arrays):
            col = active.colors[i % len(active.colors)]
            # Half-violin cloud (low saturation KDE) on the right side of each condition
            if vals.size >= 3 and float(np.std(vals)) > 0:
                try:
                    from scipy.stats import gaussian_kde

                    kde = gaussian_kde(vals)
                    y_grid = np.linspace(float(np.min(vals)), float(np.max(vals)), 80)
                    dens = kde(y_grid)
                    dens = dens / max(float(np.max(dens)), 1e-12) * 0.34
                    base = pos[i] + 0.04
                    cloud = ax.fill_betweenx(y_grid, base, base + dens, color=col, alpha=0.22, lw=0, zorder=2)
                    tag("density", cloud, item=i)
                    tag("density", *ax.plot(base + dens, y_grid, color=col, lw=0.7, alpha=0.75, zorder=2), item=i)
                except Exception:
                    pass
            # One jittered dot per subject on the left side
            jitter = rng.uniform(-0.10, 0.10, size=vals.size)
            dots = ax.scatter(
                np.full(vals.size, pos[i] - 0.14) + jitter, vals, s=8, color=col, alpha=0.52, lw=0, zorder=3
            )
            tag("point", dots, item=i)
            # IQR bar + median dot
            _quartile_mark(ax, pos[i] + 0.04, vals, col, i)
        attach_categories(ax, names, arrays, median_marks(arrays), y_lbl, points=True)
    elif kind in ("bar", "box"):
        shown = (pos, arrays, series, cols, width)
        shapes = _boxes(ax, shown, show_points) if kind == "box" else _bars(ax, shown, halves, active.ink)
        if show_points:
            _every_dot(ax, shown)
        if beside:
            legend_above(ax, active, handles=_named(shapes, series, hues))
            note(f"Colours: {hue}.")
        if kind == "bar":
            note("Bars: mean.")
            counts = {g: v.size for g, v in zip(names, arrays)}
            _note_points(None, None, None if ci in (False, None) else True, counts, data, ci=ci)
            marks = mean_marks(arrays, halves, ci not in (False, None))
            attach_categories(ax, names, arrays, marks, y_lbl, points=bool(show_points))
    elif kind == "line":
        means, halves = zip(*map(_mean_ci95, arrays))
        ax.errorbar(pos, means, yerr=halves, color=active.colors[0], marker="o", ms=4, lw=1.2, capsize=2.5)
    elif kind == "violin":
        parts = ax.violinplot(arrays, positions=pos, widths=0.6, showextrema=False)
        for i, (body, vals) in enumerate(zip(parts["bodies"], arrays)):
            col = active.colors[i % len(active.colors)]
            body.set(facecolor=to_rgba(col, 0.30), edgecolor=col, linewidth=0.9, alpha=None)
            tag("density", body, item=i)
            _quartile_mark(ax, pos[i], vals, col, i)
    else:  # scatter
        for i, vals in enumerate(arrays):
            col = active.colors[i % len(active.colors)]
            jitter = rng.uniform(-0.15, 0.15, size=vals.size)
            ax.scatter(np.full(vals.size, pos[i]) + jitter, vals, s=14, color=col, alpha=0.75, lw=0, zorder=3)

    if side:
        ax.set_xlim(-side, len(groups) - 1 + side)
    _name_categories(ax, groups)
    if kind == "raincloud":
        ax.set_xlim(-0.48, len(groups) - 0.52)
    _note_spread_kind(kind, names, arrays, data, show_points)
    _note_repeated_rows(kind, data)
    ax.set_xlabel(_axis_label(x_lbl), fontproperties=house_font(active.font_size))
    ax.set_ylabel(_axis_label(y_lbl), fontproperties=house_font(active.font_size))
    _draw_behavior_brackets(ax, p_values, stars, active, kind, groups, pos, **bracket_extra)
    return ax


def circular_layout(
    labels: Sequence[str],
    *,
    node_groups: Mapping[str, Sequence[int | str]] | Sequence[Any] | None = None,
    start_pos: float = 90.0,
    group_sep: float = 10.0,
) -> tuple[np.ndarray, list[Any] | None]:
    """Compute node angles (in radians) around a unit circle with optional group angular gaps.

    Parameters
    ----------
    labels : sequence of str
        Node names of length ``n_nodes``.
    node_groups : Mapping[str, sequence of int | str] | sequence | None, optional
        Either a mapping ``{group_name: [node_indices_or_labels]}`` or a per-node sequence
        of group labels of length ``n_nodes``.
    start_pos : float, default 90.0
        Starting angle in degrees (90.0 places the first node at the top).
    group_sep : float, default 10.0
        Angular gap in degrees inserted between adjacent groups when ``node_groups`` is provided.

    Returns
    -------
    tuple[np.ndarray, list | None]
        ``(angles_rad, per_node_group_ids)`` aligned to the input ``labels`` order.
    """
    n = len(labels)
    if n < 2:
        raise ValueError(f"circular_layout requires at least 2 nodes; got {n}.")
    start_rad = np.deg2rad(float(start_pos))
    if node_groups is None:
        angles = start_rad + np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        return angles, None

    if isinstance(node_groups, Mapping):
        if not node_groups:
            raise ValueError("node_groups mapping must not be empty.")
        label_to_idx = {str(lbl): i for i, lbl in enumerate(labels)}
        ordered_groups: list[tuple[Any, list[int]]] = []
        seen: set[int] = set()
        for g_key, members in node_groups.items():
            idx_list: list[int] = []
            for m in members:
                if isinstance(m, (int, np.integer)) and not isinstance(m, (bool, np.bool_)):
                    mi = int(m)
                    if not (0 <= mi < n):
                        raise ValueError(f"node_groups index {mi} out of range [0, {n}).")
                elif str(m) in label_to_idx:
                    mi = label_to_idx[str(m)]
                else:
                    raise ValueError(f"Unknown node {m!r} in node_groups[{g_key!r}].")
                if mi in seen:
                    raise ValueError(f"Duplicate node {m!r} across node_groups.")
                seen.add(mi)
                idx_list.append(mi)
            if idx_list:
                ordered_groups.append((g_key, idx_list))
        if len(seen) != n:
            missing = [labels[i] for i in range(n) if i not in seen]
            raise ValueError(f"node_groups must assign every node; missing {missing!r}.")
    else:
        g_seq = list(node_groups)
        if len(g_seq) != n:
            raise ValueError(f"node_groups length ({len(g_seq)}) must match number of nodes ({n}).")
        group_map: dict[Any, list[int]] = {}
        for idx, g_id in enumerate(g_seq):
            group_map.setdefault(g_id, []).append(idx)
        ordered_groups = list(group_map.items())

    n_groups = len(ordered_groups)
    sep_deg = float(group_sep) if n_groups > 1 else 0.0
    total_sep = sep_deg * n_groups
    if total_sep >= 360.0:
        raise ValueError(f"Total group separation ({total_sep} deg) must be less than 360 deg.")
    avail_deg = 360.0 - total_sep
    step_deg = avail_deg / float(n)

    angles_deg = np.zeros(n, dtype=float)
    per_node_groups: list[Any] = [None] * n
    cursor = float(start_pos)
    for g_key, members in ordered_groups:
        for mi in members:
            angles_deg[mi] = cursor
            per_node_groups[mi] = g_key
            cursor += step_deg
        cursor += sep_deg
    return np.deg2rad(angles_deg), per_node_groups


def _draw_conn_circle(
    ax: Axes,
    mat: np.ndarray,
    node_labels: list[str],
    *,
    lo: float,
    hi: float,
    use_cmap: Any,
    threshold: float | None,
    top_k: int | None,
    n_lines: int | None,
    bundling: float,
    node_groups: Mapping[str, Sequence[int | str]] | Sequence[Any] | None,
    node_colors: Sequence[Any] | Mapping[Any, Any] | None,
    node_angles: Sequence[float] | np.ndarray | None,
    symmetrize: bool,
    cax: Axes | None,
    active: Any,
) -> Axes:
    """Shared circular connectogram renderer with quadratic Bezier bundling, grouping, radial labels, and colorbar."""
    from matplotlib import colormaps
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import PathCollection
    from matplotlib.colors import Normalize
    from matplotlib.path import Path

    n = mat.shape[0]
    if not np.allclose(mat, mat.T, equal_nan=True):
        if symmetrize:
            mat = 0.5 * (mat + mat.T)
        else:
            raise ValueError(
                "Connectivity matrix for a connectogram must be symmetric (np.allclose(mat, mat.T)); "
                "pass symmetrize=True to average mat and mat.T."
            )

    if top_k is not None and n_lines is not None and int(top_k) != int(n_lines):
        raise ValueError(
            f"Conflicting edge caps: top_k={top_k!r} and n_lines={n_lines!r} must match if both are given."
        )
    edge_cap = top_k if top_k is not None else n_lines
    if edge_cap is not None:
        edge_cap = int(edge_cap)
        if edge_cap < 0:
            raise ValueError(f"top_k / n_lines must be non-negative; got {edge_cap}.")

    bundling_f = float(bundling)
    if not np.isfinite(bundling_f) or not (0.0 <= bundling_f <= 1.0):
        raise ValueError(f"bundling must be a finite float in [0, 1]; got {bundling!r}.")

    if node_angles is not None:
        angles = np.asarray(node_angles, dtype=float).ravel()
        if angles.shape != (n,) or not np.isfinite(angles).all():
            raise ValueError(f"node_angles must be a finite 1-D array of length {n}.")
        per_node_groups = None
        if node_groups is not None:
            _, per_node_groups = circular_layout(node_labels, node_groups=node_groups)
    else:
        angles, per_node_groups = circular_layout(node_labels, node_groups=node_groups)

    xs, ys = np.cos(angles), np.sin(angles)
    cm = colormaps.get_cmap(use_cmap)
    norm = Normalize(vmin=lo, vmax=hi)
    thresh = 0.0 if threshold is None else float(threshold)

    tri_i, tri_j = np.triu_indices(n, k=1)
    tri_vals = mat[tri_i, tri_j].astype(float, copy=False)
    keep = np.isfinite(tri_vals) & (np.abs(tri_vals) >= thresh)
    ei = tri_i[keep]
    ej = tri_j[keep]
    evals = tri_vals[keep]

    if edge_cap is not None:
        if edge_cap == 0:
            ei = ei[:0]
            ej = ej[:0]
            evals = evals[:0]
        elif evals.size > edge_cap:
            top_idx = np.argpartition(np.abs(evals), -edge_cap)[-edge_cap:]
            ei = ei[top_idx]
            ej = ej[top_idx]
            evals = evals[top_idx]

    if evals.size > 0:
        # Sort ascending by magnitude so strongest connections are drawn last
        order = np.argsort(np.abs(evals), kind="mergesort")
        ei = ei[order]
        ej = ej[order]
        evals = evals[order]

        denom = max(abs(lo), abs(hi), 1e-9)
        strength = np.minimum(1.0, np.abs(evals) / denom)
        rgba = np.asarray(cm(norm(evals)), dtype=float)
        rgba[:, 3] = 0.35 + 0.55 * strength
        linewidths = 0.6 + 2.2 * strength

        p0x, p0y = xs[ei], ys[ei]
        p2x, p2y = xs[ej], ys[ej]
        scale_mid = 0.5 * (1.0 - bundling_f)
        p1x = scale_mid * (p0x + p2x)
        p1y = scale_mid * (p0y + p2y)

        verts = np.empty((evals.size, 3, 2), dtype=float)
        verts[:, 0, 0] = p0x
        verts[:, 0, 1] = p0y
        verts[:, 1, 0] = p1x
        verts[:, 1, 1] = p1y
        verts[:, 2, 0] = p2x
        verts[:, 2, 1] = p2y

        codes = (Path.MOVETO, Path.CURVE3, Path.CURVE3)
        paths = [Path(v, codes) for v in verts]
        coll = PathCollection(
            paths,
            facecolors="none",
            edgecolors=rgba,
            linewidths=linewidths,
            zorder=2.5,
        )
        tag("edge", ax.add_collection(coll, autolim=False))

    # Resolve node colors
    if node_colors is not None:
        if isinstance(node_colors, Mapping):
            if per_node_groups is None:
                resolved_colors = [node_colors.get(lbl, active.colors[0]) for lbl in node_labels]
            else:
                resolved_colors = [node_colors.get(g, active.colors[0]) for g in per_node_groups]
        else:
            col_list = list(node_colors)
            if len(col_list) != n:
                raise ValueError(f"node_colors length ({len(col_list)}) must match matrix size ({n}).")
            resolved_colors = col_list
    elif per_node_groups is not None:
        uniq_groups = list(dict.fromkeys(per_node_groups))
        g_color = {g: active.colors[gi % len(active.colors)] for gi, g in enumerate(uniq_groups)}
        resolved_colors = [g_color[g] for g in per_node_groups]
    else:
        resolved_colors = [active.colors[0]] * n

    nodes = ax.scatter(xs, ys, s=30 if n <= 24 else 18, c=resolved_colors, edgecolor="white", lw=0.6, zorder=4)
    tag("node", nodes)

    # Radial upright node labels outside the circle
    lbl_size = float(active.tick_size)
    r_lbl = 1.09 if n <= 20 else 1.11
    for ang, x0, y0, lbl in zip(angles, xs, ys, node_labels):
        deg = float(np.degrees(ang) % 360.0)
        if 90.0 < deg < 270.0:
            rot = deg - 180.0
            ha = "right"
        else:
            rot = deg
            ha = "left"
        text = ax.text(
            r_lbl * x0,
            r_lbl * y0,
            lbl,
            ha=ha,
            va="center",
            rotation=rot,
            rotation_mode="anchor",
            fontsize=lbl_size,
            color=active.ink,
            fontproperties=house_font(lbl_size),
            zorder=5,
        )
        tag("name", text)

    ax.set_xlim(-1.48, 1.48)
    ax.set_ylim(-1.48, 1.48)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    sm = ScalarMappable(norm=norm, cmap=cm)
    sm.set_array([])
    ax._brainplot_conn_mappable = sm
    if cax is not None:
        bar = ax.figure.colorbar(sm, cax=cax)
        style_colorbar(bar, vlim=(lo, hi), label="Connectivity")
    return ax


def plot_conn(
    matrix: Any,
    *,
    labels: Sequence[str] | None = None,
    kind: str = "matrix",
    vlim: tuple[float, float] | None = None,
    cmap: str | Any | None = None,
    threshold: float | None = None,
    top_k: int | None = None,
    n_lines: int | None = None,
    bundling: float = 0.7,
    node_groups: Mapping[str, Sequence[int | str]] | Sequence[Any] | None = None,
    node_colors: Sequence[Any] | Mapping[Any, Any] | None = None,
    node_angles: Sequence[float] | np.ndarray | None = None,
    symmetrize: bool = False,
    ax: Axes | None = None,
    cax: Axes | None = None,
    style: str | Style | None = None,
) -> Axes:
    """Draw a functional connectivity matrix or circular connectogram on one Axes.

    Parameters
    ----------
    matrix : array-like | pandas.DataFrame
        Square ``(n_nodes, n_nodes)`` connectivity matrix.
    labels : sequence of str | None, optional
        Node labels (inferred from DataFrame columns/index when available).
    kind : {'matrix', 'circle'}, default 'matrix'
        Heatmap matrix or circular node-and-edge layout.
    vlim : tuple[float, float] | None, optional
        Explicit color limits ``(vmin, vmax)``.
    cmap : str | Colormap | None, optional
        Colormap override (default ``'RdBu_r'`` for signed or ``'viridis'`` for non-negative).
    threshold : float | None, optional
        Optional absolute threshold below which connections are masked/hidden.
    top_k : int | None, optional
        Maximum number of strongest edges to draw in ``kind='circle'``.
    n_lines : int | None, optional
        MNE-Connectivity alias for ``top_k``. Raises ``ValueError`` if both are given with different values.
    bundling : float, default 0.7
        Quadratic Bezier pull toward the circle center in ``[0, 1]`` for ``kind='circle'``.
    node_groups : Mapping | sequence | None, optional
        Group assignment for ``kind='circle'`` to insert angular gaps and color nodes by group.
    node_colors : sequence | Mapping | None, optional
        Explicit per-node or per-group colors for ``kind='circle'``.
    node_angles : array-like of float | None, optional
        Explicit node angles in radians for ``kind='circle'``.
    symmetrize : bool, default False
        If True, symmetrize asymmetric matrices as ``0.5 * (mat + mat.T)`` in ``kind='circle'``;
        otherwise asymmetric matrices raise ``ValueError``.
    ax, cax : matplotlib.axes.Axes | None, optional
        Target plotting Axes and optional colorbar Axes in the same Figure.
    style : str | Style | None, optional
        Per-call brainplot style override.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes containing the connectivity plot.
    """
    if kind not in ("matrix", "circle"):
        raise ValueError("kind must be 'matrix' or 'circle'.")
    mod = (type(matrix).__module__ or "").split(".", 1)[0]
    if mod == "pandas" and hasattr(matrix, "to_numpy"):
        if hasattr(matrix, "index") and hasattr(matrix, "columns"):
            row_names = [str(r) for r in matrix.index]
            col_names = [str(c) for c in matrix.columns]
            if row_names != col_names:
                raise ValueError(
                    f"Connectivity DataFrame row and column names differ "
                    f"(rows: {row_names[:5]}, columns: {col_names[:5]})."
                )
        if labels is None:
            labels = [str(c) for c in matrix.columns]
        mat = normalize_2d_array(matrix.to_numpy(), name="matrix", allow_1d=False, finite=True)
    else:
        mat = normalize_2d_array(matrix, name="matrix", allow_1d=False, finite=True)
    if mat.shape[0] != mat.shape[1] or mat.shape[0] < 2:
        raise ValueError(f"Connectivity matrix must be square (n >= 2); got shape {mat.shape}.")
    n = mat.shape[0]
    node_labels = [f"N{i + 1}" for i in range(n)] if labels is None else [str(s) for s in labels]
    if len(node_labels) != n:
        raise ValueError(f"labels length ({len(node_labels)}) must match matrix size ({n}).")

    if vlim is None:
        if np.min(mat) >= 0:
            lo, hi = 0.0, float(np.max(mat)) or 1.0
            default_cmap = MAGNITUDE_CMAP
        else:
            peak = float(np.max(np.abs(mat))) or 1.0
            lo, hi = -peak, peak
            default_cmap = ERP_CMAP
    else:
        lo, hi = map(float, vlim)
        if not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError("vlim must be a pair of finite increasing limits.")
        default_cmap = ERP_CMAP if lo < 0 < hi else MAGNITUDE_CMAP
    use_cmap = default_cmap if cmap is None else cmap

    if kind == "circle" and ax is None:
        h_in = 3.8 if n <= 16 else (4.8 if n <= 24 else min(7.2, 5.6 + max(0, n - 32) * 0.06))
        w_in = h_in + 1.0
        ax = new_ax(ax, figsize=(w_in, h_in), mode="matrix", style=style)
    else:
        ax = new_ax(ax, mode="matrix", style=style)
    _validate_cax(ax, cax)
    active = apply_style(ax, style)

    if kind == "matrix":
        shown = np.ma.masked_where(np.abs(mat) < float(threshold), mat) if threshold is not None else mat
        im = ax.imshow(shown, cmap=use_cmap, vmin=lo, vmax=hi, aspect="equal", interpolation="nearest")
        tag("image", im)
        ax.apply_aspect()
        cell = ax.get_window_extent().height / ax.figure.dpi * 72.0 / n
        need = active.tick_size * 2**0.5  # slanted names stand closer than their ticks
        named = np.arange(0, n, max(1, int(np.ceil(need / cell))))  # as many as fit
        ax.set_xticks(named, [node_labels[i] for i in named], rotation=45, ha="right", fontsize=active.tick_size)
        ax.set_yticks(named, [node_labels[i] for i in named], fontsize=active.tick_size)
        if cax is not None:
            bar = ax.figure.colorbar(im, cax=cax)
            style_colorbar(bar, vlim=(lo, hi), label="Connectivity")
        return ax

    return _draw_conn_circle(
        ax,
        mat,
        node_labels,
        lo=lo,
        hi=hi,
        use_cmap=use_cmap,
        threshold=threshold,
        top_k=top_k,
        n_lines=n_lines,
        bundling=bundling,
        node_groups=node_groups,
        node_colors=node_colors,
        node_angles=node_angles,
        symmetrize=symmetrize,
        cax=cax,
        active=active,
    )


def refuse_distribution_y(kind: str, kwargs: dict[str, Any]) -> None:
    """Refuse raincloud-style ``x='condition', y='rt'`` calls on histogram/ecdf/qq."""
    if "y" in kwargs:
        y_col = kwargs.pop("y")
        x_col = kwargs.get("x")
        hint = f'x="{y_col}", hue="{x_col}"' if x_col and y_col else 'x="rt", hue="condition"'
        raise ValueError(f"{kind} takes the values in x= and the groups in hue=, not x=/y=; write {hint}.")


def all_levels(data: Any, shown: Sequence[str]) -> list[str]:
    """The levels of ``hue`` in the table a split figure was cut from, in one order for all panels; else ``shown``."""
    return list(getattr(data, "attrs", {}).get(LEVELS) or shown)


def plot_distribution(
    data: Any,
    *,
    x: str | None = None,
    hue: str | None = None,
    kind: str = "ecdf",
    bins: Any = "auto",
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    ax: Axes | None = None,
    style: str | Style | None = None,
) -> Axes:
    """Draw a distribution diagnostic plot (ECDF, histogram, or QQ) on one Axes.

    Parameters
    ----------
    data : pandas.DataFrame | Mapping[str, array-like] | array-like
        Observations as a DataFrame, mapping of group -> values, or 1-D/2-D numeric array.
    x : str | None, optional
        Numeric value column (for DataFrame input).
    hue : str | None, optional
        Optional grouping column (for DataFrame input).
    kind : {'ecdf', 'hist', 'qq'}, default 'ecdf'
        Distribution plot type.
    bins : int | str | array-like, default 'auto'
        Number or edges of the histogram bins, as NumPy takes them; all groups share them.
    colors : sequence | mapping | None, optional
        One colour per group, in order or by name.
    ax : matplotlib.axes.Axes | None, optional
        Target Axes; created automatically if None.
    style : str | Style | None, optional
        Per-call brainplot style override.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes containing the distribution plot.
    """
    valid_kinds = ("ecdf", "hist", "qq")
    if kind not in valid_kinds:
        raise ValueError(f"kind must be one of {valid_kinds}; got {kind!r}.")

    is_df = hasattr(data, "columns")
    if is_df and x is None:
        x = _only_value_column(data, hue, "distribution data")
    if is_df:
        if x not in data.columns:
            raise ValueError(f"Column {x!r} not found in distribution data; available: {list(data.columns)}.")
        import pandas as pd

        if not pd.api.types.is_numeric_dtype(data[x]):
            raise ValueError(
                f'{x!r} is not a numeric column; put the values in x= and the groups in hue= (e.g. x="rt", hue="{x}").'
            )

    if hue is None and is_df:
        vals = np.asarray(data[x], dtype=float)
        groups, arrays, val_lbl = [""], [vals[np.isfinite(vals)]], x
    else:
        if not is_df and not isinstance(data, Mapping):
            cand = np.asarray(data)
            if cand.ndim == 2 and cand.shape[0] > cand.shape[1]:
                raise ValueError(
                    f"distribution data has {cand.shape[0]} rows and {cand.shape[1]} columns; "
                    "rows are treated as groups. Pass data.T or {name: values}."
                )
        groups, arrays, _, val_lbl = _grouped_arrays(data, x=hue, y=x, name="distribution data")
        if not is_df and not isinstance(data, Mapping) and getattr(data, "name", None):
            val_lbl = str(data.name)
    levels = all_levels(data, groups)
    series = sorted(zip(map(levels.index, groups), groups, arrays), key=lambda s: s[0])
    ax = new_ax(ax, mode="erp", style=style)
    active = apply_style(ax, style, n_series=len(levels))
    active, dash = with_colors_and_dashes(active, colors, levels)

    if kind == "ecdf":
        ax._brainplot_fixed_y = True  # no room for the key above a probability of 1
        for i, g, vals in series:
            s = np.sort(vals)
            p = np.arange(1, s.size + 1, dtype=float) / s.size
            col = active.colors[i % len(active.colors)]
            name = g if len(levels) > 1 else None
            tag("line", *ax.step(s, p, where="post", color=col, lw=1.2, ls=dash[i], label=name), item=i)
        ax.set_xlabel(_axis_label(val_lbl), fontproperties=house_font())
        ax.set_ylabel("Cumulative probability", fontproperties=house_font())
        ax.set_ylim(0.0, 1.02)
    elif kind == "hist":
        edges = np.histogram_bin_edges(np.concatenate(arrays), bins=bins)  # one set of bins, or counts do not compare
        for i, g, vals in series:
            col = active.colors[i % len(active.colors)]
            name = g if len(levels) > 1 else None
            _, _, bars = ax.hist(vals, bins=edges, color=col, alpha=0.45, edgecolor=col, lw=0.7, label=name)
            tag("bar", *bars, item=i)
        ax.set_xlabel(_axis_label(val_lbl), fontproperties=house_font())
        ax.set_ylabel("Count", fontproperties=house_font())
    elif kind == "qq":
        from scipy.stats import norm

        for i, g, values in series:
            vals, col = np.sort(values), active.colors[i % len(active.colors)]
            theo = norm.ppf((np.arange(1, vals.size + 1) - 0.5) / vals.size)
            name = g if len(levels) > 1 else None
            tag("point", ax.scatter(theo, vals, s=12, color=col, alpha=0.8, lw=0, label=name), item=i)
            slope, intercept = np.polyfit(theo, vals, 1) if vals.size >= 2 else (1.0, 0.0)
            line = ax.plot(theo, slope * theo + intercept, color=active.ink if name is None else col, lw=0.8, ls="--")
            tag("fit", *line, item=i)
        ax.set_xlabel("Theoretical quantiles", fontproperties=house_font())
        ax.set_ylabel(f"Sample quantiles ({_axis_label(val_lbl)})", fontproperties=house_font())

    if len(levels) > 1:
        legend_above(ax, active)
    return ax


def _contrast_ink(color: str) -> str:
    """Keep white state labels wherever they meet the text contrast gate."""
    return "white" if contrast_ratio("white", color) >= 3.0 else "black"


def state_labels(states: Any) -> np.ndarray:
    """The labels as an array of one or two dimensions, or an error that says what was given instead."""
    labels = np.asarray(states, dtype=object)
    if labels.ndim not in (1, 2):
        raise TypeError(f"states must be one state label per sample; got {type(states).__name__}.")
    if any(isinstance(v, (float, np.floating)) and not float(v).is_integer() for v in labels.flat):
        raise ValueError("states must be labels such as 'S1' or 1, not amplitudes or NaN.")
    return labels


def _is_transition_matrix(states: Any) -> bool:
    arr = np.asarray(states)
    if arr.ndim == 3 and arr.shape[1] == arr.shape[2] and arr.shape[1] >= 2:
        return True
    if arr.ndim == 2 and arr.shape[0] == arr.shape[1] and arr.shape[0] >= 2:
        return bool(np.issubdtype(arr.dtype, np.floating))
    return False


def _prepare_transition_matrix(states: Any, state_order: Sequence[Any] | None, self_transitions: bool):
    arr = np.asarray(states, dtype=float)
    if arr.ndim == 3:
        k = arr.shape[1]
        for idx in range(arr.shape[0]):
            rs = arr[idx].sum(axis=1)
            if not np.allclose(rs, 1.0, atol=1e-2):
                raise ValueError(
                    f"Transition matrix {idx} rows must add up to 1; got row sums {np.round(rs, 4).tolist()}."
                )
        probs = np.mean(arr, axis=0)
    else:
        k = arr.shape[0]
        rs = arr.sum(axis=1)
        if not np.allclose(rs, 1.0, atol=1e-2):
            raise ValueError(f"Transition matrix rows must add up to 1; got row sums {np.round(rs, 4).tolist()}.")
        probs = arr.copy()
    if state_order is not None:
        names = [str(s) for s in state_order]
        if len(names) != k:
            raise ValueError(f"state_order length ({len(names)}) must match matrix size ({k}).")
    else:
        names = [f"S{i + 1}" for i in range(k)]
    return _rescale_without_diagonal(probs, self_transitions), names


def _rescale_without_diagonal(probs: np.ndarray, self_transitions: bool) -> np.ndarray:
    if not self_transitions:
        np.fill_diagonal(probs, 0.0)
        rs = probs.sum(axis=1, keepdims=True)
        probs = np.divide(probs, rs, out=np.zeros_like(probs), where=rs > 0)
    return probs


def _note_transitions(self_transitions: bool) -> None:
    note(
        "The diagonal shows staying in the same state from one sample to the next."
        if self_transitions
        else "Self-transitions on the diagonal are removed and rows are rescaled to sum to 1."
    )


def _transitions_from_labels(raw_seq: np.ndarray, order: Sequence[Any], self_transitions: bool) -> np.ndarray:
    idx_map = {s: i for i, s in enumerate(order)}
    k = len(order)
    mat = np.zeros((k, k), dtype=float)
    for row in np.atleast_2d(raw_seq):  # the end of one person is not followed by the start of the next
        for a, b in zip(row[:-1], row[1:]):
            if a in idx_map and b in idx_map:
                mat[idx_map[a], idx_map[b]] += 1.0
    if not mat.any():
        raise ValueError("transitions needs at least two states in a row; the labels hold none.")
    row_sums = mat.sum(axis=1, keepdims=True)
    return _rescale_without_diagonal(
        np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums > 0), self_transitions
    )


def _draw_transition_matrix(
    states: Any,
    state_order: Sequence[Any] | None,
    self_transitions: bool,
    vlim: tuple[float, float] | None,
    ax: Axes | None,
    style: str | Style | None,
) -> Axes:
    probs, names = _prepare_transition_matrix(states, state_order, self_transitions)
    k = len(names)
    ax = new_ax(ax, mode="erp", style=style)
    active = apply_style(ax, style, n_series=k)
    limits = (0.0, max(float(probs.max()), 1e-6)) if vlim is None else vlim
    few = k <= 8
    look = {"cmap": MAGNITUDE_CMAP, "vlim": limits, "square": True, "ax": ax, "style": style}
    plot_heatmap(probs, row_labels=names, col_labels=names, annotate=few, **look)
    im = ax.images[-1]
    ax.set_xlabel("To state", fontproperties=house_font(active.font_size))
    ax.set_ylabel("From state", fontproperties=house_font(active.font_size))
    if not few:
        cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        style_colorbar(cb, vlim=limits, label="Probability")
    _note_transitions(self_transitions)
    return ax


def _check_seq_orientation(raw_seq: np.ndarray, kind: str) -> None:
    if kind in ("occupancy", "transitions") and raw_seq.ndim == 2 and raw_seq.shape[0] > raw_seq.shape[1]:
        from .summary import _check_labels_orientation

        _check_labels_orientation(raw_seq)


def plot_sequence(
    states: Any,
    *,
    times: Any = None,
    state_order: Sequence[Any] | None = None,
    row_labels: Sequence[str] | None = None,
    colors: Sequence[Any] | Mapping[Any, Any] | None = None,
    show_state_labels: bool = True,
    bar_height: float = 0.76,
    kind: str = "occupancy",
    vlim: tuple[float, float] | None = None,
    self_transitions: bool = True,
    time_unit: str = "ms",
    accessible: bool | None = None,
    grayscale: bool = False,
    hatch: bool | None = None,
    compose: bool = False,
    ax: Axes | None = None,
    style: str | Style | None = None,
) -> Axes:
    """Draw a state sequence summary (occupancy, transitions, or ribbon) on one Axes.

    Parameters
    ----------
    states : array-like | pandas.Series
        1-D sequence of discrete state labels. ``-1`` (Pycrostates), ``None`` and ``'Unassigned'`` mark samples
        without a state: they are no state of their own, and the caption says how many there are.
    times : array-like of float | None, optional
        Optional 1-D time vector in seconds (used when ``kind='ribbon'``).
    state_order : sequence | None, optional
        Explicit ordered list of states.
    colors : sequence | mapping | None, optional
        One colour per state, in order or by name.
    kind : {'occupancy', 'transitions', 'ribbon'}, default 'occupancy'
        Sequence visualization type.
    vlim : (float, float) | None, optional
        Colour range of the transition probabilities; from 0 to the largest one by default.
    accessible, grayscale, hatch : bool, optional
        Overlay hatch patterns on state blocks only when accessibility / grayscale /
        hatch mode is explicitly enabled (Option 8B; default is clean solid color blocks).
    ax : matplotlib.axes.Axes | None, optional
        Target Axes; created automatically if None.
    style : str | Style | None, optional
        Per-call brainplot style override.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes containing the sequence plot.
    """
    from .._tokens import MICROSTATE_HATCHES

    if kind not in ("occupancy", "transitions", "ribbon"):
        raise ValueError("kind must be 'occupancy', 'transitions', or 'ribbon'.")
    if kind == "transitions" and colors is not None:
        raise ValueError("transitions shows probabilities, not states, in colour; change it with cmap=.")
    if kind == "transitions" and _is_transition_matrix(states):
        return _draw_transition_matrix(states, state_order, self_transitions, vlim, ax, style)
    raw_seq = state_labels(states)
    _check_seq_orientation(raw_seq, kind)
    is_2d_ribbon = kind == "ribbon" and raw_seq.ndim == 2
    if is_2d_ribbon:
        if raw_seq.shape[0] == 0 or raw_seq.shape[1] == 0:
            raise ValueError("states sequence must be non-empty.")
        flat_items = raw_seq.ravel()
        order = list(state_order) if state_order is not None else default_state_order(flat_items)
        seq = raw_seq[0]
    else:
        seq = raw_seq.ravel()
        if seq.size == 0:
            raise ValueError("states sequence must be non-empty.")
        order = list(state_order) if state_order is not None else default_state_order(seq)
    if not order:
        raise ValueError("states sequence contains no non-null state labels.")
    note_unlabelled(raw_seq, order)

    strip = (PANEL_SIZE_MM["erp"][0] * MM, 22.0 * MM) if kind == "ribbon" and not is_2d_ribbon else None
    ax = new_ax(ax, figsize=strip, mode="erp", style=style)
    active = apply_style(ax, style, n_series=len(order))
    palette = state_palette(order, colors, active)
    use_hatch = (
        bool(hatch)
        if hatch is not None
        else (bool(accessible) if accessible is not None else (bool(grayscale) or active.accessible))
    )

    if kind == "occupancy":
        counts = np.array([np.sum(seq == s) for s in order], dtype=float)
        fracs = 100.0 * counts / max(counts.sum(), 1.0)
        pos = np.arange(len(order))
        bars = ax.bar(pos, fracs, color=palette[: len(order)], width=0.6, lw=0)
        for i, bar in enumerate(bars):
            tag("bar", bar, item=i)
        if use_hatch:
            for i, bar in enumerate(bars):
                bar.set_hatch(MICROSTATE_HATCHES[i % len(MICROSTATE_HATCHES)])
        _name_categories(ax, [str(s) for s in order])
        ax.set_ylabel("Occupancy (%)", fontproperties=house_font(active.font_size))
        ax.set_xlabel("State", fontproperties=house_font(active.font_size))
    elif kind == "transitions":
        k, names = len(order), [str(s) for s in order]
        probs = _transitions_from_labels(raw_seq, order, self_transitions)
        _note_transitions(self_transitions)
        limits = (0.0, max(float(probs.max()), 1e-6)) if vlim is None else vlim
        few = k <= 8  # few enough cells to print the value in each
        look = {"cmap": MAGNITUDE_CMAP, "vlim": limits, "square": True, "ax": ax, "style": style}
        plot_heatmap(probs, row_labels=names, col_labels=names, annotate=few, **look)
        im = ax.images[-1]
        ax.set_xlabel("To state", fontproperties=house_font(active.font_size))
        ax.set_ylabel("From state", fontproperties=house_font(active.font_size))
        if not few:
            cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            style_colorbar(cb, vlim=limits, label="Probability")
    else:  # ribbon
        from matplotlib.patches import Rectangle

        from ._axes import check_time_unit, time_axis

        check_time_unit(time_unit)
        n_t = raw_seq.shape[1] if is_2d_ribbon else seq.size
        t = validate_times(times, size=n_t) if times is not None else np.arange(n_t, dtype=float)
        dt = float(t[1] - t[0]) if t.size > 1 else 1.0
        t_lo = float(t[0] - 0.5 * dt)
        t_hi = float(t[-1] + 0.5 * dt)
        idx_map = {s: i for i, s in enumerate(order)}
        rows_arr = raw_seq if is_2d_ribbon else raw_seq.reshape(1, -1)
        n_rows = rows_arr.shape[0]
        bh = 1.0 if not is_2d_ribbon else float(bar_height)
        pad_y = 0.5 * (1.0 - bh)
        ax.set_xlim(t_lo, t_hi)
        renderer = measure_on(ax)

        for r_i in range(n_rows):
            row_seq = rows_arr[r_i]
            y_base = (n_rows - 1 - r_i) + pad_y
            start = 0
            while start < row_seq.size:
                s = row_seq[start]
                end = start + 1
                while end < row_seq.size and row_seq[end] == s:
                    end += 1
                if s in idx_map:
                    idx = idx_map[s]
                    col = palette[idx]
                    x0 = float(t[start] - 0.5 * dt)
                    x1 = float(t[end - 1] + 0.5 * dt)
                    span_kw: dict[str, Any] = {"facecolor": col, "edgecolor": "none", "lw": 0}
                    if use_hatch:
                        span_kw["hatch"] = MICROSTATE_HATCHES[idx % len(MICROSTATE_HATCHES)]
                        span_kw["edgecolor"] = "#FFFFFF"
                    block = ax.add_patch(Rectangle((x0, y_base), x1 - x0, bh, **span_kw))
                    tag("state", block, item=idx)
                    if show_state_labels and not is_2d_ribbon:
                        lab = ax.text(
                            0.5 * (x0 + x1),
                            y_base + 0.5 * bh,
                            str(s),
                            ha="center",
                            va="center",
                            fontproperties=house_font(active.tick_size),
                            color=_contrast_ink(col),
                            fontweight="bold",
                            zorder=5,
                        )
                        block_px = np.ptp(ax.transData.transform([(x0, 0.0), (x1, 0.0)])[:, 0])
                        if lab.get_window_extent(renderer).width > 0.85 * block_px:
                            lab.remove()
                        else:
                            lab._brainplot_ribbon_block = block
                            tag("name", lab)
                start = end
        ax.set_xlim(t_lo, t_hi)
        ax.set_ylim(0.0, float(n_rows))
        if is_2d_ribbon:
            ax.set_yticks([n_rows - 0.5 - i for i in range(n_rows)])
            y_labs = list(row_labels) if row_labels is not None else [f"S{i + 1:02d}" for i in range(n_rows)]
            ax.set_yticklabels(y_labs, fontproperties=house_font(active.tick_size), color=active.ink)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0, pad=2.0)
        else:
            ax.set_yticks([])
        if times is not None:
            time_axis(ax, t, time_unit, mode="microstate", style=active)
            ax.set_xlim(t_lo, t_hi)
        else:
            ax.set_xlabel(
                "Sample",
                fontproperties=house_font(active.font_size),
            )
    return ax


_FOREST_EFFECT_COLS = ("effect", "estimate", "emmean", "predicted", "fit")
_FOREST_CI_PAIRS = (
    ("ci_low", "ci_high"),
    ("conf.low", "conf.high"),
    ("lower.CL", "upper.CL"),
    ("asymp.LCL", "asymp.UCL"),
    ("lwr", "upr"),
)
_FOREST_LABEL_COLS = ("label", "labels", "term")


def _is_numeric_values(values: Any) -> bool:
    try:
        arr = np.asarray(values, dtype=float)
        return arr.size > 0
    except (TypeError, ValueError):
        return False


def _forest_effect_col(data: Any) -> str:
    for col in _FOREST_EFFECT_COLS:
        if col in data and _is_numeric_values(data[col]):
            return col
    raise ValueError(f"forest plot needs a numeric column 'effect' or 'estimate'; available: {list(data)}.")


def _drop_forest_intercept(
    eff: np.ndarray, reach: np.ndarray, lbls: list[Any], explicit_labels: bool
) -> tuple[np.ndarray, np.ndarray, list[Any], bool]:
    """Omit ``(Intercept)`` rows by default unless the caller supplied explicit ``labels=``."""
    if explicit_labels or not lbls:
        return eff, reach, lbls, False
    keep = [i for i, lbl in enumerate(lbls) if str(lbl).strip().lower() not in ("(intercept)", "intercept")]
    if len(keep) == len(lbls) or not keep:
        return eff, reach, lbls, False
    eff_out = eff[keep]
    reach_out = reach[:, keep] if reach.ndim == 2 else reach[keep]
    return eff_out, reach_out, [lbls[i] for i in keep], True


def _forest_rows(
    data: Any, ci: Any, labels: Any
) -> tuple[np.ndarray, np.ndarray, list[Any], bool, tuple[str, ...] | None]:
    """Effects, how far their intervals reach (one row, or one below and one above), names, intercept flag, CI cols."""
    eff_col: str | None = None
    if not (hasattr(data, "columns") or isinstance(data, Mapping)):
        eff, table = np.asarray(data, dtype=float), {}
        if eff.ndim != 1:
            raise ValueError(
                f"forest plot array data must be 1-D; got shape {eff.shape}. "
                "For tabular data, pass a DataFrame or dict with an 'effect' or 'estimate' column."
            )
    else:
        eff_col = _forest_effect_col(data)
        eff, table = np.asarray(data[eff_col], dtype=float).ravel(), data
    used: set[str] = {eff_col} if eff_col else set()
    pair = next(((lo, hi) for lo, hi in _FOREST_CI_PAIRS if lo in table and hi in table), None)
    partial = [k for lo, hi in _FOREST_CI_PAIRS for k in (lo, hi) if (lo in table) != (hi in table) and k in table]
    unread = [k for k in table if str(k).lower().startswith("ci") and k not in ("ci", "ci_low", "ci_high")]
    ci_names: tuple[str, ...] | None = None
    if ci is not None:
        reach = np.asarray(ci, dtype=float).ravel()
        ci_names = ("ci",)
    elif "ci" in table:
        reach = np.asarray(table["ci"], dtype=float).ravel()
        used.add("ci")
        ci_names = ("ci",)
    elif pair is not None:
        lo_col, hi_col = pair
        used.update((lo_col, hi_col))
        reach = np.stack([eff - np.asarray(table[lo_col], float), np.asarray(table[hi_col], float) - eff])
        if (reach < -1e-9).any():
            raise ValueError(f"{lo_col} and {hi_col} are the two ends of the interval and must lie around the effect.")
        reach = np.maximum(reach, 0.0)
        ci_names = (lo_col, hi_col)
    elif partial or unread:
        raise ValueError(
            f"The interval in {[*partial, *unread]} was not understood. Name its ends ci_low/ci_high "
            "(or conf.low/conf.high), or put half its width in a column ci."
        )
    else:
        reach = np.zeros_like(eff)
    explicit_labels = labels is not None
    if labels is None:
        lbl_col = next((c for c in _FOREST_LABEL_COLS if c in table), None)
        if lbl_col is not None:
            labels = table[lbl_col]
            used.add(lbl_col)
        else:
            labels = [f"Effect {i + 1}" for i in range(eff.size)]
    if isinstance(table, Mapping) or hasattr(table, "columns"):
        used.update(
            {"effect", "term", "label", "labels", "std.error", "SE", "statistic", "p.value", "df", "group", "component"}
        )
        unused = [str(k) for k in table if k not in used]
        if unused:
            remind(f"Unused columns in forest data were ignored: {', '.join(unused)}.")
    eff, reach, lbls, dropped_int = _drop_forest_intercept(eff, reach, list(labels), explicit_labels)
    return eff, reach, lbls, dropped_int, ci_names


def plot_stats(
    data: Any,
    *,
    x: str | None = None,
    y: str | None = None,
    hue: str | None = None,
    kind: str = "paired",
    ci: Sequence[float] | np.ndarray | None = None,
    labels: Sequence[str] | None = None,
    reference: float | None = 0.0,
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    ax: Axes | None = None,
    style: str | Style | None = None,
) -> Axes:
    """Draw a statistical summary figure (paired, scatter, or forest) on one Axes.

    Parameters
    ----------
    data : pandas.DataFrame | Mapping[str, array-like] | array-like
        Statistical observations or effect sizes.
    x, y : str | None, optional
        Column names for DataFrame input.
    hue : str | None, optional
        Group column colouring the points of ``kind='scatter'`` (one shared fit).
    kind : {'paired', 'scatter', 'forest'}, default 'paired'
        Statistical plot layout.
    ci : array-like | None, optional
        Half the width of each interval for ``kind='forest'``. A table may hold it in a column ``ci``, or the two
        ends of the interval in ``ci_low`` and ``ci_high``.
    labels : sequence of str | None, optional
        Optional row/effect labels for ``kind='forest'``.
    colors : sequence | mapping | None, optional
        One colour per level of ``hue`` for ``kind='scatter'``, in order or by name.
    ax : matplotlib.axes.Axes | None, optional
        Target Axes; created automatically if None.
    style : str | Style | None, optional
        Per-call brainplot style override.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes containing the statistical plot.
    """
    valid_kinds = ("paired", "scatter", "forest")
    if kind not in valid_kinds:
        raise ValueError(f"kind must be one of {valid_kinds}; got {kind!r}.")

    if kind == "paired":
        if labels is not None:
            raise ValueError("labels= names the rows of stats.forest(); it has no effect on stats.paired().")
        return plot_behavior(data, x=x, y=y, kind="paired_points", colors=colors, ax=ax, style=style)
    if kind == "scatter" and labels is not None:
        raise ValueError("labels= names the rows of stats.forest(); it has no effect on stats.scatter().")
    if kind == "forest" and colors is not None:
        raise ValueError("forest draws every effect in one colour; change it with estimate_color=.")

    size = None
    if kind == "forest":  # as high as its rows need
        if hasattr(data, "columns"):
            rows = len(data)
        elif isinstance(data, Mapping) and data:
            rows = np.size(next(iter(data.values())))
        else:
            rows = len(data)
        size = (PANEL_SIZE_MM["erp"][0] * MM, (14.0 + 6.0 * rows) * MM)
    ax = new_ax(ax, figsize=size, mode="erp", style=style)
    active = apply_style(ax, style)

    if kind == "scatter":
        df = normalize_dataframe(data, required_cols=[x, y] if (x and y) else None, name="stats data")
        num_cols = list(df.select_dtypes(include=[np.number]).columns)
        xc = x or (num_cols[0] if len(num_cols) >= 2 else None)
        yc = y or (num_cols[1] if len(num_cols) >= 2 else None)
        if xc is None or yc is None:
            raise ValueError("kind='scatter' requires at least two numeric columns (x and y).")
        xv = np.asarray(df[xc], dtype=float)
        yv = np.asarray(df[yc], dtype=float)
        ok = np.isfinite(xv) & np.isfinite(yv)
        if (dropped := int((~ok).sum())) > 0:
            remind(f"Dropped {dropped} of {ok.size} rows without finite {xc} or {yc}.")
        xv, yv = xv[ok], yv[ok]
        if hue is None:
            active = with_colors(active, colors, [""])
            tag("point", ax.scatter(xv, yv, s=12, color=active.colors[0], alpha=0.65, lw=0))
        else:
            hv = np.asarray(df[hue]).astype(str)[ok]
            levels = all_levels(data, list(dict.fromkeys(hv)))
            active = with_colors(active, colors, levels)
            for i, h in enumerate(levels):
                if h not in hv:
                    continue
                dots = ax.scatter(
                    xv[hv == h],
                    yv[hv == h],
                    s=12,
                    color=active.colors[i % len(active.colors)],
                    alpha=0.7,
                    lw=0,
                    label=h,
                )
                tag("point", dots, item=i)
            legend_above(ax, active, handletextpad=0.2)
        if xv.size >= 2:
            slope, intercept = np.polyfit(xv, yv, 1)
            xs = np.linspace(xv.min(), xv.max(), 50)
            fit = slope * xs + intercept
            sxx = float(((xv - xv.mean()) ** 2).sum())
            if xv.size > 2 and sxx > 0:
                from scipy.stats import t as student_t

                s = float(np.sqrt(((yv - slope * xv - intercept) ** 2).sum() / (xv.size - 2)))
                half = student_t.ppf(0.975, xv.size - 2) * s * np.sqrt(1 / xv.size + (xs - xv.mean()) ** 2 / sxx)
                tag("band", ax.fill_between(xs, fit - half, fit + half, color=active.ink, alpha=0.10, lw=0, zorder=1))
            tag("fit", *ax.plot(xs, fit, color=active.ink, lw=1.0))
        ax.set_xlabel(_axis_label(xc), fontproperties=house_font())
        ax.set_ylabel(_axis_label(yc), fontproperties=house_font())
        return ax

    # forest
    eff, err, lbls, dropped_int, ci_names = _forest_rows(data, ci, labels)
    if eff.size == 0 or not np.isfinite(eff).all():
        raise ValueError("forest plot requires non-empty finite effect sizes.")
    if err.shape[-1:] != eff.shape or not np.isfinite(err).all():
        raise ValueError("ci must be finite and match effect size length.")
    if len(lbls) != eff.size:
        raise ValueError("labels must match effect size length.")
    y_pos = np.arange(eff.size, dtype=float)
    if reference is not None:
        tag("zero_line", ax.axvline(float(reference), color="0.6", lw=0.7, ls="--", zorder=1))
    dots = ax.errorbar(eff, y_pos, xerr=err, fmt="o", color=active.colors[0], ms=4, lw=1.1, capsize=2.5, zorder=3)
    tag("estimate", dots[0])
    tag("errorbar", *dots[1], *dots[2])
    ax.set_yticks(y_pos, [str(s) for s in lbls])
    ax.set_ylim(eff.size - 0.5, -0.5)  # the first effect on top, as in a table
    ax.set_xlabel("Effect size", fontproperties=house_font())
    if ci_names is not None and (err > 0).any():
        note(f"Points show estimates and intervals ({', '.join(ci_names)}) as given by the user.")
    else:
        note("Points show estimates as given by the user.")
    if dropped_int:
        note("Intercept omitted.")
    if reference is not None:
        note(f"Dashed line: {float(reference):g}.")
    return ax


def plot_grammar(
    data: Any,
    *,
    x: str | None = None,
    y: str | None = None,
    hue: str | None = None,
    geom: str = "point",
    ax: Axes | None = None,
    style: str | Style | None = None,
) -> Axes:
    """Draw a lightweight grammar-of-graphics layer (point, line, bar, box) on one Axes.

    Parameters
    ----------
    data : pandas.DataFrame | Mapping[str, array-like]
        Tabular dataset.
    x, y : str | None, optional
        Column names mapped to x and y aesthetics.
    hue : str | None, optional
        Optional grouping column mapped to color.
    geom : {'point', 'line', 'bar', 'box'}, default 'point'
        Geometric layer to draw.
    ax : matplotlib.axes.Axes | None, optional
        Target Axes; created automatically if None.
    style : str | Style | None, optional
        Per-call brainplot style override.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes containing the grammar layer.
    """
    valid_geoms = ("point", "line", "bar", "box")
    if geom not in valid_geoms:
        raise ValueError(f"geom must be one of {valid_geoms}; got {geom!r}.")
    df = normalize_dataframe(data, name="grammar data")
    cols = list(df.columns)
    xc = x or cols[0]
    yc = y or (cols[1] if len(cols) > 1 else cols[0])
    for col in (xc, yc, *([hue] if hue else [])):
        if col not in df.columns:
            raise ValueError(f"Column {col!r} not found in grammar data; available: {cols}.")

    if geom in ("bar", "box") and hue is None:
        return plot_behavior(df, x=xc, y=yc, kind=geom, ax=ax, style=style)

    ax = new_ax(ax, mode="erp", style=style)
    groups = list(dict.fromkeys(df[hue])) if hue else [None]
    active = apply_style(ax, style, n_series=len(groups))

    legend_handles = None
    if geom in ("bar", "box"):
        x_cats = list(dict.fromkeys(df[xc]))
        x_base = np.arange(len(x_cats), dtype=float)
        n_h = max(len(groups), 1)
        slot_w = 0.72 / n_h
        if geom == "bar":
            for i, g in enumerate(groups):
                col = active.colors[i % len(active.colors)]
                offset = (i - (n_h - 1) / 2.0) * slot_w
                positions: list[float] = []
                means: list[float] = []
                sems: list[float] = []
                for j, cat in enumerate(x_cats):
                    vals = np.asarray(df.loc[(df[hue] == g) & (df[xc] == cat), yc], dtype=float)
                    vals = vals[np.isfinite(vals)]
                    if vals.size == 0:
                        continue
                    positions.append(float(x_base[j] + offset))
                    means.append(float(np.mean(vals)))
                    sems.append(float(np.std(vals, ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0)
                if positions:
                    ax.bar(
                        positions,
                        means,
                        yerr=sems,
                        width=slot_w * 0.88,
                        color=col,
                        lw=0,
                        capsize=2.0,
                        error_kw=dict(ecolor=active.ink, elinewidth=0.8, capthick=0.8),
                        label=str(g),
                    )
        else:  # box
            from matplotlib.patches import Patch

            legend_handles = []
            for i, g in enumerate(groups):
                col = active.colors[i % len(active.colors)]
                offset = (i - (n_h - 1) / 2.0) * slot_w
                box_arrays: list[np.ndarray] = []
                box_positions: list[float] = []
                for j, cat in enumerate(x_cats):
                    vals = np.asarray(df.loc[(df[hue] == g) & (df[xc] == cat), yc], dtype=float)
                    vals = vals[np.isfinite(vals)]
                    if vals.size == 0:
                        continue
                    box_arrays.append(vals)
                    box_positions.append(float(x_base[j] + offset))
                if box_arrays:
                    bp_art = ax.boxplot(
                        box_arrays,
                        positions=box_positions,
                        widths=slot_w * 0.78,
                        patch_artist=True,
                        showfliers=False,
                    )
                    for patch in bp_art["boxes"]:
                        patch.set_facecolor(col)
                        patch.set_alpha(0.35)
                        patch.set_edgecolor(col)
                        patch.set_linewidth(0.9)
                    for med in bp_art["medians"]:
                        med.set_color(active.ink)
                        med.set_linewidth(1.1)
                    legend_handles.append(Patch(facecolor=col, edgecolor=col, alpha=0.35, lw=0.9, label=str(g)))
        ax.set_xticks(x_base, [str(c) for c in x_cats])
    else:
        for i, g in enumerate(groups):
            sub = df if g is None else df.loc[df[hue] == g]
            col = active.colors[i % len(active.colors)]
            lbl = str(g) if g is not None else None
            if geom == "point":
                ax.scatter(sub[xc], sub[yc], s=16, color=col, alpha=0.8, lw=0, label=lbl)
            else:  # line
                ax.plot(sub[xc], sub[yc], color=col, lw=1.2, marker="o", ms=3, label=lbl)

    ax.set_xlabel(_axis_label(xc), fontproperties=house_font())
    ax.set_ylabel(_axis_label(yc), fontproperties=house_font())
    if hue is not None:
        if legend_handles is not None:
            ax.legend(handles=legend_handles, frameon=False, fontsize=STYLE["legend.fontsize"], loc="best")
        else:
            ax.legend(frameon=False, fontsize=STYLE["legend.fontsize"], loc="best")
    return ax


def plot_source(
    data: Any,
    *,
    times: Any = None,
    labels: Sequence[str] | None = None,
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    kind: str = "timecourse",
    time_unit: str = "ms",
    ax: Axes | None = None,
    style: str | Style | None = None,
) -> Axes:
    """Draw a 2-D source-space activation time course or envelope on one Axes.

    Accepts ``mne.SourceEstimate`` or 1-D/2-D arrays without requiring ``pyvista``.
    If ``kind='3d'`` is requested, ``pyvista`` is imported lazily.

    Parameters
    ----------
    data : mne.SourceEstimate | array-like
        Source estimate or array of shape ``(n_times,)`` or ``(n_sources, n_times)``.
    times : array-like of float | None, optional
        Strictly increasing sample times in seconds (required for arrays).
    labels : sequence of str | None, optional
        Optional labels when plotting individual ROI traces.
    colors : sequence | mapping | None, optional
        One colour per ROI trace, in order or by label.
    kind : {'timecourse', 'envelope', '3d'}, default 'timecourse'
        ``'timecourse'`` draws up to 6 ROI traces, or every vertex as a hairline with the mean on top;
        ``'envelope'`` draws the mean and min/max envelope across vertices.
    time_unit : {'ms', 's'}, default 'ms'
        Display unit for time ticks.
    ax : matplotlib.axes.Axes | None, optional
        Target Axes; created automatically if None.
    style : str | Style | None, optional
        Per-call brainplot style override.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes containing the source time course.
    """
    if kind in ("3d", "cortical"):
        from .source_3d import plot_source_3d

        return plot_source_3d(data, ax=ax, style=style)
    if kind not in ("timecourse", "envelope"):
        raise ValueError("kind must be 'timecourse', 'envelope', '3d', or 'cortical'.")

    check_time_unit(time_unit)
    mat, t_sec = extract_source_data(data, times=times)
    ax = new_ax(ax, mode="erp", style=style)
    n_series = mat.shape[0] if kind == "timecourse" and mat.shape[0] <= 6 else 0
    if colors is not None and not n_series:
        raise ValueError("colors= is for up to six named traces; change this one with line_color=.")
    if labels is not None and not n_series:
        raise ValueError("labels= is for up to six named ROI traces; it has no effect on an envelope or >6 traces.")
    active = apply_style(ax, style, n_series=n_series or 1)
    names = [labels[i] if labels is not None and i < len(labels) else f"ROI {i + 1}" for i in range(n_series)]
    if names:
        active = with_colors(active, colors, names)

    if kind == "timecourse" and mat.shape[0] > 6:
        from .._house import BUTTERFLY_TRACE
        from .microstate import draw_butterfly

        draw_butterfly(
            ax, t_sec, mat, use_collection=True, color=active.muted, alpha=0.35, lw=BUTTERFLY_TRACE["lw"], zorder=2
        )
        mean = ax.plot(t_sec, mat.mean(axis=0), color=active.colors[0], lw=active.linewidth, zorder=3, label="Mean")
        tag("line", *mean)
        lo, hi = float(mat.min()), float(mat.max())
        ax.set_ylim(lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo) if hi > lo else hi + 1)
        legend_above(ax, active)
    elif kind == "envelope":
        mean = mat.mean(axis=0)
        lo, hi = mat.min(axis=0), mat.max(axis=0)
        col = active.colors[0]
        tag("band", ax.fill_between(t_sec, lo, hi, color=col, alpha=0.18, lw=0, label="Min–Max"))
        tag("line", *ax.plot(t_sec, mean, color=col, lw=1.2, label="Mean"))
        legend_above(ax, active)
    else:
        for i in range(mat.shape[0]):
            col = active.colors[i % len(active.colors)]
            lbl = names[i] if labels or mat.shape[0] > 1 else None
            tag("line", *ax.plot(t_sec, mat[i], color=col, lw=1.1, label=lbl), item=i)
        if mat.shape[0] > 1 or labels is not None:
            legend_above(ax, active)

    if t_sec[0] <= 0.0 <= t_sec[-1]:
        zero_lines(ax, active, v=0)
    time_axis(ax, t_sec, time_unit, mode="waveform")
    ax.set_ylabel("Source amplitude", fontproperties=house_font())
    return ax


def plot_neuro_map(
    data: Any,
    *,
    axis: int = 2,
    slice_index: int | None = None,
    threshold: float | None = None,
    cmap: str | Any | None = None,
    vlim: tuple[float, float] | None = None,
    ax: Axes | None = None,
    cax: Axes | None = None,
    style: str | Style | None = None,
) -> Axes:
    """Draw a 2-D neuroimaging slice from a 2-D/3-D NumPy array or NIfTI image on one Axes.

    Parameters
    ----------
    data : array-like | nibabel.Nifti1Image
        2-D slice ``(H, W)``, 3-D volume ``(X, Y, Z)``, or NIfTI image with ``get_fdata()``.
    axis : {0, 1, 2}, default 2
        Slice axis when *data* is a 3-D volume (0=sagittal, 1=coronal, 2=axial).
    slice_index : int | None, optional
        Slice index along *axis* (defaults to the mid-slice).
    threshold : float | None, optional
        Optional absolute threshold masking sub-threshold voxels.
    cmap : str | Colormap | None, optional
        Colormap override.
    vlim : tuple[float, float] | None, optional
        Explicit color limits ``(vmin, vmax)``.
    ax, cax : matplotlib.axes.Axes | None, optional
        Target plotting Axes and optional colorbar Axes in the same Figure.
    style : str | Style | None, optional
        Per-call brainplot style override.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes containing the slice map.
    """
    raw = data.get_fdata() if hasattr(data, "get_fdata") else data
    arr = np.asarray(raw, dtype=float)
    if arr.ndim == 3:
        if axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1, or 2 for 3-D volume input.")
        idx = arr.shape[axis] // 2 if slice_index is None else int(slice_index)
        if not 0 <= idx < arr.shape[axis]:
            raise ValueError(f"slice_index {idx} is out of bounds for axis {axis} with size {arr.shape[axis]}.")
        slc = np.take(arr, idx, axis=axis)
    elif arr.ndim == 2:
        slc = arr
    else:
        raise ValueError(f"neuro_map data must be 2-D or 3-D; got shape {arr.shape}.")
    if not np.isfinite(slc).any():
        raise ValueError("neuro_map slice contains no finite values.")

    if vlim is None:
        finite = slc[np.isfinite(slc)]
        if finite.min() >= 0:
            lo, hi = 0.0, float(finite.max()) or 1.0
            default_cmap = "magma"
        else:
            peak = float(np.max(np.abs(finite))) or 1.0
            lo, hi = -peak, peak
            default_cmap = ERP_CMAP
    else:
        lo, hi = map(float, vlim)
        if not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError("vlim must be a pair of finite increasing limits.")
        default_cmap = ERP_CMAP if lo < 0 < hi else "magma"

    shown = np.ma.masked_where(np.abs(slc) < float(threshold), slc) if threshold is not None else slc
    ax = new_ax(ax, mode="matrix", style=style)
    _validate_cax(ax, cax)
    apply_style(ax, style)
    im = ax.imshow(
        shown.T, origin="lower", cmap=default_cmap if cmap is None else cmap, vmin=lo, vmax=hi, aspect="equal"
    )
    if arr.ndim == 3 and hasattr(data, "affine") and data.affine is not None:
        _annotate_neuro_slice(ax, data.affine, axis, idx, apply_style(ax, style))
    tag("image", im)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    if cax is not None:
        bar = ax.figure.colorbar(im, cax=cax)
        style_colorbar(bar, vlim=(lo, hi), label="Intensity")
    return ax


def _ensure_nifti_image(data: Any, *, affine: Any = None) -> Any:
    """Wrap a 3-D array or return an existing nibabel NIfTI image."""
    if hasattr(data, "get_fdata") and hasattr(data, "affine"):
        return data
    try:
        import nibabel as nib
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Volumetric ortho/glass-brain plotting requires nibabel and nilearn "
            "(install with `pip install brainplot[neuro]`)."
        ) from exc
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3-D volume or nibabel NIfTI image; got shape {arr.shape}.")
    if affine is None:
        raise ValueError(
            "A plain array does not say where in the brain it lies. Pass the NIfTI image itself, or affine= "
            "(4 × 4, voxels to mm; img.affine in nibabel)."
        )
    aff = np.asarray(affine, dtype=float)
    if aff.shape != (4, 4):
        raise ValueError(f"affine must have shape (4, 4); got {aff.shape}.")
    return nib.Nifti1Image(arr, aff)


def _import_nilearn_plotting() -> Any:
    try:
        from nilearn import plotting as nl_plotting
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Volumetric ortho and glass-brain plots require nilearn (install with `pip install brainplot[neuro]`)."
        ) from exc
    return nl_plotting


def _prepare_nilearn_target(ax: Any, subfig: Any, *, figsize: tuple[float, float], style: Any) -> tuple[Any, Any]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure, SubFigure

    from .._style import resolve_style

    if ax is not None and subfig is not None:
        raise ValueError("Cannot specify both 'ax' and 'subfig'.")
    active = resolve_style(style)
    if ax is not None:
        return ax.figure, ax
    if subfig is not None:
        if not isinstance(subfig, SubFigure):
            raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
        host_ax = subfig.add_subplot(111)
        host_ax.set_axis_off()
        return subfig.figure, host_ax
    fig = Figure(figsize=size_in(figsize), dpi=150, facecolor=active.facecolor)
    FigureCanvasAgg(fig)
    return fig, None


def _pick_nilearn_primary_ax(slicer: Any, fig: Any) -> Any:
    axes_dict = getattr(slicer, "axes", None)
    if isinstance(axes_dict, dict) and axes_dict:
        first_view = next(iter(axes_dict.values()))
        if hasattr(first_view, "ax"):
            return first_view.ax
    if fig.axes:
        return fig.axes[0]
    raise RuntimeError("Nilearn renderer did not produce any Matplotlib Axes.")


def _house_look(slicer: Any, fig: Any, active: Any, label: str | None, *, embedded: bool = False) -> None:
    """House fonts, thin outlines and the house colour bar on a figure Nilearn has drawn."""
    from matplotlib.text import Text

    views = [v.ax for v in slicer.axes.values() if hasattr(v, "ax")]
    for ax in views:
        for text in ax.findobj(Text):
            text.set_fontproperties(house_font(active.font_size))
            text.set_text(text.get_text().replace("-", "−"))
        for outline in ax.patches:  # the drawn brain of glass-brain views
            outline.set_linewidth(0.45 * outline.get_linewidth())
    bar = getattr(slicer, "_cbar", None)
    if bar is None:
        return
    low, high = (float(v) for v in (bar.norm.vmin, bar.norm.vmax))
    shown = [t for t in bar.get_ticks() if t > 0]
    if low >= 0 and slicer._brainplot_threshold and len(shown) > 1:  # the scale starts where the map starts
        low = float(slicer._brainplot_threshold)
        bar.ax.set_ylim(low, high)
    bar.ax.tick_params(left=False, labelleft=False, right=True, labelright=True)
    bar.ax.yaxis.set_label_position("right")
    box, width = bar.ax.get_position(), LAYOUT_TOKENS.cbar_width_mm * MM / fig.get_size_inches()[0]
    height = 0.6 * box.height
    if embedded:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        inv = fig.transFigure.inverted()
        right_edge = max(
            (
                inv.transform(t.get_window_extent(renderer))[1, 0]
                for ax in views
                for t in ax.findobj(Text)
                if t.get_visible() and t.get_text().strip()
            ),
            default=box.x0,
        )
        pad = 2.0 * MM / fig.get_size_inches()[0]
        left = max(box.x0 + 0.5 * width, right_edge + pad)
    else:
        left = box.x1 - 4.5 * width  # Nilearn left this room for ticks on the left side
    bar.ax.set_position([left, box.y0 + 0.5 * (box.height - height), width, height])
    style_colorbar(bar, vlim=(low, high), label=label)


def _annotate_neuro_slice(ax: Axes, affine: Any, axis: int, idx: int, active: Style) -> None:
    """Label world coordinate and L/R orientation on a NIfTI slice (never on plain arrays)."""
    aff = np.asarray(affine, dtype=float)
    if aff.shape != (4, 4):
        return
    vox = np.zeros(4, dtype=float)
    vox[axis] = float(idx)
    vox[3] = 1.0
    world = aff @ vox
    coord_name = ("x", "y", "z")[axis]
    ax.set_title(f"{coord_name} = {world[axis]:.0f} mm", fontproperties=house_font(active.title_size), pad=4)
    if axis in (1, 2):
        left_lbl, right_lbl = ("L", "R") if aff[0, 0] >= 0 else ("R", "L")
        kw = {
            "transform": ax.transAxes,
            "va": "center",
            "fontproperties": house_font(active.tick_size),
            "color": active.ink,
            "bbox": {"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1.0},
        }
        ax.text(0.02, 0.5, left_lbl, ha="left", **kw)
        ax.text(0.98, 0.5, right_lbl, ha="right", **kw)


def plot_ortho_map(
    data: Any,
    *,
    cut_coords: Any = None,
    bg_img: Any = "MNI152",
    display_mode: str = "ortho",
    threshold: float | str | None = 1e-6,
    cmap: Any = None,
    vlim: tuple[float, float] | None = None,
    annotate: bool = True,
    draw_cross: bool = True,
    colorbar: bool = True,
    colorbar_label: str | None = None,
    black_bg: bool = False,
    title: str | None = None,
    affine: Any = None,
    ax: Axes | None = None,
    subfig: Any = None,
    style: str | Style | None = None,
    **kwargs: Any,
) -> Axes:
    """Render an affine-aware 3-plane orthogonal stat map via ``nilearn.plotting.plot_stat_map``.

    Parameters
    ----------
    data : nibabel image | array-like | path
        3-D volume or NIfTI statistical map.
    cut_coords : sequence of float | int | None, optional
        Slice coordinates in world space (or number of slices).
    bg_img : image | str | None, default 'MNI152'
        Background anatomical image.
    display_mode : str, default 'ortho'
        Nilearn slice orientation mode (e.g. ``'ortho'``, ``'x'``, ``'y'``, ``'z'``).
    threshold : float | str | None, default 1e-6
        Values below this magnitude remain transparent.
    cmap : str | Colormap | None, optional
        Colormap override.
    vlim : tuple of float | None, optional
        Explicit color limits ``(vmin, vmax)``.
    annotate : bool, default True
        Annotate orientation and slice coordinates.
    draw_cross : bool, default True
        Draw thin crosshairs at the cut position.
    colorbar : bool, default True
        Display a colorbar.
    colorbar_label : str | None, optional
        Label for the colorbar.
    black_bg : bool, default False
        Use a black background.
    title : str | None, optional
        Optional figure title.
    affine : array-like | None, optional
        4×4 voxel-to-world affine required for raw NumPy arrays.
    ax : Axes | None, optional
        Target Matplotlib Axes.
    subfig : SubFigure | None, optional
        Target Matplotlib SubFigure.
    style : str | Style | None, optional
        Per-call style override.
    **kwargs
        Forwarded to ``nilearn.plotting.plot_stat_map``.
    """
    nl_plotting = _import_nilearn_plotting()
    img = _ensure_nifti_image(data, affine=affine)

    signed = bool(np.nanmin(np.asarray(img.dataobj)) < 0)
    fig, target_ax = _prepare_nilearn_target(ax, subfig, figsize=(150.0 * MM, 62.0 * MM), style=style)
    nl_kwargs: dict[str, Any] = {
        "cut_coords": cut_coords,
        "display_mode": display_mode,
        "threshold": threshold,
        "annotate": annotate,
        "draw_cross": False,
        "colorbar": colorbar,
        "black_bg": black_bg,
        "cmap": cmap or (ERP_CMAP if signed else "hot"),
        "title": title,
    }
    if bg_img != "MNI152":
        nl_kwargs["bg_img"] = bg_img
    if vlim is not None:
        lo, hi = map(float, vlim)
        if not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError("vlim must be a pair of finite increasing limits.")
        nl_kwargs["vmin"] = lo
        nl_kwargs["vmax"] = hi
    if target_ax is not None:
        nl_kwargs["axes"] = target_ax
    else:
        nl_kwargs["figure"] = fig
    nl_kwargs.update(kwargs)

    if not signed:
        nl_kwargs.setdefault("symmetric_cbar", False)
    slicer = nl_plotting.plot_stat_map(img, **nl_kwargs)
    if draw_cross and hasattr(slicer, "draw_cross"):
        slicer.draw_cross(linewidth=0.6, color="0.35")
    slicer._brainplot_threshold = None
    _house_look(slicer, fig, resolve_active_style(style), colorbar_label, embedded=target_ax is not None)
    primary_ax = _pick_nilearn_primary_ax(slicer, fig)
    fig._brainplot_nilearn_slicer = slicer
    return primary_ax


def plot_glass_brain_map(
    data: Any,
    *,
    display_mode: str = "ortho",
    cut_coords: Any = None,
    threshold: float | str | None = "auto",
    cmap: Any = None,
    vlim: tuple[float, float] | None = None,
    plot_abs: bool = True,
    annotate: bool = True,
    colorbar: bool = True,
    colorbar_label: str | None = None,
    black_bg: bool = False,
    title: str | None = None,
    affine: Any = None,
    ax: Axes | None = None,
    subfig: Any = None,
    style: str | Style | None = None,
    **kwargs: Any,
) -> Axes:
    """Render a glass-brain projection via ``nilearn.plotting.plot_glass_brain``.

    Parameters
    ----------
    data : nibabel image | array-like | path
        3-D volume or NIfTI statistical map.
    display_mode : str, default 'ortho'
        Projection mode (e.g. ``'ortho'``, ``'lyrz'``, ``'lzry'``).
    cut_coords : sequence of float | int | None, optional
        Optional projection slice coordinates.
    threshold : float | str | None, default 'auto'
        Threshold below which voxels are hidden; ``'auto'`` keeps the strongest fifth.
    cmap : str | Colormap | None, optional
        Colormap override.
    vlim : tuple of float | None, optional
        Explicit color limits ``(vmin, vmax)``.
    plot_abs : bool, default True
        Show absolute values (keeps negative peaks visible); ``False`` preserves sign.
    annotate : bool, default True
        Annotate orientation labels.
    colorbar : bool, default True
        Display a colorbar.
    colorbar_label : str | None, optional
        Label for the colorbar.
    black_bg : bool, default False
        Use a black background.
    title : str | None, optional
        Optional figure title.
    affine : array-like | None, optional
        4×4 voxel-to-world affine required for raw NumPy arrays.
    ax : Axes | None, optional
        Target Matplotlib Axes.
    subfig : SubFigure | None, optional
        Target Matplotlib SubFigure.
    style : str | Style | None, optional
        Per-call style override.
    **kwargs
        Forwarded to ``nilearn.plotting.plot_glass_brain``.
    """
    nl_plotting = _import_nilearn_plotting()
    img = _ensure_nifti_image(data, affine=affine)
    if plot_abs and np.nanmin(np.asarray(img.dataobj)) < 0:  # Nilearn sets the scale before it drops the sign
        img = type(img)(np.abs(img.get_fdata()), img.affine)
        remind("The map shows absolute values; signs are not shown (plot_abs=False keeps the sign).")
    if threshold == "auto":  # the strongest fifth of the voxels, as Nilearn does
        values = np.abs(np.asarray(img.dataobj, dtype=float))
        threshold = float(np.nanpercentile(values[values > 0], 80)) if (values > 0).any() else None

    w_mm = 170.0 if display_mode in ("lyrz", "lzry") else 145.0
    fig, target_ax = _prepare_nilearn_target(ax, subfig, figsize=(w_mm * MM, 60.0 * MM), style=style)
    nl_kwargs: dict[str, Any] = {
        "display_mode": display_mode,
        "cut_coords": cut_coords,
        "cmap": cmap or ("YlOrRd" if plot_abs else ERP_CMAP),
        "threshold": threshold,
        "plot_abs": plot_abs,
        "annotate": annotate,
        "colorbar": colorbar,
        "black_bg": black_bg,
        "title": title,
    }
    if vlim is not None:
        lo, hi = map(float, vlim)
        if not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError("vlim must be a pair of finite increasing limits.")
        nl_kwargs["vmin"] = lo
        nl_kwargs["vmax"] = hi
    if target_ax is not None:
        nl_kwargs["axes"] = target_ax
    else:
        nl_kwargs["figure"] = fig
    nl_kwargs.update(kwargs)

    slicer = nl_plotting.plot_glass_brain(img, **nl_kwargs)
    slicer._brainplot_threshold = threshold if plot_abs else None
    _house_look(slicer, fig, resolve_active_style(style), colorbar_label, embedded=target_ax is not None)
    primary_ax = _pick_nilearn_primary_ax(slicer, fig)
    fig._brainplot_nilearn_slicer = slicer
    return primary_ax
