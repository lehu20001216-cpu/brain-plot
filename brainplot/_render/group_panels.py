"""Group-result panels the literature uses often: any quantity over time with an interval, the permutation null
distribution, connections drawn on the head, and the aperiodic part of a power spectrum."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from textwrap import fill
from typing import Any

import numpy as np

from .._design import shown
from .._house import ERP_CMAP
from .._inputs import seconds
from .._masks import ci_caption_text, ci_half_width, parse_ci_spec, resolve_mask, titled_windows
from .._tokens import MAGNITUDE_CMAP
from .._parts import call_figure, note, tag, with_colors, with_colors_and_dashes
from ..compute import p_text
from ._axes import apply_style, house_font, legend_above, measure_on, new_ax, time_axis, zero_lines

__all__ = ["plot_timecourse", "plot_null", "plot_network", "plot_aperiodic", "fit_aperiodic"]


def named_curves(data: Mapping[str, Any], ci: Any = None) -> dict[str, Any]:
    """``{name: (n_subjects, n)}`` as the arguments of a figure that draws one row per curve."""
    ci_kind, _ = parse_ci_spec(ci)
    if ci_kind == "precomputed":
        raise ValueError(f"ci must be False, None, True, a confidence level in (0, 1), or 'se'; got {ci!r}.")
    rows = {str(k): np.asarray(v, dtype=float) for k, v in data.items()}
    if len({v.shape[-1] for v in rows.values()}) != 1 or any(v.ndim not in (1, 2) for v in rows.values()):
        raise ValueError(f"Every condition needs (n_subjects, n) values; got {[v.shape for v in rows.values()]}.")
    out: dict[str, Any] = {"means": np.stack([v if v.ndim == 1 else v.mean(axis=0) for v in rows.values()])}
    if list(rows) != [""]:
        out["labels"] = list(rows)
    if all(v.ndim == 2 and len(v) > 1 for v in rows.values()):
        if ci_kind != "none":
            out["ci"] = np.stack([ci_half_width(v, ci) for v in rows.values()])
            out["band_label"] = ci_caption_text(ci)
        out["counts"] = {k: len(v) for k, v in rows.items()}
    return out


def _draw_timecourse_windows(ax: Any, norm: Any, t: np.ndarray, active: Any) -> None:
    if not norm:
        return
    for i, win in enumerate(norm):
        a, b = float(win[0]), float(win[1])
        if not (np.isfinite(a) and np.isfinite(b)) or a >= b:
            raise ValueError(f"Each window must have finite start < stop in seconds; got {win!r}.")
        if a < t[0] or b > t[-1]:
            raise ValueError("Windows must fit the sample grid; times are in seconds.")
        tag("window", ax.axvspan(a, b, color=active.window_color, alpha=active.window_alpha, lw=0, zorder=0), item=i)
        if len(win) == 3 and win[2]:
            txt = ax.text(
                0.5 * (a + b),
                0.97,
                str(win[2]),
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontproperties=house_font(active.title_size),
                fontweight="bold",
                color=active.ink,
            )
            tag("window_name", txt)


def _resolve_timecourse_masks(
    mask: Any, series: Mapping[str, Any], t: np.ndarray, alpha: float
) -> tuple[dict[str, Any], list[str]]:
    if mask is None:
        return {}, []
    raw_map = dict(mask) if isinstance(mask, Mapping) else {"": mask}
    if isinstance(mask, Mapping) and set(raw_map) - set(series):
        raise ValueError(f"mask names unknown series: {sorted(set(raw_map) - set(series))}.")
    resolved_map: dict[str, Any] = {}
    notes_out: list[str] = []
    for k, m in raw_map.items():
        res, cap = resolve_mask(m, expected_shape=t.shape, times=t, alpha=alpha, allow_intervals=True)
        if cap is not None and cap not in notes_out:
            notes_out.append(cap)
        if res is not None:
            resolved_map[k] = res
    return resolved_map, notes_out


def _check_band(series: Mapping[str, Any], ci: Any, kind: str) -> None:
    """Refuse a band that cannot be drawn: it is computed from the rows (people) of a series."""
    if kind == "precomputed":
        raise ValueError("ci= takes True, a level such as 0.95, or 'se', not widths; give a row per person.")
    if kind != "none" and all(np.ndim(v) == 1 for v in series.values()):
        raise ValueError("ci= needs a row per person, (n_subjects, n_times); these are single curves.")


def plot_timecourse(
    data: Mapping[str, Any] | Any,
    *,
    times: Any,
    ci: Any = None,
    baseline: float | None = 0.0,
    mask: Any = None,
    alpha: float = 0.05,
    mask_window: Any = None,
    mask_title: Any = None,
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    linestyles: str | Sequence[Any] | Mapping[str, Any] | None = None,
    ylabel: str = "Value",
    time_unit: str | None = "ms",
    legend: bool = True,
    band_label: str | None = None,
    ax: Any = None,
    style: Any = None,
) -> Any:
    """Draw one or more quantities over time (difference wave, band power, GFP, map dissimilarity ...).

    ``data`` maps a series name to ``(n_subjects, n_times)`` (mean and ``ci`` = ``True``/``0.95``/``"se"`` across
    subjects) or to an ``(n_times,)`` curve without band. ``mask`` is a 1-D boolean mask, ``(start, stop)`` intervals,
    an MNE cluster result ``(clusters, p_values)``, or ``{name: mask}``; each series gets its own bar under the curves.
    ``mask_window`` shades ``(start, stop)`` or several such windows, and ``mask_title`` names them.
    ``time_unit=None`` draws ``times`` as given, for other ordered settings such as percentiles or blocks; name that
    axis with ``xlabel=``. ``legend=False`` leaves the names to a neighbouring panel. ``band_label`` says in the
    caption what the band is, when it is not the plain one across subjects. ``colors`` gives one colour per series, in
    order or by name: ``{"met": "#1f4e9c"}``.
    """
    from .waveform import draw_significance_mask_bar, note_band

    series = dict(data) if isinstance(data, Mapping) else {"": data}
    ci_kind, _ = parse_ci_spec(ci)
    _check_band(series, ci, ci_kind)
    if time_unit is not None:
        t = seconds(times, name="times")
        if t.size < 2:
            raise ValueError("times must be a strictly increasing 1-D array.")
    else:
        t = np.asarray(times, dtype=float)
        if t.ndim != 1 or t.size < 2 or not (np.diff(t) > 0).all():
            raise ValueError("times must be a strictly increasing 1-D array.")
    masks, mask_notes = _resolve_timecourse_masks(mask, series, t, alpha)
    ax = new_ax(ax, mode="waveform", style=style)
    active = apply_style(ax, style, n_series=len(series))
    _draw_timecourse_windows(ax, titled_windows(mask_window, mask_title), t, active)
    active, dash = with_colors_and_dashes(active, colors, list(series), linestyles=linestyles)
    col = {n: active.colors[i % len(active.colors)] for i, n in enumerate(series)}
    names = shown(series)
    for i, (name, values) in enumerate(series.items()):
        v = np.asarray(values, dtype=float)
        if v.ndim not in (1, 2) or v.shape[-1] != t.size:
            raise ValueError(f"series {name!r} must have {t.size} values along its last axis; got shape {v.shape}.")
        y = v.mean(axis=0) if v.ndim == 2 else v
        if v.ndim == 2 and ci_kind in ("ci", "se"):
            if len(v) < 2:
                raise ValueError("A ci band needs at least two subjects.")
            h = ci_half_width(v, ci)
            tag("band", ax.fill_between(t, y - h, y + h, color=col[name], alpha=0.18, lw=0, zorder=2), item=i)
        look = {"color": col[name], "lw": active.linewidth, "ls": dash[i]}
        tag("line", *ax.plot(t, y, label=names[i] or "_curve", zorder=3, **look), item=i)
    if time_unit is not None:
        time_axis(ax, t, time_unit, mode="waveform", style=active)
        if t[0] < 0 < t[-1]:
            zero_lines(ax, active, v=0)
    else:
        ax.set_xlim(t[0], t[-1])
    if baseline is not None:
        above = ax.dataLim.y0 >= baseline
        zero_lines(ax, active, h=baseline)
        if above:  # nothing below the reference (GFP): the axis starts on it
            ax.set_ylim(bottom=baseline)
    if call_figure() == "difference" and active.polarity == "negative_up":
        ax.invert_yaxis()
    drawn = [n for n, m in masks.items() if (bool(m) if isinstance(m, list) else np.asarray(m, bool).any())]
    if drawn:  # room for one bar per series below the curves
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.07 * len(drawn) * (hi - lo), hi)
        for i, n in enumerate(drawn):
            bars = draw_significance_mask_bar(
                ax,
                t,
                masks[n],
                color=col.get(n, active.ink) if n else active.ink,
                lw=1.8,
                y_frac=0.025 + 0.045 * i,
            )
            tag("significance", *bars, item=i)
    for txt in mask_notes:
        note(txt)
    ax.set_ylabel(ylabel, fontproperties=house_font(active.font_size))
    if legend and len(series) > 1:
        legend_above(ax, active)
    if any(np.ndim(v) == 2 for v in series.values()):
        note_band(ci, band_label, {n or "all": len(v) for n, v in series.items() if np.ndim(v) == 2})
    return ax


def plot_null(
    null: Any,
    *,
    observed: float | Sequence[float],
    alpha: float = 0.05,
    bins: int = 40,
    tail: int = 0,
    xlabel: str | None = None,
    ax: Any = None,
    style: Any = None,
) -> Any:
    """Histogram of the permutation statistic, its cut-off, and the observed value(s) with their p.

    ``tail`` is that of the test, as in MNE: ``0`` compares absolute values, ``1`` looks for large values, ``-1`` for
    small ones. ``xlabel`` names the statistic.
    """
    x = np.asarray(null, dtype=float).ravel()
    obs = np.atleast_1d(np.asarray(observed, dtype=float))
    if x.size < 20 or not np.isfinite(x).all() or not np.isfinite(obs).all():
        raise ValueError("null needs at least 20 finite values, and observed must be finite.")
    if tail not in (-1, 0, 1):
        raise ValueError(f"tail must be 0 (two-sided), 1 or -1; got {tail!r}.")
    folded = tail == 0 and bool((x < 0).any())
    if tail == 0:
        x, obs = np.abs(x), np.abs(obs)
    if folded:
        note("Two-sided test: absolute values are shown.")
    xlabel = xlabel or ("Absolute statistic under permutation" if folded else "Statistic under permutation")
    side = -1 if tail == -1 else 1  # which end is the extreme one
    ax = new_ax(ax, mode="waveform", style=style)
    active = apply_style(ax, style)
    cut = float(np.quantile(x, 1 - alpha if side == 1 else alpha))
    start = 0.0 if x.min() >= 0 else float(x.min()) * 1.02
    stop = float(x.max()) * (1.02 if x.max() > 0 else 0.98)
    n, edges, bars = ax.hist(x, bins=np.linspace(start, stop, bins + 1), color="#C9CCD1", lw=0)
    for b, left, right in zip(bars, edges, edges[1:]):
        if left >= cut if side == 1 else right <= cut:
            b.set_facecolor(active.muted)
    tag("bar", *bars)
    tag("reference", ax.axvline(cut, color=active.muted, lw=0.8, ls=(0, (4, 3))))
    top = float(n.max())
    ax.set_ylim(0, top * 1.28)
    end = max(x.max(), obs.max())
    end *= 1.05 if end > 0 else 0.95
    start = min(start, float(obs.min()) * 1.05)
    ax.set_xlim(start, end)
    renderer, wide = measure_on(ax), ax.get_window_extent().width
    limit = ax.annotate(
        f"{100 * (1 - alpha if side == 1 else alpha):g}%",
        (cut, top * 1.0),
        xytext=(3, 0),
        textcoords="offset points",
        ha="left",
        va="bottom",
        color=active.muted,
        fontproperties=house_font(active.tick_size),
    )
    tag("stat_text", limit)
    for i, o in enumerate(np.sort(obs)[::-1]):
        p = float((side * x >= side * o - 1e-9).mean())
        p = max(p, 1 / x.size)
        txt = f"observed, {p_text(p)}"
        tag(
            "mark", *ax.plot([o, o], [0, top * 0.72], color=active.ink, lw=1.6, solid_capstyle="butt", zorder=4), item=i
        )
        text = ax.annotate(
            txt.replace("0.", "."),
            (o, top * 0.72),
            xytext=(0, 3),
            textcoords="offset points",
            ha="left",
            va="bottom",
            color=active.ink,
            fontproperties=house_font(active.tick_size),
        )
        one_line, room = text.get_text(), (end - o) / (end - start) * wide  # to its right
        if text.get_window_extent(renderer).width > room:
            text.set_text(one_line.replace(", ", "\n"))
            if text.get_window_extent(renderer).width > room:
                text.set(text=one_line, ha="right")
                if text.get_window_extent(renderer).width > (o - start) / (end - start) * wide:
                    text.set_text(one_line.replace(", ", "\n"))
                    limit.xy = (cut, top * 1.13)  # clear of the two lines
        tag("stat_text", text)
    label = ax.set_xlabel(xlabel, fontproperties=house_font(active.font_size))
    if label.get_window_extent(renderer).width > wide:
        label.set_text(fill(xlabel, len(xlabel) // 2 + 2))
    ax.set_ylabel("Permutations", fontproperties=house_font(active.font_size))
    return ax


def _channel_places(table: Any, info: Any, name: str) -> list[int] | None:
    """Where the channels of ``info`` stand in a channel x channel DataFrame; None for a plain array."""
    if not (hasattr(table, "index") and hasattr(table, "columns")):
        return None
    row_names = [str(x) for x in table.index]
    col_names = [str(x) for x in table.columns]
    if row_names != col_names:
        raise ValueError(
            f"bp.stats.network() received a DataFrame whose row and column names differ in {name} "
            f"(rows: {row_names[:5]}, columns: {col_names[:5]})."
        )
    if odd := sorted(set(col_names) ^ set(info["ch_names"])):
        raise ValueError(
            f"bp.stats.network() needs the same channels in the DataFrame and in info; only one of them has {odd} "
            f"({name})."
        )
    return [col_names.index(n) for n in info["ch_names"]]


def plot_network(
    matrix: Any,
    info: Any,
    *,
    n_edges: int | None = None,
    edge_mask: Any = None,
    vlim: tuple[float, float] | None = None,
    cmap: Any = None,
    ax: Any = None,
    style: Any = None,
) -> Any:
    """Draw the strongest ``n_edges`` connections (or those in ``edge_mask``) as lines between electrodes.

    ``matrix`` is a symmetric channel x channel array in ``info`` order. Node area grows with the summed absolute
    weight of the drawn edges.
    """
    from matplotlib import colormaps
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize

    from ._scalp import _draw_head_outline, _project_scalp_positions

    order = _channel_places(matrix, info, "matrix")
    own = _channel_places(edge_mask, info, "edge_mask")
    if edge_mask is not None:
        edge_mask = np.asarray(edge_mask, dtype=bool)
        own = order if own is None else own  # a plain mask stands as the matrix beside it
        if own is not None and edge_mask.shape == (len(own), len(own)):
            edge_mask = edge_mask[np.ix_(own, own)]
    if order is not None:
        matrix = matrix.iloc[order, order]

    m = np.asarray(matrix, dtype=float)
    pos = np.asarray(_project_scalp_positions(info)[0], dtype=float)
    if m.shape != (len(pos), len(pos)):
        raise ValueError(f"matrix must be {len(pos)} x {len(pos)} to match info; got {m.shape}.")
    if not np.allclose(m, m.T, equal_nan=True):
        raise ValueError("matrix must be symmetric; directed connections are not drawn here.")
    i, j = np.triu_indices(len(m), 1)
    w = m[i, j]
    keep = np.isfinite(w)
    if edge_mask is not None:
        if edge_mask.shape != m.shape:
            raise ValueError(f"edge_mask shape {edge_mask.shape} must match matrix shape {m.shape}.")
        keep &= (edge_mask | edge_mask.T)[i, j]
    order = np.flatnonzero(keep)
    order = order[np.argsort(np.abs(w[order]))]
    if n_edges is not None:
        order = order[-int(n_edges) :] if n_edges > 0 else order[:0]
    ax = new_ax(ax, mode="topomap", style=style)
    active = apply_style(ax, style)
    before = len(ax.lines), len(ax.patches)
    _draw_head_outline(ax, active)
    tag("head", *ax.lines[before[0] :], *ax.patches[before[1] :])
    signed = bool((w[order] < 0).any()) if len(order) else False
    if vlim is None:
        peak = float(np.abs(w[order]).max()) if len(order) else 1.0
        vlim = (-peak, peak) if signed else (0.0, peak)
    norm = Normalize(*vlim)
    cm = cmap or (ERP_CMAP if signed else MAGNITUDE_CMAP)
    cm = colormaps[cm] if isinstance(cm, str) else cm
    size = np.abs(w[order]) / max(abs(vlim[0]), abs(vlim[1]))
    lines = LineCollection(
        np.stack([pos[i[order]], pos[j[order]]], 1),
        colors=cm(norm(w[order])),
        linewidths=0.35 + 1.5 * np.clip(size, 0, 1) ** 2,
        zorder=2,
        capstyle="round",
    )
    tag("edge", ax.add_collection(lines, autolim=False))
    strength = np.zeros(len(m))
    np.add.at(strength, i[order], np.abs(w[order]))
    np.add.at(strength, j[order], np.abs(w[order]))
    on = strength > 0
    tag("sensor", ax.scatter(*pos[~on].T, s=2.0, color="#B9BDC4", lw=0, zorder=3))
    if on.any():
        size = 4 + 26 * strength[on] / strength.max()
        tag("node", ax.scatter(*pos[on].T, s=size, color=active.ink, ec="white", lw=0.4, zorder=4))
    ax._brainplot_conn_mappable = ScalarMappable(norm=norm, cmap=cm)
    return ax


def fit_aperiodic(freqs: Any, power: Any) -> tuple[float, float]:
    """(offset, exponent) of ``log10 power = offset - exponent * log10 f``.

    Asymmetric least squares: samples above the line weigh 0.02, so oscillatory peaks hardly pull the fit.
    shortcut: no knee and no explicit peak model; use specparam upstream when either matters and pass ``fits=``.
    """
    x, y = np.log10(np.asarray(freqs, dtype=float)), np.log10(np.asarray(power, dtype=float))
    a = np.c_[np.ones_like(x), -x]
    w = np.ones_like(x)
    c = np.zeros(2)
    for _ in range(100):
        s = np.sqrt(w)
        c = np.linalg.lstsq(a * s[:, None], y * s, rcond=None)[0]
        new = np.where(y > a @ c, 0.02, 1.0)
        if (new == w).all():
            break
        w = new
    return float(c[0]), float(c[1])


def plot_aperiodic(
    freqs: Any,
    power: Mapping[str, Any] | Any,
    *,
    fit_range: tuple[float, float] | None = None,
    fits: Mapping[str, tuple[float, float]] | None = None,
    unit: str = "µV²/Hz",
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    ax: Any = None,
    style: Any = None,
) -> Any:
    """Spectra on log-log axes with their 1/f fit (dashed) and the power above it (shaded).

    ``power`` is one spectrum or ``{name: spectrum}``. Fit values are kept on ``ax._brainplot_stats``.
    ``colors`` gives one colour per spectrum, in order or by name.
    """
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator

    f = np.asarray(freqs, dtype=float)
    series = dict(power) if isinstance(power, Mapping) else {"": power}
    ax = new_ax(ax, mode="psd", style=style)
    active = with_colors(apply_style(ax, style, n_series=len(series)), colors, list(series))
    lo, hi = fit_range or (f[0], f[-1])
    m = (f >= lo) & (f <= hi)
    if m.sum() < 5 or f[m][0] <= 0:
        raise ValueError("fit_range must hold at least five positive frequencies.")
    out = {}
    for k, (name, values) in enumerate(series.items()):
        y = np.asarray(values, dtype=float)
        if y.shape != f.shape or not (y[m] > 0).all():
            raise ValueError(f"series {name!r} must be {f.size} positive power values.")
        off, exp = fits[name] if fits is not None else fit_aperiodic(f[m], y[m])
        line = 10 ** (off - exp * np.log10(f[m]))
        c = active.colors[k % len(active.colors)]
        tag("band", ax.fill_between(f[m], line, np.maximum(y[m], line), color=c, alpha=0.15, lw=0, zorder=1), item=k)
        tag("line", *ax.plot(f[m], y[m], color=c, lw=active.linewidth, label=name or "_spectrum", zorder=3), item=k)
        tag("fit", *ax.plot(f[m], line, color=c, lw=0.9, ls=(0, (4, 2.5)), label="_fit", zorder=2), item=k)
        out[name] = {"offset": off, "exponent": exp}
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(f[m][0], f[m][-1])
    ticks = [v for v in (1, 2, 4, 8, 13, 20, 30, 40, 80) if f[m][0] <= v <= f[m][-1]]
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.yaxis.set_minor_formatter(NullFormatter())
    low, high = ax.get_ylim()
    if high / low < 100:  # one or two powers of ten give too few labels
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Frequency (Hz)", fontproperties=house_font(active.font_size))
    ax.set_ylabel(f"Power ({unit})", fontproperties=house_font(active.font_size))
    if len(series) > 1:
        legend_above(ax, active)
    ax._brainplot_stats = out
    return ax
