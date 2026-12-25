"""Axes-local MVPA decoding time-course and temporal generalization renderers."""

import numpy as np
from matplotlib.axes import Axes

from .._design import shown
from .._inputs import seconds
from .._masks import parse_ci_spec, resolve_mask
from .._parts import note, tag, with_colors_and_dashes
from ._axes import (
    apply_style,
    check_time_unit,
    house_font,
    legend_above,
    new_ax,
    style_colorbar,
    time_axis,
    zero_lines,
)
from .spectral import draw_tfr_mask_outline
from .waveform import note_band


def _validate_colorbar(ax, cax):
    if cax is not None and (not isinstance(cax, Axes) or cax is ax or cax.figure is not ax.figure):
        raise ValueError("cax must be a separate Matplotlib Axes in the same figure as ax")


def plot_mvpa_timecourse(
    times,
    scores,
    *,
    ci=None,
    chance=0.5,
    mask=None,
    alpha=0.05,
    metric="AUC",
    labels=None,
    colors=None,
    time_unit="ms",
    band_label=None,
    counts=None,
    ax=None,
    style=None,
):
    """Draw 1-D MVPA decoding time-course(s) with chance line, error band, and significance bars.

    Parameters
    ----------
    times : array-like of float, shape (n_times,)
        Strictly increasing sample times in seconds.
    scores : array-like of float, shape (n_times,) or (n_curves, n_times)
        Prepared decoding scores (e.g. ROC AUC, accuracy, correlation).
    ci : bool, float, {'se'}, array-like, or None
        Uncertainty band around each curve: ``False``/``None`` draws none; ``True``/float in ``(0, 1)`` or ``'se'``
        for subject arrays; or a precomputed non-negative half-width array matching ``scores``.
    chance : float | None, default 0.5
        Theoretical chance level drawn as a horizontal dashed reference line.
    mask : array-like of bool, (start, stop) intervals, or MNE cluster result | None
        Optional 1-D ``(n_times,)`` or 2-D ``(n_curves, n_times)`` significance mask or MNE cluster test result.
    alpha : float, default 0.05
        Significance threshold used when ``mask`` is an MNE cluster test result.
    metric : str, default "AUC"
        Metric label for the y-axis.
    labels : sequence of str | None
        Optional curve labels for the legend.
    colors : sequence | mapping | None
        One colour per curve, in order or by label.
    band_label : str | None
        Optional caption description for the ``ci`` band.
    time_unit : {"ms", "s"}, default "ms"
        Display milliseconds or seconds (input ``times`` is always in seconds).
    ax : matplotlib.axes.Axes | None
        Target axes, or None to create one.
    style : brainplot.Style | str | None
        Per-call style or preset.
    """
    check_time_unit(time_unit)
    scores_arr = np.asarray(scores, dtype=float)
    if scores_arr.ndim == 1:
        scores_2d = scores_arr[None, :]
    elif scores_arr.ndim == 2:
        scores_2d = scores_arr
    else:
        raise ValueError("scores must be 1-D (n_times,) or 2-D (n_curves, n_times)")
    if not np.isfinite(scores_2d).any() or np.isinf(scores_2d).any():
        raise ValueError("scores must contain finite values")

    t_sec = seconds(times, size=scores_2d.shape[1])
    n_curves = scores_2d.shape[0]

    ci_kind, _ = parse_ci_spec(ci)
    sem_2d = None
    if ci_kind == "precomputed":
        sem_arr = np.asarray(ci, dtype=float)
        sem_2d = sem_arr[None, :] if sem_arr.ndim == 1 else sem_arr
        if sem_2d.shape != scores_2d.shape or not np.isfinite(sem_2d).all() or (sem_2d < 0).any():
            raise ValueError("ci must be non-negative finite and match scores shape")

    sig_2d = None
    mask_note = None
    if mask is not None:
        try:
            res_1d, mask_note = resolve_mask(
                mask, expected_shape=(scores_2d.shape[1],), times=t_sec, alpha=alpha, allow_intervals=True
            )
            if isinstance(res_1d, list):
                b = np.zeros(scores_2d.shape[1], dtype=bool)
                for a, e in res_1d:
                    b |= (t_sec >= a - 1e-12) & (t_sec <= e + 1e-12)
                sig_2d = b[None, :]
            else:
                sig_2d = res_1d[None, :]
        except ValueError:
            res_2d, mask_note = resolve_mask(mask, expected_shape=scores_2d.shape, times=t_sec, alpha=alpha)
            sig_2d = res_2d

    if labels is not None:
        if isinstance(labels, str):
            labels = [labels]
        labels = list(labels)
        if len(labels) != n_curves:
            raise ValueError(f"labels length ({len(labels)}) must match number of curves ({n_curves})")

    ax = new_ax(ax, mode="waveform", style=style)
    active = apply_style(ax, style)

    if chance is not None:
        chance_f = float(chance)
        if not np.isfinite(chance_f):
            raise ValueError("chance must be finite or None")
        tag("reference", ax.axhline(chance_f, color="#64748B", lw=0.7, ls="--", zorder=1))
    if t_sec[0] <= 0.0 <= t_sec[-1]:
        zero_lines(ax, active, v=0)

    effective_labels = labels
    if effective_labels is None and n_curves >= 2:
        effective_labels = [f"Series {i + 1}" for i in range(n_curves)]

    names = effective_labels or [""]
    active, dash = with_colors_and_dashes(active, colors, names)
    palette = active.colors
    for i in range(n_curves):
        color = palette[i % len(palette)]
        lbl = shown(names)[i] if effective_labels is not None else None
        look = {"color": color, "lw": active.linewidth, "ls": dash[i]}
        tag("line", *ax.plot(t_sec, scores_2d[i], label=lbl, zorder=3, **look), item=i)
        if sem_2d is not None:
            band = ax.fill_between(
                t_sec,
                scores_2d[i] - sem_2d[i],
                scores_2d[i] + sem_2d[i],
                color=color,
                alpha=0.18,
                lw=0,
                zorder=2,
            )
            tag("band", band, item=i)

    if sig_2d is not None and sig_2d.any():
        ymin, ymax = ax.get_ylim()
        span = max(ymax - ymin, 1e-6)
        n_sig_rows = sig_2d.shape[0]
        bar_step = 0.04 * span
        new_ymin = ymin - (n_sig_rows + 0.8) * bar_step
        ax.set_ylim(new_ymin, ymax)
        dt = float(t_sec[1] - t_sec[0]) if len(t_sec) > 1 else 0.01
        for i in range(n_sig_rows):
            mask_row = sig_2d[i]
            if not mask_row.any():
                continue
            y_bar = ymin - (i + 0.6) * bar_step
            color = palette[i % len(palette)]
            idx = np.flatnonzero(mask_row)
            splits = np.where(np.diff(idx) > 1)[0] + 1
            for run in np.split(idx, splits):
                x0 = t_sec[run[0]] - 0.5 * dt
                x1 = t_sec[run[-1]] + 0.5 * dt
                run_bar = ax.plot([x0, x1], [y_bar, y_bar], color=color, lw=1.8, solid_capstyle="butt", zorder=4)
                tag("significance", *run_bar, item=i)
    if mask_note is not None:
        note(mask_note)

    time_axis(ax, t_sec, time_unit, mode="waveform")
    ax.set_ylabel(f"Decoding ({metric})" if metric else "Decoding", fontproperties=house_font(), labelpad=2)
    if effective_labels is not None:
        legend_above(ax, active)
    if counts is not None:
        note_band(ci, band_label, counts)
    return ax


def plot_mvpa_generalization(
    times,
    scores,
    *,
    chance=0.5,
    mask=None,
    alpha=0.05,
    vlim=None,
    metric="AUC",
    cmap=None,
    time_unit="ms",
    ax=None,
    cax=None,
    style=None,
):
    """Draw a 2-D MVPA temporal generalization matrix (train time × test time).

    Parameters
    ----------
    times : array-like of float, shape (n_times,)
        Strictly increasing sample times in seconds.
    scores : array-like of float, shape (n_times, n_times)
        Temporal generalization matrix indexed as ``[train_idx, test_idx]``.
    chance : float, default 0.5
        Chance level used to center the default symmetric diverging color scale.
    mask : array-like of bool or MNE cluster result | None
        Optional ``(n_times, n_times)`` significance mask or MNE cluster test result drawn as stepped contours.
    alpha : float, default 0.05
        Significance threshold used when ``mask`` is an MNE cluster test result.
    vlim : (float, float) | None
        Explicit color limits ``(vmin, vmax)``.
    metric : str, default "AUC"
        Metric label for the colorbar.
    cmap : str | matplotlib.colors.Colormap | None
        Colormap override (default ``'RdBu_r'``).
    time_unit : {"ms", "s"}, default "ms"
        Display milliseconds or seconds (input ``times`` is always in seconds).
    ax, cax : matplotlib.axes.Axes | None
        Target axes and optional colorbar axes in the same Figure.
    style : brainplot.Style | str | None
        Per-call style or preset.
    """
    check_time_unit(time_unit)
    mat = np.asarray(scores, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 2:
        raise ValueError("scores must be a square 2-D matrix (n_times, n_times) with at least 2 time points")
    if not np.isfinite(mat).any() or np.isinf(mat).any():
        raise ValueError("scores must contain finite values")

    t_sec = seconds(times, size=mat.shape[0])
    sig, mask_note = (
        resolve_mask(mask, expected_shape=mat.shape, times=t_sec, alpha=alpha) if mask is not None else (None, None)
    )

    chance_f = float(chance) if chance is not None else 0.0
    if vlim is None:
        delta = float(np.ceil(np.nanmax(np.abs(mat - chance_f)) * 20.0) / 20.0) or 0.1
        low, high = chance_f - delta, chance_f + delta
    else:
        low, high = map(float, vlim)
        if not np.isfinite([low, high]).all() or low >= high:
            raise ValueError("vlim must be a pair of finite increasing color limits")

    ax = new_ax(ax, mode="matrix", style=style)
    _validate_colorbar(ax, cax)
    apply_style(ax, style, mode="tfr")

    artist = ax.pcolormesh(
        t_sec,
        t_sec,
        mat,
        shading="auto",
        cmap="brainplot_diverging" if cmap is None else cmap,
        vmin=low,
        vmax=high,
        rasterized=True,
    )
    tag("image", artist)
    ax.set_aspect("equal", adjustable="box")
    diagonal = ax.plot([t_sec[0], t_sec[-1]], [t_sec[0], t_sec[-1]], color="#475569", lw=0.6, ls="--", zorder=3)
    tag("reference", *diagonal)
    if t_sec[0] <= 0.0 <= t_sec[-1]:
        for draw in (ax.axvline, ax.axhline):
            tag("event_line", draw(0.0, color="#475569", lw=0.5, ls=":", zorder=3))
    if sig is not None and sig.any():
        draw_tfr_mask_outline(ax, sig, t_sec, t_sec, color="black", lw=0.8)
    if mask_note is not None:
        note(mask_note)

    time_axis(ax, t_sec, time_unit, mode="tfr")
    ax.set_ylim(t_sec[0], t_sec[-1])
    xticks = ax.get_xticks()
    in_range = [v for v in xticks if t_sec[0] - 1e-9 <= v <= t_sec[-1] + 1e-9]
    if in_range:
        ax.set_yticks(in_range)
        scale = 1000.0 if time_unit == "ms" else 1.0
        ax.set_yticklabels([f"{v * scale:g}" for v in in_range])
    unit_suffix = "ms" if time_unit == "ms" else "s"
    ax.set_xlabel(f"Test time ({unit_suffix})", fontproperties=house_font(), labelpad=2)
    ax.set_ylabel(f"Train time ({unit_suffix})", fontproperties=house_font(), labelpad=2)

    if cax is not None:
        bar = ax.figure.colorbar(artist, cax=cax)
        style_colorbar(bar, vlim=(low, high), label=str(metric or "Score"))
    return ax
