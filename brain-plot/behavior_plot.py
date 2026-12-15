"""Psychology & EEG behavioral data visualization module for brain-plot.

Core psychology / cognitive-neuroscience plot types (standalone & brain_plot.py v2.0):
  - behavior_raincloud : jittered individual points + white IQR boxplot + KDE half-violin (+ callouts)
  - behavior_box       : IQR boxplot + overlaid individual points (+ optional paired lines)
  - behavior_bar       : zero-baseline (or chance-level) bar chart + overlaid individual points + 95% CI / SEM
  - behavior_line      : interaction / time-course / psychometric line plot (mean ± 95% CI / SEM, optional facet)
  - behavior_density   : overlaid KDE RT/metric distributions with peak drop-lines & summary box
  - behavior_corr      : bivariate correlation scatter + regression + 95% CI + Pearson r / Spearman rho
  - behavior_heatmap   : correlation matrix heatmap (RdBu_r centered at 0) with r values & significance stars
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats as sp_stats

from brain_adapters import aggregate_behavior_table
from brain_qa import evaluate_figure
from brain_style import IdentityRegistry, MM, get_preset, ink, rc_params


def _ordered_levels(values, explicit: list[str] | None = None) -> list[str]:
    uniq = sorted({str(v) for v in values})
    if not explicit:
        return uniq
    ordered = [str(x) for x in explicit if str(x) in uniq]
    for u in uniq:
        if u not in ordered:
            ordered.append(u)
    return ordered


def _check_bar_baseline(ymin: float | None, chance_level: float | None):
    if ymin is not None and ymin > 0 and chance_level is None:
        raise ValueError(
            f"Truncated non-zero bar baseline (ymin={ymin}) is forbidden without explicit chance_level; "
            "use behavior_raincloud or behavior_box instead"
        )


def _apply_grid_and_ticks(ax, levels: list[str], tick_labels: list[str], show_grid: bool = False):
    if show_grid:
        ax.yaxis.grid(True, color="#e6ebf2", lw=0.55, zorder=0)
        ax.set_axisbelow(True)
    x_pos = np.arange(len(levels), dtype=float)
    ax.set_xticks(x_pos)
    if sum(len(l) for l in levels) > 22:
        ax.set_xticklabels(tick_labels, rotation=28, ha="right", fontsize=5.5)
    else:
        ax.set_xticklabels(tick_labels)


def _reflected_kde(
    vals: np.ndarray, ys: np.ndarray, bounds: tuple[float, float] | list[float] | None = None
) -> np.ndarray:
    """Evaluate Gaussian KDE, using reflection at physical bounds (e.g. [0, 100]) so density never spills outside."""
    kde = sp_stats.gaussian_kde(vals)
    dens = kde(ys)
    if bounds is not None and len(bounds) == 2:
        lo_b, hi_b = float(bounds[0]), float(bounds[1])
        dens = dens + kde(2.0 * lo_b - ys) + kde(2.0 * hi_b - ys)
    return dens


def _within_subject_summary(
    df: pd.DataFrame,
    subject_col: str,
    cond_col: str,
    value_col: str,
    levels: list[str],
    error: str = "ci95",
) -> tuple[list[float], list[float], int]:
    """Cousineau-Morey (2008) within-subject mean and SEM/95% CI across complete subjects."""
    sub = df.copy()
    sub[cond_col] = sub[cond_col].astype(str)
    piv = sub.pivot_table(index=subject_col, columns=cond_col, values=value_col, aggfunc="mean").reindex(columns=levels)
    piv = piv.dropna(axis=0, how="any")
    n_subj, k = piv.shape
    if n_subj < 2 or k < 2:
        means = [float(piv[l].mean()) if l in piv and len(piv[l]) else np.nan for l in levels]
        return means, [0.0] * len(levels), int(n_subj)
    arr = piv.to_numpy(dtype=float)
    grand = float(arr.mean())
    norm = arr - arr.mean(axis=1, keepdims=True) + grand
    morey = np.sqrt(k / (k - 1.0))
    sds = np.std(norm, axis=0, ddof=1) * morey
    ses = sds / np.sqrt(n_subj)
    mult = 1.0 if error == "sem" else float(sp_stats.t.ppf(0.975, n_subj - 1))
    means = [float(arr[:, i].mean()) for i in range(k)]
    errs = [float(ses[i] * mult) for i in range(k)]
    return means, errs, int(n_subj)


def _draw_comparisons(
    ax,
    comparisons: list[dict] | None,
    levels: list[str],
    x_positions: dict[str, float] | None = None,
    top_reserve_frac: float = 0.0,
):
    """Draw stepped significance brackets above data without colliding with callouts or ticks."""
    if not comparisons:
        return
    pos_map = x_positions or {lvl: float(i) for i, lvl in enumerate(levels)}
    valid = []
    for c in comparisons:
        a, b, lbl = str(c["a"]), str(c["b"]), str(c["label"])
        if a in pos_map and b in pos_map and a != b:
            xa, xb = sorted((pos_map[a], pos_map[b]))
            valid.append((xb - xa, xa, xb, lbl))
    if not valid:
        return
    # Sort shortest span first so nested brackets stack cleanly
    valid.sort(key=lambda item: (item[0], item[1]))
    lo_y, hi_y = ax.get_ylim()
    span_y = max(hi_y - lo_y, 1e-12)
    base_y = hi_y - top_reserve_frac * span_y + 0.03 * span_y
    step_y = 0.085 * span_y
    tip_h = 0.022 * span_y
    max_y = hi_y
    for idx, (_, xa, xb, lbl) in enumerate(valid):
        yb = base_y + idx * step_y
        ax.plot([xa, xa, xb, xb], [yb - tip_h, yb, yb, yb - tip_h], color="#171b21", lw=0.8, clip_on=False, zorder=5)
        ax.text(
            (xa + xb) / 2.0,
            yb + 0.008 * span_y,
            lbl,
            ha="center",
            va="bottom",
            fontsize=6.2,
            fontweight="bold",
            color="#171b21",
        )
        max_y = max(max_y, yb + 0.065 * span_y)
    ax.set_ylim(lo_y, max_y)


def draw_raincloud_panel(
    ax,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    subject_col: str = "subject_id",
    group_col: str | None = None,
    registry: IdentityRegistry | None = None,
    x_order: list[str] | None = None,
    title: str = "",
    ylabel: str = "",
    paired_lines: bool = False,
    callout_format: str | None = None,
    show_n: bool = False,
    x_sublabels: dict[str, str] | None = None,
    ylim: list[float] | None = None,
    bounds: list[float] | None = None,
    comparisons: list[dict] | None = None,
):
    """Raincloud plot: single-factor or grouped side-by-side (dots + white IQR box + bounded KDE + brackets)."""
    reg = registry or IdentityRegistry(palette_name="psy_eeg")
    levels = _ordered_levels(df[x_col], x_order)
    groups = [None] if not group_col or group_col not in df.columns else _ordered_levels(df[group_col])
    is_grouped = len(groups) > 1
    x_pos = np.arange(len(levels), dtype=float)
    rng = np.random.default_rng(0)

    if paired_lines and not is_grouped:
        sub_df = df.copy()
        sub_df[x_col] = sub_df[x_col].astype(str)
        piv = sub_df.pivot_table(index=subject_col, columns=x_col, values=y_col, aggfunc="mean").reindex(columns=levels)
        for row in piv.to_numpy(dtype=float):
            ok = np.isfinite(row)
            if ok.sum() >= 2:
                ax.plot(x_pos[ok] - 0.17, row[ok], color="#b0bac5", lw=0.55, alpha=0.38, zorder=1)

    all_vals = df[y_col].dropna().to_numpy(dtype=float)
    y_span = float(all_vals.max() - all_vals.min()) if len(all_vals) else 1.0
    tick_labels = []
    slot_w = 0.78 / max(len(groups), 1)
    kde_scale = 0.28 / max(len(groups), 1)

    for gi, grp in enumerate(groups):
        sub_g = df if grp is None else df[df[group_col].astype(str) == grp]
        g_off = 0.0 if not is_grouped else (gi - (len(groups) - 1) / 2.0) * slot_w
        for xi, lvl in enumerate(levels):
            vals = sub_g.loc[sub_g[x_col].astype(str) == lvl, y_col].dropna().to_numpy(dtype=float)
            col, _ = reg.color_for_series(str(grp if is_grouped else lvl))
            cx = x_pos[xi] + g_off
            if len(vals) >= 3 and np.std(vals) > 1e-12:
                pad = 0.04 * (float(vals.max() - vals.min()) or y_span)
                lo_y = float(vals.min()) - pad
                hi_y = float(vals.max()) + pad
                if bounds is not None and len(bounds) == 2:
                    lo_y = max(float(bounds[0]), lo_y)
                    hi_y = min(float(bounds[1]), hi_y)
                ys = np.linspace(lo_y, hi_y, 120)
                dens = _reflected_kde(vals, ys, bounds=bounds)
                dens = dens / (dens.max() + 1e-12) * kde_scale
                ax.fill_betweenx(
                    ys, cx + 0.04, cx + 0.04 + dens, color=col, alpha=0.28, lw=0.85, edgecolor=col, zorder=2
                )
            if len(vals) >= 1:
                box_w = 0.07 if is_grouped else 0.10
                jit_w = 0.04 if is_grouped else 0.075
                dot_x = cx - (0.09 if is_grouped else 0.17)
                ax.boxplot(
                    [vals],
                    positions=[cx],
                    widths=box_w,
                    patch_artist=True,
                    showfliers=False,
                    medianprops={"color": col, "lw": 1.25},
                    boxprops={"facecolor": "white", "edgecolor": col, "lw": 0.85},
                    whiskerprops={"color": col, "lw": 0.75},
                    capprops={"color": col, "lw": 0.75},
                )
                jitter = rng.uniform(-jit_w, jit_w, size=len(vals))
                ax.scatter(
                    np.full(len(vals), dot_x) + jitter,
                    vals,
                    color=col,
                    s=7.5 if is_grouped else 8.5,
                    alpha=0.58,
                    edgecolors="none",
                    label=str(grp) if (is_grouped and xi == 0) else None,
                    zorder=3,
                )

    for lvl in levels:
        n_lvl = int(df.loc[df[x_col].astype(str) == lvl, y_col].notna().sum())
        sub_lbl = (x_sublabels or {}).get(lvl)
        tick_labels.append(f"{lvl}\n{sub_lbl}" if sub_lbl else (f"{lvl}\n(n={n_lvl})" if show_n else lvl))

    if ylim is not None and len(ylim) == 2:
        ax.set_ylim(float(ylim[0]), float(ylim[1]))
    elif callout_format:
        lo_y, hi_y = ax.get_ylim()
        ax.set_ylim(lo_y, hi_y + 0.14 * (hi_y - lo_y))

    if comparisons:
        _draw_comparisons(ax, comparisons, levels, top_reserve_frac=0.12 if callout_format else 0.0)

    if bounds is not None and len(bounds) == 2:
        lo_b, hi_b = float(bounds[0]), float(bounds[1])
        lo_cur, hi_cur = ax.get_ylim()
        ticks = [t for t in ax.get_yticks() if lo_b - 1e-9 <= t <= hi_b + 1e-9 and lo_cur - 1e-9 <= t <= hi_cur + 1e-9]
        if ticks:
            ax.set_yticks(ticks)

    if callout_format and not is_grouped:
        lo_y, hi_y = ax.get_ylim()
        y_call = hi_y - 0.03 * (hi_y - lo_y)
        for xi, lvl in enumerate(levels):
            vals = df.loc[df[x_col].astype(str) == lvl, y_col].dropna().to_numpy(dtype=float)
            c_val = float(np.median(vals)) if len(vals) else np.nan
            col, _ = reg.color_for_series(lvl)
            ax.text(
                xi,
                y_call,
                callout_format.format(val=c_val),
                color=col,
                fontsize=7.2,
                fontweight="bold",
                ha="center",
                va="top",
            )

    ax.set_xlim(-0.50, len(levels) - 0.42)
    _apply_grid_and_ticks(ax, levels, tick_labels)
    ax.set_ylabel(ylabel or y_col)
    if is_grouped:
        ax.legend(frameon=False, loc="best")
    if title:
        ax.set_title(title, loc="left", fontweight="bold")
    return ax


def draw_boxplot_panel(
    ax,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    subject_col: str = "subject_id",
    group_col: str | None = None,
    registry: IdentityRegistry | None = None,
    x_order: list[str] | None = None,
    paired_lines: bool = False,
    show_n: bool = True,
    title: str = "",
    ylabel: str = "",
    comparisons: list[dict] | None = None,
):
    """Boxplot with mandatory overlaid individual jittered points and optional paired slopes."""
    reg = registry or IdentityRegistry(palette_name="psy_eeg")
    levels = _ordered_levels(df[x_col], x_order)
    groups = [None] if not group_col or group_col not in df.columns else _ordered_levels(df[group_col])
    x_pos = np.arange(len(levels), dtype=float)
    width = 0.68 / max(len(groups), 1)
    rng = np.random.default_rng(1)
    tick_labels = []

    for gi, grp in enumerate(groups):
        sub = (df if grp is None else df[df[group_col].astype(str) == grp]).copy()
        offset = (gi - (len(groups) - 1) / 2.0) * width
        if paired_lines and subject_col in sub.columns:
            sub[x_col] = sub[x_col].astype(str)
            piv = sub.pivot_table(index=subject_col, columns=x_col, values=y_col, aggfunc="mean").reindex(
                columns=levels
            )
            for row in piv.to_numpy(dtype=float):
                ok = np.isfinite(row)
                if ok.sum() >= 2:
                    ax.plot(x_pos[ok] + offset, row[ok], color="#b0bac5", lw=0.55, alpha=0.45, zorder=1)
        for xi, lvl in enumerate(levels):
            vals = sub.loc[sub[x_col].astype(str) == lvl, y_col].dropna().to_numpy(dtype=float)
            col, _ = reg.color_for_series(str(grp or lvl))
            if len(vals):
                ax.boxplot(
                    [vals],
                    positions=[x_pos[xi] + offset],
                    widths=width * 0.58,
                    patch_artist=True,
                    showfliers=False,
                    medianprops={"color": "#171b21", "lw": 1.2},
                    boxprops={"facecolor": col, "alpha": 0.25, "edgecolor": col, "lw": 0.9},
                    whiskerprops={"color": col, "lw": 0.8},
                    capprops={"color": col, "lw": 0.8},
                )
                jitter = rng.uniform(-width * 0.16, width * 0.16, size=len(vals))
                ax.scatter(
                    np.full(len(vals), x_pos[xi] + offset) + jitter,
                    vals,
                    color=col,
                    s=9.0,
                    alpha=0.68,
                    edgecolors="white",
                    linewidths=0.25,
                    zorder=3,
                    label=str(grp) if (grp is not None and xi == 0) else None,
                )

    for lvl in levels:
        n_lvl = int(df.loc[df[x_col].astype(str) == lvl, y_col].notna().sum())
        tick_labels.append(f"{lvl}\n(n={n_lvl})" if (show_n and len(groups) == 1) else lvl)

    _apply_grid_and_ticks(ax, levels, tick_labels)
    if comparisons:
        _draw_comparisons(ax, comparisons, levels)
    ax.set_ylabel(ylabel or y_col)
    if title:
        ax.set_title(title, loc="left", fontweight="bold")
    if len(groups) > 1:
        ax.legend(frameon=False, loc="best")
    return ax


def draw_bar_panel(
    ax,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    group_col: str | None = None,
    error: str = "ci95",
    ymin: float | None = None,
    chance_level: float | None = None,
    registry: IdentityRegistry | None = None,
    x_order: list[str] | None = None,
    title: str = "",
    ylabel: str = "",
    within_subject: bool = False,
    subject_col: str = "subject_id",
    comparisons: list[dict] | None = None,
):
    """Zero-baseline (or chance-level) bar chart with mandatory overlaid individual points & CI/Morey-CI."""
    _check_bar_baseline(ymin, chance_level)
    reg = registry or IdentityRegistry(palette_name="psy_eeg")
    levels = _ordered_levels(df[x_col], x_order)
    groups = [None] if not group_col or group_col not in df.columns else _ordered_levels(df[group_col])
    x_pos = np.arange(len(levels), dtype=float)
    width = 0.72 / max(len(groups), 1)
    rng = np.random.default_rng(2)

    for gi, grp in enumerate(groups):
        sub = df if grp is None else df[df[group_col].astype(str) == grp]
        offset = (gi - (len(groups) - 1) / 2.0) * width
        if within_subject and subject_col in sub.columns:
            ws_means, ws_errs, _ = _within_subject_summary(sub, subject_col, x_col, y_col, levels, error=error)
        else:
            ws_means, ws_errs = None, None
        for xi, lvl in enumerate(levels):
            vals = sub.loc[sub[x_col].astype(str) == lvl, y_col].dropna().to_numpy(dtype=float)
            col, _ = reg.color_for_series(str(grp or lvl))
            m = ws_means[xi] if ws_means is not None else (float(np.mean(vals)) if len(vals) else np.nan)
            se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
            err = (
                ws_errs[xi]
                if ws_errs is not None
                else (
                    se
                    if error == "sem"
                    else (float(sp_stats.t.ppf(0.975, max(len(vals) - 1, 1)) * se) if len(vals) > 1 else 0.0)
                )
            )
            ax.bar(
                x_pos[xi] + offset,
                m,
                width=width * 0.78,
                color=col,
                alpha=0.35,
                edgecolor=col,
                lw=0.9,
                label=str(grp) if (grp is not None and xi == 0) else None,
                zorder=2,
            )
            ax.errorbar(
                [x_pos[xi] + offset], [m], yerr=[err], fmt="none", ecolor="#171b21", lw=1.0, capsize=2.5, zorder=4
            )
            if len(vals):
                jitter = rng.uniform(-width * 0.18, width * 0.18, size=len(vals))
                ax.scatter(
                    np.full(len(vals), x_pos[xi] + offset) + jitter,
                    vals,
                    color=col,
                    s=8.5,
                    alpha=0.72,
                    edgecolors="white",
                    linewidths=0.25,
                    zorder=3,
                )

    if chance_level is not None:
        ax.axhline(float(chance_level), color="#64748b", lw=0.8, ls="--", zorder=1)
    if ymin is not None:
        ax.set_ylim(bottom=float(ymin))
    _apply_grid_and_ticks(ax, levels, levels)
    if comparisons:
        _draw_comparisons(ax, comparisons, levels)
    ax.set_ylabel(ylabel or y_col)
    if title:
        ax.set_title(title, loc="left", fontweight="bold")
    if len(groups) > 1:
        ax.legend(frameon=False, loc="best")
    return ax


def draw_line_panel(
    fig,
    slot,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    hue_col: str | None = None,
    facet_col: str | None = None,
    error: str = "ci95",
    fit: str | None = None,
    x_order: list[str] | None = None,
    registry: IdentityRegistry | None = None,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    within_subject: bool = False,
    subject_col: str = "subject_id",
):
    """Factorial interaction line plot or continuous trend/psychometric curve with between- or within-subject CI."""
    reg = registry or IdentityRegistry(palette_name="psy_eeg")
    facets = [None] if not facet_col or facet_col not in df.columns else _ordered_levels(df[facet_col])
    hues = [None] if not hue_col or hue_col not in df.columns else _ordered_levels(df[hue_col])
    sub = slot.subgridspec(1, len(facets), wspace=0.18)
    axes = []
    all_vals = []

    is_numeric_x = pd.api.types.is_numeric_dtype(df[x_col]) and not x_order
    x_levels = sorted(df[x_col].unique().astype(float)) if is_numeric_x else _ordered_levels(df[x_col], x_order)
    x_pos = np.array(x_levels, dtype=float) if is_numeric_x else np.arange(len(x_levels), dtype=float)

    for fi, fval in enumerate(facets):
        ax = fig.add_subplot(sub[0, fi])
        axes.append(ax)
        fdf = df if fval is None else df[df[facet_col].astype(str) == fval]

        for hi, hval in enumerate(hues):
            hdf = fdf if hval is None else fdf[fdf[hue_col].astype(str) == hval]
            col, ls = reg.color_for_series(str(hval or y_col))
            mk = ["o", "s", "^", "D"][hi % 4]
            if within_subject and subject_col in hdf.columns and not is_numeric_x:
                means, errs, _ = _within_subject_summary(
                    hdf, subject_col, x_col, y_col, [str(x) for x in x_levels], error=error
                )
                for m_v, e_v in zip(means, errs):
                    if np.isfinite(m_v):
                        all_vals.extend([m_v - e_v, m_v + e_v])
            else:
                means, errs = [], []
                for xv in x_levels:
                    mask = (hdf[x_col].astype(float) == xv) if is_numeric_x else (hdf[x_col].astype(str) == str(xv))
                    vals = hdf.loc[mask, y_col].dropna().to_numpy(dtype=float)
                    m = float(np.mean(vals)) if len(vals) else np.nan
                    se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
                    err = (
                        se
                        if error == "sem"
                        else (float(sp_stats.t.ppf(0.975, max(len(vals) - 1, 1)) * se) if len(vals) > 1 else 0.0)
                    )
                    means.append(m)
                    errs.append(err)
                    if np.isfinite(m):
                        all_vals.extend([m - err, m + err])
            m_arr, e_arr = np.array(means), np.array(errs)
            lbl = str(hval) if (fi == 0 and hval is not None) else None
            if is_numeric_x:
                ax.fill_between(x_pos, m_arr - e_arr, m_arr + e_arr, color=col, alpha=0.16, lw=0)
                if fit == "logistic" and len(x_pos) >= 4:
                    ax.plot(x_pos, m_arr, marker=mk, ls="none", color=col, markersize=3.5, label=lbl)

                    def _logi(x, lo, hi, k, x0):
                        return lo + (hi - lo) / (1.0 + np.exp(-k * (x - x0)))

                    try:
                        is_prob = bool(np.nanmin(m_arr) >= 0.0 and np.nanmax(m_arr) <= 1.0)
                        bnds = (
                            ([0.0, 0.0, -np.inf, -np.inf], [1.0, 1.0, np.inf, np.inf]) if is_prob else (-np.inf, np.inf)
                        )
                        popt, _ = optimize.curve_fit(
                            _logi,
                            x_pos,
                            m_arr,
                            p0=[float(np.nanmin(m_arr)), float(np.nanmax(m_arr)), 1.0, float(np.median(x_pos))],
                            bounds=bnds,
                            maxfev=5000,
                        )
                        xg = np.linspace(float(x_pos.min()), float(x_pos.max()), 120)
                        ax.plot(xg, _logi(xg, *popt), color=col, ls=ls, lw=1.3)
                    except Exception:
                        ax.plot(x_pos, m_arr, color=col, ls=ls, lw=1.3)
                else:
                    ax.plot(x_pos, m_arr, marker=mk, color=col, ls=ls, markersize=3.5, lw=1.3, label=lbl)
            else:
                ax.errorbar(
                    x_pos, m_arr, yerr=e_arr, fmt=mk, color=col, ls=ls, markersize=4.0, lw=1.3, capsize=2.5, label=lbl
                )

        if not is_numeric_x:
            ax.set_xticks(x_pos)
            ax.set_xticklabels([str(x) for x in x_levels])
        ax.set_xlabel(xlabel or x_col)
        if fi == 0:
            ax.set_ylabel(ylabel or y_col)
        else:
            ax.tick_params(labelleft=False)
        if fval is not None:
            ax.set_title(str(fval), fontsize=6.5)

    if all_vals:
        lo, hi = min(all_vals), max(all_vals)
        pad = 0.08 * (hi - lo or 1.0)
        for a in axes:
            a.set_ylim(lo - pad, hi + pad)
    if hues != [None] and len(hues) > 1:
        axes[0].legend(frameon=False, loc="best")
    if title:
        sub_t = axes[0].get_title()
        axes[0].set_title("")
        axes[0].set_title(f"{title} ({sub_t})" if sub_t else title, loc="left", fontweight="bold")
    return axes[0]


def draw_density_panel(
    ax,
    df: pd.DataFrame,
    x_col: str,
    group_col: str,
    group_order: list[str] | None = None,
    xlim: list[float] | None = None,
    cutoff_x: float | None = None,
    note_box: str | None = None,
    scale_factor: float = 1000.0,
    registry: IdentityRegistry | None = None,
    bounds: list[float] | None = None,
    title: str = "",
    xlabel: str = "",
    ylabel: str = r"Density ($\mathrm{s}^{-1}$)",
):
    """Overlaid KDE density curves of subject-level summaries with median drop-lines & direct callouts."""
    reg = registry or IdentityRegistry(palette_name="psy_eeg")
    groups = _ordered_levels(df[group_col], group_order)

    all_x = df[x_col].dropna().to_numpy(dtype=float)
    x_lo = float(xlim[0]) if xlim else float(all_x.min())
    x_hi = float(xlim[1]) if xlim else float(all_x.max())
    span = max(x_hi - x_lo, 1e-12)
    grid_lo = max(float(bounds[0]), x_lo) if bounds else x_lo
    grid_hi = min(float(bounds[1]), x_hi) if bounds else x_hi
    xs = np.linspace(grid_lo, grid_hi, 240)
    peak_y_max = 0.0
    peaks_info = []

    for grp in groups:
        vals = df.loc[df[group_col].astype(str) == grp, x_col].dropna().to_numpy(dtype=float)
        if len(vals) < 3 or np.std(vals) <= 1e-12:
            continue
        col, _ = reg.color_for_series(grp)
        ys = _reflected_kde(vals, xs, bounds=bounds) * scale_factor
        peak_y_max = max(peak_y_max, float(ys.max()))
        ax.fill_between(xs, 0.0, ys, color=col, alpha=0.14, zorder=1)
        ax.plot(xs, ys, color=col, lw=1.5, zorder=2)

        med_x = float(np.median(vals))
        med_y = float(_reflected_kde(vals, np.array([med_x]), bounds=bounds)[0] * scale_factor)
        ax.plot([med_x, med_x], [0.0, med_y], color=col, lw=0.9, ls="--", zorder=3)
        ax.scatter([med_x], [med_y], color=col, s=16, edgecolors="white", linewidths=0.5, zorder=4)
        peaks_info.append((grp, med_x, med_y, col))

    ax.set_xlim(x_lo, x_hi)
    y_top = peak_y_max * 1.28 if peak_y_max > 0 else 1.0
    ax.set_ylim(0.0, y_top)

    for idx, (grp, mx, my, col) in enumerate(peaks_info):
        ax.plot([], [], color=col, lw=1.5, label=f"{grp} ({mx:.0f} ms)")

    if len(peaks_info) <= 2:
        for idx, (grp, mx, my, col) in enumerate(peaks_info):
            ha = "right" if idx == 0 and len(peaks_info) > 1 and mx < (x_lo + x_hi) * 0.45 else "left"
            dx = -0.02 * span if ha == "right" else 0.02 * span
            ax.text(
                mx + dx,
                min(my + 0.06 * y_top, y_top * 0.94),
                f"{grp}\n{mx:.0f} ms",
                color=col,
                fontsize=6.2,
                fontweight="bold",
                ha=ha,
                va="bottom",
            )
    else:
        ax.legend(frameon=False, loc="upper right")

    if cutoff_x is not None:
        ax.axvline(float(cutoff_x), color="#9aa5b1", lw=0.8, ls=":", zorder=1)
    if note_box:
        ax.text(
            0.97,
            0.45,
            note_box,
            transform=ax.transAxes,
            fontsize=5.8,
            ha="right",
            va="center",
            color="#334155",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "lw": 0.7},
        )

    ax.set_xlabel(xlabel or x_col)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", fontweight="bold")
    return ax


def draw_corr_panel(
    ax,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    group_col: str | None = None,
    method: str = "pearson",
    partial: bool = False,
    registry: IdentityRegistry | None = None,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
):
    """Bivariate correlation scatter + regression + 95% CI, supporting per-group r/p and group-partial residuals."""
    reg = registry or IdentityRegistry(palette_name="psy_eeg")
    has_groups = bool(group_col and group_col in df.columns)
    if partial and has_groups:
        work = df.copy()
        work[x_col] = pd.to_numeric(work[x_col], errors="coerce") - work.groupby(group_col)[x_col].transform("mean")
        work[y_col] = pd.to_numeric(work[y_col], errors="coerce") - work.groupby(group_col)[y_col].transform("mean")
        groups = _ordered_levels(work[group_col])
        for gi, grp in enumerate(groups):
            sub = work[work[group_col].astype(str) == grp]
            x = sub[x_col].to_numpy(dtype=float)
            y = sub[y_col].to_numpy(dtype=float)
            ok = np.isfinite(x) & np.isfinite(y)
            col = reg.color_for_series(str(grp))[0]
            mk = ["o", "s", "^", "D"][gi % 4]
            ax.scatter(
                x[ok],
                y[ok],
                color=col,
                marker=mk,
                s=16,
                alpha=0.78,
                edgecolors="white",
                linewidths=0.3,
                label=str(grp),
                zorder=3,
            )
        xa = work[x_col].to_numpy(dtype=float)
        ya = work[y_col].to_numpy(dtype=float)
        ok = np.isfinite(xa) & np.isfinite(ya)
        xa, ya = xa[ok], ya[ok]
        if len(xa) >= 3 and np.std(xa) > 1e-12 and np.std(ya) > 1e-12:
            res = sp_stats.linregress(xa, ya)
            xs = np.linspace(float(xa.min()), float(xa.max()), 80)
            ys = res.intercept + res.slope * xs
            ax.plot(xs, ys, color="#171b21", lw=1.25, zorder=4)
            s_err = np.sqrt(np.sum((ya - (res.intercept + res.slope * xa)) ** 2) / max(len(xa) - 2, 1))
            t_val = sp_stats.t.ppf(0.975, max(len(xa) - 2, 1))
            ci = (
                t_val
                * s_err
                * np.sqrt(1.0 / len(xa) + (xs - xa.mean()) ** 2 / max(np.sum((xa - xa.mean()) ** 2), 1e-12))
            )
            ax.fill_between(xs, ys - ci, ys + ci, color="#64748b", alpha=0.14, lw=0, zorder=2)
            sr, sp = sp_stats.spearmanr(xa, ya) if method == "spearman" else (res.rvalue, res.pvalue)
            if np.isfinite(sr) and np.isfinite(sp) and 0.0 <= sp <= 1.0:
                sym = "ρ_partial" if method == "spearman" else "r_partial"
                p_txt = f"p = {sp:.3f}" if sp >= 0.001 else "p < 0.001"
                ax.text(
                    0.04,
                    0.96,
                    f"{sym} = {sr:.2f}, {p_txt} (n={len(xa)})",
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    fontsize=5.8,
                )
        ax.set_xlabel(xlabel or f"{x_col} (group-adjusted)")
        ax.set_ylabel(ylabel or f"{y_col} (group-adjusted)")
        ax.legend(frameon=False, loc="lower right")
        if title:
            ax.set_title(title, loc="left", fontweight="bold")
        return ax

    groups = [None] if not has_groups else _ordered_levels(df[group_col])
    stat_lines = []
    for gi, grp in enumerate(groups):
        sub = df if grp is None else df[df[group_col].astype(str) == grp]
        x = pd.to_numeric(sub[x_col], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(sub[y_col], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        col = "#2B5B84" if grp is None else reg.color_for_series(str(grp))[0]
        mk = ["o", "s", "^", "D"][gi % 4]
        ax.scatter(
            x,
            y,
            color=col,
            marker=mk,
            s=16,
            alpha=0.78,
            edgecolors="white",
            linewidths=0.3,
            label=str(grp) if grp is not None else None,
            zorder=3,
        )
        if len(x) >= 3 and np.std(x) > 1e-12 and np.std(y) > 1e-12:
            res = sp_stats.linregress(x, y)
            xs = np.linspace(float(x.min()), float(x.max()), 80)
            ys = res.intercept + res.slope * xs
            ax.plot(xs, ys, color=col, lw=1.25, zorder=4)
            s_err = np.sqrt(np.sum((y - (res.intercept + res.slope * x)) ** 2) / max(len(x) - 2, 1))
            t_val = sp_stats.t.ppf(0.975, max(len(x) - 2, 1))
            ci = t_val * s_err * np.sqrt(1.0 / len(x) + (xs - x.mean()) ** 2 / max(np.sum((x - x.mean()) ** 2), 1e-12))
            ax.fill_between(xs, ys - ci, ys + ci, color=col, alpha=0.14, lw=0, zorder=2)

            stat_r, stat_p = sp_stats.spearmanr(x, y) if method == "spearman" else (res.rvalue, res.pvalue)
            if np.isfinite(stat_r) and np.isfinite(stat_p) and 0.0 <= stat_p <= 1.0:
                sym = "ρ" if method == "spearman" else "r"
                p_txt = f"p = {stat_p:.3f}" if stat_p >= 0.001 else "p < 0.001"
                prefix = f"{grp}: " if grp is not None else ""
                stat_lines.append((f"{prefix}{sym} = {stat_r:.2f}, {p_txt} (n={len(x)})", col))
        else:
            prefix = f"{grp}: " if grp is not None else ""
            stat_lines.append((f"{prefix}inestimable (zero variance, n={len(x)})", "#64748b"))

    for li, (s_txt, s_col) in enumerate(stat_lines):
        ax.text(
            0.04,
            0.96 - li * 0.08,
            s_txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=5.6 if len(stat_lines) > 1 else 6.0,
            color="#171b21" if len(stat_lines) == 1 else s_col,
        )

    ax.set_xlabel(xlabel or x_col)
    ax.set_ylabel(ylabel or y_col)
    if title:
        ax.set_title(title, loc="left", fontweight="bold")
    if len(groups) > 1:
        ax.legend(frameon=False, loc="lower right")
    return ax


def _sig_stars(p: float) -> str:
    if not np.isfinite(p) or p < 0.0 or p > 1.0:
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment on a 1D array of finite p-values."""
    m = len(pvals)
    if m == 0:
        return pvals
    order = np.argsort(pvals)
    ranked = pvals[order]
    adj = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m, dtype=float)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


def draw_corr_heatmap_panel(
    ax,
    df: pd.DataFrame,
    row_cols: list[str],
    col_cols: list[str] | None = None,
    method: str = "pearson",
    triangle: str | None = None,
    cmap: str = "RdBu_r",
    correction: str = "fdr_bh",
    title: str = "",
):
    """Correlation matrix heatmap (RdBu_r centered at 0) with r values & BH-FDR-corrected stars."""
    col_cols = col_cols or row_cols
    nr, nc = len(row_cols), len(col_cols)
    rmat = np.full((nr, nc), np.nan)
    pmat = np.full((nr, nc), np.nan)
    is_square = row_cols == col_cols
    test_cells = []

    for i, rc in enumerate(row_cols):
        for j, cc in enumerate(col_cols):
            if is_square and triangle == "lower" and j > i:
                continue
            x = pd.to_numeric(df[rc], errors="coerce").to_numpy(dtype=float)
            y = pd.to_numeric(df[cc], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= 3 and np.std(x[ok]) > 1e-12 and np.std(y[ok]) > 1e-12:
                r, p = sp_stats.spearmanr(x[ok], y[ok]) if method == "spearman" else sp_stats.pearsonr(x[ok], y[ok])
                if np.isfinite(r) and np.isfinite(p):
                    rmat[i, j], pmat[i, j] = float(r), float(p)
                    if not (is_square and i >= j):
                        test_cells.append((i, j, float(p)))

    qmat = pmat.copy()
    if correction == "fdr_bh" and test_cells:
        q_vals = _bh_fdr(np.array([c[2] for c in test_cells], dtype=float))
        for (i, j, _), qv in zip(test_cells, q_vals):
            qmat[i, j] = qv
            if is_square:
                qmat[j, i] = qv

    masked = np.ma.masked_invalid(rmat)
    im = ax.imshow(masked, cmap=cmap, vmin=-1.0, vmax=1.0, aspect="equal", interpolation="nearest")
    cm = plt.get_cmap(cmap)
    for i in range(nr):
        for j in range(nc):
            val = rmat[i, j]
            if not np.isfinite(val):
                continue
            rgba = cm((val + 1.0) / 2.0)
            txt_col = ink(matplotlib.colors.to_hex(rgba[:3]))
            stars = "" if (is_square and i == j) else _sig_stars(qmat[i, j])
            ax.text(j, i, f"{val:.2f}{stars}", ha="center", va="center", fontsize=5.5, color=txt_col)

    ax.set_xticks(np.arange(nc))
    ax.set_xticklabels(col_cols, rotation=30, ha="right", fontsize=5.8)
    ax.set_yticks(np.arange(nr))
    ax.set_yticklabels(row_cols, fontsize=5.8)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    base_lbl = "Spearman ρ" if method == "spearman" else "Pearson r"
    cbar.set_label(f"{base_lbl} (* q<.05)" if correction == "fdr_bh" else base_lbl, fontsize=6)
    cbar.ax.tick_params(labelsize=5.5)
    if title:
        ax.set_title(title, loc="left", fontweight="bold")
    return ax


def plot_behavior(spec: dict, base_dir: Path | None = None) -> dict:
    """Standalone CLI entry point for behavior_plot.py."""
    preset = spec.get("preset", "brain-paper")
    p_cfg = get_preset(preset)
    w_mm = float(spec.get("width_mm", p_cfg["single_col_mm"]))
    h_mm = float(spec.get("height_mm", 85.0))
    data_path = Path(spec["data"])
    if base_dir and not data_path.is_absolute():
        data_path = (base_dir / data_path).resolve()

    kind = spec["kind"]
    out_stem = Path(spec["out"])
    if base_dir and not out_stem.is_absolute():
        out_stem = (base_dir / out_stem).resolve()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_stem.with_suffix(".png")
    svg_path = out_stem.with_suffix(".svg")
    reg = IdentityRegistry(palette_name=spec.get("palette", "psy_eeg"))

    if kind == "behavior_heatmap":
        all_cols = list(dict.fromkeys([*spec["row_cols"], *(spec.get("col_cols") or [])]))
        from brain_adapters import load_subject_wide_table

        df, prov = load_subject_wide_table(
            data_path,
            all_cols,
            subject_col=spec.get("subject_col", "subject_id"),
            filter_query=spec.get("filter_query"),
        )
    elif kind == "behavior_corr":
        need_cols = [spec["x"], spec["y"]] + ([spec["group_col"]] if spec.get("group_col") else [])
        from brain_adapters import load_subject_wide_table

        df, prov = load_subject_wide_table(
            data_path,
            need_cols,
            subject_col=spec.get("subject_col", "subject_id"),
            group_col=spec.get("group_col"),
            filter_query=spec.get("filter_query"),
        )
    else:
        extra = [c for c in (spec.get("facet_col"), spec.get("hue")) if c]
        val_col = spec.get("y") or spec["x"]
        df, prov = aggregate_behavior_table(
            data_path,
            value_col=val_col,
            subject_col=spec.get("subject_col", "subject_id"),
            group_col=spec.get("group_col"),
            condition_col=spec.get("condition_col") or (None if kind == "behavior_density" else spec.get("x")),
            x_col=None if kind == "behavior_density" else spec.get("x"),
            extra_cols=extra,
            agg=spec.get("agg", "mean"),
            filter_query=spec.get("filter_query"),
        )

    with plt.rc_context(rc_params(preset)):
        fig = plt.figure(figsize=(w_mm * MM, h_mm * MM), dpi=p_cfg["dpi"], layout="constrained")
        gs = fig.add_gridspec(1, 1)
        slot = gs[0, 0]

        if kind == "behavior_line":
            draw_line_panel(
                fig,
                slot,
                df,
                spec["x"],
                spec["y"],
                spec.get("hue") or spec.get("group_col"),
                spec.get("facet_col"),
                spec.get("error", "ci95"),
                spec.get("fit"),
                spec.get("x_order"),
                registry=reg,
                title=spec.get("title", ""),
                xlabel=spec.get("xlabel", spec["x"]),
                ylabel=spec.get("ylabel", spec["y"]),
                within_subject=bool(spec.get("within_subject", False)),
                subject_col=spec.get("subject_col", "subject_id"),
            )
        else:
            ax = fig.add_subplot(slot)
            if kind == "behavior_raincloud":
                draw_raincloud_panel(
                    ax,
                    df,
                    spec["x"],
                    spec["y"],
                    spec.get("subject_col", "subject_id"),
                    spec.get("group_col"),
                    registry=reg,
                    x_order=spec.get("x_order"),
                    title=spec.get("title", ""),
                    ylabel=spec.get("ylabel", spec["y"]),
                    paired_lines=bool(spec.get("paired_lines", False)),
                    callout_format=spec.get("callout_format"),
                    show_n=bool(spec.get("show_n", False)),
                    x_sublabels=spec.get("x_sublabels"),
                    ylim=spec.get("ylim"),
                    bounds=spec.get("bounds"),
                    comparisons=spec.get("comparisons"),
                )
            elif kind == "behavior_box":
                draw_boxplot_panel(
                    ax,
                    df,
                    spec["x"],
                    spec["y"],
                    spec.get("subject_col", "subject_id"),
                    spec.get("group_col"),
                    registry=reg,
                    x_order=spec.get("x_order"),
                    paired_lines=bool(spec.get("paired_lines", False)),
                    show_n=bool(spec.get("show_n", True)),
                    title=spec.get("title", ""),
                    ylabel=spec.get("ylabel", spec["y"]),
                    comparisons=spec.get("comparisons"),
                )
            elif kind == "behavior_bar":
                draw_bar_panel(
                    ax,
                    df,
                    spec["x"],
                    spec["y"],
                    spec.get("group_col"),
                    spec.get("error", "ci95"),
                    spec.get("ymin"),
                    spec.get("chance_level"),
                    registry=reg,
                    x_order=spec.get("x_order"),
                    title=spec.get("title", ""),
                    ylabel=spec.get("ylabel", spec["y"]),
                    within_subject=bool(spec.get("within_subject", False)),
                    subject_col=spec.get("subject_col", "subject_id"),
                    comparisons=spec.get("comparisons"),
                )
            elif kind == "behavior_density":
                draw_density_panel(
                    ax,
                    df,
                    spec["x"],
                    spec["group_col"],
                    spec.get("group_order"),
                    spec.get("xlim"),
                    spec.get("cutoff_x"),
                    spec.get("note_box"),
                    float(spec.get("scale_factor", 1000.0)),
                    registry=reg,
                    bounds=spec.get("bounds"),
                    title=spec.get("title", ""),
                    xlabel=spec.get("xlabel", spec["x"]),
                    ylabel=spec.get("ylabel", r"Density ($\mathrm{s}^{-1}$)"),
                )
            elif kind == "behavior_corr":
                draw_corr_panel(
                    ax,
                    df,
                    spec["x"],
                    spec["y"],
                    spec.get("group_col"),
                    spec.get("method", "pearson"),
                    partial=bool(spec.get("partial", False)),
                    registry=reg,
                    title=spec.get("title", ""),
                    xlabel=spec.get("xlabel", spec["x"]),
                    ylabel=spec.get("ylabel", spec["y"]),
                )
            elif kind == "behavior_heatmap":
                draw_corr_heatmap_panel(
                    ax,
                    df,
                    spec["row_cols"],
                    spec.get("col_cols"),
                    spec.get("method", "pearson"),
                    spec.get("triangle"),
                    spec.get("cmap", "RdBu_r"),
                    correction=spec.get("correction", "fdr_bh"),
                    title=spec.get("title", ""),
                )
            else:
                raise ValueError(f"Unsupported behavior kind {kind!r}")

        fig.savefig(png_path, dpi=p_cfg["dpi"])
        fig.savefig(svg_path)
        qa = evaluate_figure(fig, spec=spec, preset_name=preset, png_path=png_path, svg_path=svg_path)
        plt.close(fig)

    rec = {"outputs": {"png": str(png_path), "svg": str(svg_path)}, "provenance": prov, "qa": qa, "spec": spec}
    Path(f"{out_stem}_run.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf8")
    return rec


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "plot":
        print("Usage: python behavior_plot.py plot <spec.json>", file=sys.stderr)
        raise SystemExit(2)
    sp = Path(sys.argv[2])
    out = plot_behavior(json.loads(sp.read_text(encoding="utf8")), base_dir=sp.parent)
    print(f"wrote {out['outputs']['png']} (QA: {out['qa']['overall']})")
