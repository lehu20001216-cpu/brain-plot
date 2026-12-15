"""Universal Grammar-of-Graphics + Facet + Overlay Engine for brain-plot V3.

Covers behavioral, psychophysics, physiological/pupillometry time-series,
learning curves, ROC/AUC, clustered heatmaps, forest plots, and arbitrary
M x N factorial grids, with unified stat brackets, shaded windows, and inset zoom.

CLI:
    python grammar_plot.py plot <spec.json>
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
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import curve_fit

from brain_adapters import load_any_table
from brain_qa import evaluate_figure
from brain_style import IdentityRegistry, MM, PALETTES, get_preset, rc_params

PALETTE = PALETTES["psy_eeg"]


def _series_style(hv: str | None, registry: IdentityRegistry | None) -> dict:
    if hv is None:
        pal = PALETTES.get(registry.palette_name, PALETTE) if registry is not None else PALETTE
        return {"color": pal[0], "linestyle": "-"}
    if registry is not None:
        return registry.series_encoding(str(hv))
    return {"color": PALETTE[0], "linestyle": "-"}


def apply_panel_overlays(
    ax,
    spec: dict,
    *,
    include_structural: bool = True,
    include_annotations: bool = True,
) -> None:
    """Apply universal annotations (shaded windows, ref lines, stat brackets, callouts, inset zoom) to any Axes."""
    if include_structural:
        for win in spec.get("shaded_windows") or []:
            ax.axvspan(
                float(win["x0"]),
                float(win["x1"]),
                color=win.get("color", "#CBD5E1"),
                alpha=float(win.get("alpha", 0.25)),
                zorder=0,
                label=win.get("label"),
            )
        for rl in spec.get("ref_lines") or []:
            axis = rl.get("axis", "x")
            val = float(rl["value"])
            kw = {
                "color": rl.get("color", "#475569"),
                "ls": rl.get("ls", "--"),
                "lw": float(rl.get("lw", 0.9)),
                "zorder": 1,
            }
            if rl.get("label"):
                kw["label"] = rl["label"]
            if axis == "y":
                ax.axhline(val, **kw)
            else:
                ax.axvline(val, **kw)

    if not include_annotations:
        return

    brackets = spec.get("stat_brackets") or []
    if brackets:
        y_min, y_max = ax.get_ylim()
        span = max(y_max - y_min, 1e-6)
        tick_labels = [t.get_text() for t in ax.get_xticklabels()]
        tick_locs = list(ax.get_xticks())

        def _resolve_x(val):
            if isinstance(val, (int, float)):
                return float(val)
            sval = str(val)
            if sval in tick_labels:
                return float(tick_locs[tick_labels.index(sval)])
            raise ValueError(f"stat_brackets: cannot resolve x={val!r} in tick labels {tick_labels}")

        max_top = y_max
        for bi, br in enumerate(brackets):
            x0 = _resolve_x(br["x0"])
            x1 = _resolve_x(br["x1"])
            y_base = float(br["y"]) if "y" in br else (y_max + (0.04 + 0.09 * bi) * span)
            dh = float(br.get("dh", 0.03 * span))
            col = br.get("color", "#171b21")
            ax.plot([x0, x0, x1, x1], [y_base, y_base + dh, y_base + dh, y_base], color=col, lw=0.9, clip_on=False)
            ax.text(
                0.5 * (x0 + x1),
                y_base + dh * 1.15,
                str(br.get("text", "*")),
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold",
                color=col,
            )
            max_top = max(max_top, y_base + dh * 2.4)
        if max_top > y_max:
            ax.set_ylim(y_min, max_top)

    for co in spec.get("callouts") or []:
        xy = tuple(float(v) for v in co["xy"])
        xytext = tuple(float(v) for v in co["xytext"])
        ax.annotate(
            str(co["text"]),
            xy=xy,
            xytext=xytext,
            fontsize=5.8,
            color=co.get("color", "#171b21"),
            arrowprops={"arrowstyle": "->", "lw": 0.8, "color": co.get("color", "#171b21")},
        )

    iz = spec.get("inset_zoom")
    if isinstance(iz, dict) and "xlim" in iz and "ylim" in iz:
        bounds = iz.get("bounds", [0.56, 0.56, 0.40, 0.40])
        axins = ax.inset_axes(bounds)
        for line in ax.get_lines():
            axins.plot(
                line.get_xdata(),
                line.get_ydata(),
                color=line.get_color(),
                lw=line.get_linewidth(),
                ls=line.get_linestyle(),
                alpha=line.get_alpha(),
            )
        axins.set_xlim(float(iz["xlim"][0]), float(iz["xlim"][1]))
        axins.set_ylim(float(iz["ylim"][0]), float(iz["ylim"][1]))
        axins.tick_params(labelsize=4.8)
        ax.indicate_inset_zoom(axins, edgecolor="#475569", lw=0.7)


def _hue_palette(vals: list, registry: IdentityRegistry | None = None) -> dict:
    if registry is not None:
        return {v: registry.color_for_series(str(v))[0] for v in vals}
    return {v: PALETTE[i % len(PALETTE)] for i, v in enumerate(vals)}


def _draw_categorical(
    ax,
    df: pd.DataFrame,
    x: str,
    y: str,
    hue: str | None,
    geom: str,
    spec: dict,
    *,
    registry: IdentityRegistry | None = None,
    show_legend: bool = True,
) -> None:
    cats = list(dict.fromkeys(df[x].astype(str)))
    hues = list(dict.fromkeys(df[hue].astype(str))) if hue and hue in df.columns else [None]
    n_h = len(hues)
    rng = np.random.default_rng(42)
    paired_col = spec.get("paired_id")

    for hi, hv in enumerate(hues):
        offset = (hi - (n_h - 1) / 2.0) * (0.72 / max(n_h, 1)) if n_h > 1 else 0.0
        width = 0.62 / max(n_h, 1)
        st = _series_style(hv, registry)
        col = st["color"]
        marker = st.get("marker", "o")
        sub_h = df[df[hue].astype(str) == hv] if hv is not None else df
        for ci, cat in enumerate(cats):
            vals = sub_h.loc[sub_h[x].astype(str) == cat, y].dropna().to_numpy(dtype=float)
            if len(vals) == 0:
                continue
            pos = ci + offset
            if geom in ("raincloud", "violin") and len(vals) >= 3 and np.ptp(vals) > 0:
                vp = ax.violinplot([vals], positions=[pos], widths=width * 0.95, showmeans=False, showextrema=False)
                for body in vp["bodies"]:
                    if geom == "raincloud":
                        verts = body.get_paths()[0].vertices
                        verts[:, 0] = np.clip(verts[:, 0], pos, pos + width * 0.5)
                    body.set_facecolor(col)
                    body.set_alpha(0.35)
                    body.set_edgecolor("none")
            if geom in ("raincloud", "box"):
                ax.boxplot(
                    [vals],
                    positions=[pos],
                    widths=width * 0.35,
                    showfliers=False,
                    patch_artist=True,
                    boxprops={"facecolor": col, "alpha": 0.55, "linewidth": 0.7},
                    medianprops={"color": "#171b21", "linewidth": 1.0},
                    whiskerprops={"color": "#475569", "linewidth": 0.7},
                    capprops={"color": "#475569", "linewidth": 0.7},
                )
            if geom == "bar":
                mean_v = float(np.mean(vals))
                sem_v = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
                ax.bar(
                    pos,
                    mean_v,
                    width=width * 0.75,
                    color=col,
                    alpha=0.65,
                    edgecolor="#171b21",
                    lw=0.6,
                    yerr=sem_v,
                    capsize=2.5,
                    error_kw={"lw": 0.8, "color": "#171b21"},
                )
            if geom in ("raincloud", "strip", "box", "bar"):
                dx = (
                    rng.uniform(-width * 0.16, -width * 0.03, size=len(vals))
                    if geom == "raincloud"
                    else rng.uniform(-width * 0.18, width * 0.18, size=len(vals))
                )
                ax.scatter(
                    pos + dx,
                    vals,
                    s=11,
                    color=col,
                    marker=marker,
                    alpha=0.72,
                    edgecolors="white",
                    linewidths=0.35,
                    label=str(hv) if (ci == 0 and hv is not None) else None,
                    zorder=3,
                )
            elif hv is not None and ci == 0:
                ax.plot([], [], color=col, lw=4, alpha=0.6, label=str(hv))

    if paired_col and paired_col in df.columns and n_h == 1:
        for _, grp in df.groupby(paired_col, sort=False):
            xs_p = [cats.index(str(c)) for c in grp[x] if str(c) in cats]
            ys_p = grp[y].to_numpy(dtype=float)
            if len(xs_p) >= 2 and len(xs_p) == len(ys_p):
                ax.plot(xs_p, ys_p, color="#94a3b8", lw=0.6, alpha=0.45, zorder=1)

    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats)
    if show_legend and hues != [None] and len(hues) > 1:
        ax.legend(frameon=False, fontsize=5.5, loc="best")


def _draw_scatter(
    ax,
    df: pd.DataFrame,
    x: str,
    y: str,
    hue: str | None,
    spec: dict,
    *,
    registry: IdentityRegistry | None = None,
    show_legend: bool = True,
) -> None:
    hues = list(dict.fromkeys(df[hue].astype(str))) if hue and hue in df.columns else [None]
    for hv in hues:
        sub = df[df[hue].astype(str) == hv] if hv is not None else df
        xv = sub[x].to_numpy(dtype=float)
        yv = sub[y].to_numpy(dtype=float)
        m = np.isfinite(xv) & np.isfinite(yv)
        xv, yv = xv[m], yv[m]
        if len(xv) < 2:
            continue
        st = _series_style(hv, registry)
        col = st["color"]
        ls = st["linestyle"]
        marker = st.get("marker", "o")
        ax.scatter(
            xv,
            yv,
            s=15,
            color=col,
            marker=marker,
            alpha=0.75,
            edgecolors="white",
            lw=0.4,
            label=str(hv) if hv is not None else None,
        )
        if spec.get("reg", True):
            order = int(spec.get("poly_order", 1))
            coeffs = np.polyfit(xv, yv, order)
            x_grid = np.linspace(xv.min(), xv.max(), 120)
            y_hat = np.polyval(coeffs, x_grid)
            ax.plot(x_grid, y_hat, color=col, linestyle=ls, lw=1.35)
            if order == 1 and len(xv) >= 4:
                # 95% confidence band for linear fit
                res = yv - np.polyval(coeffs, xv)
                s_err = np.sqrt(np.sum(res**2) / (len(xv) - 2))
                t_val = stats.t.ppf(0.975, len(xv) - 2)
                ci = (
                    t_val
                    * s_err
                    * np.sqrt(1.0 / len(xv) + (x_grid - xv.mean()) ** 2 / max(np.sum((xv - xv.mean()) ** 2), 1e-12))
                )
                ax.fill_between(x_grid, y_hat - ci, y_hat + ci, color=col, alpha=0.15, lw=0)

    if spec.get("corr_stat"):
        xv = df[x].to_numpy(dtype=float)
        yv = df[y].to_numpy(dtype=float)
        m = np.isfinite(xv) & np.isfinite(yv)
        if m.sum() >= 3:
            fn = stats.spearmanr if spec["corr_stat"] == "spearman" else stats.pearsonr
            r_val, p_val = fn(xv[m], yv[m])
            sym = "ρ" if spec["corr_stat"] == "spearman" else "r"
            p_txt = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.3f}"
            ax.text(
                0.04,
                0.94,
                f"{sym} = {r_val:.2f}, {p_txt}",
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=5.8,
                color="#171b21",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
            )
    if show_legend and len(hues) > 1:
        ax.legend(frameon=False, fontsize=5.5, loc="best")


def _draw_timeseries(
    ax,
    df: pd.DataFrame,
    x: str,
    y: str,
    hue: str | None,
    spec: dict,
    *,
    registry: IdentityRegistry | None = None,
    show_legend: bool = True,
) -> None:
    subj_col = spec.get("subject_col")
    hues = list(dict.fromkeys(df[hue].astype(str))) if hue and hue in df.columns else [None]
    err_mode = spec.get("err", "sem")

    for hv in hues:
        sub = df[df[hue].astype(str) == hv] if hv is not None else df
        st = _series_style(hv, registry)
        col = st["color"]
        ls = st["linestyle"]
        if subj_col and subj_col in sub.columns:
            sub = sub.groupby([subj_col, x], as_index=False)[y].mean()
        grp = sub.groupby(x, as_index=False)[y].agg(["mean", "sem", "count"]).reset_index()
        grp = grp.sort_values(x)
        xv = grp[x].to_numpy(dtype=float)
        mv = grp["mean"].to_numpy(dtype=float)
        sem = np.nan_to_num(grp["sem"].to_numpy(dtype=float), nan=0.0)
        band = 1.96 * sem if err_mode == "ci95" else sem
        plot_kw = {"color": col, "linestyle": ls, "lw": 1.4, "label": str(hv) if hv is not None else None}
        if "marker" in st:
            plot_kw.update({"marker": st["marker"], "markevery": max(1, len(xv) // 9), "markersize": 2.8})
        ax.plot(xv, mv, **plot_kw)
        if np.any(band > 0):
            ax.fill_between(xv, mv - band, mv + band, color=col, alpha=0.20, lw=0)
    if show_legend and len(hues) > 1:
        ax.legend(frameon=False, fontsize=5.5, loc="best")


def _logistic_4p(x, alpha, beta, gamma, lam):
    z = np.clip((x - alpha) / np.maximum(beta, 1e-6), -40.0, 40.0)
    return gamma + (1.0 - gamma - lam) / (1.0 + np.exp(-z))


def _draw_psychometric(
    ax,
    df: pd.DataFrame,
    x: str,
    y: str,
    hue: str | None,
    spec: dict,
    *,
    registry: IdentityRegistry | None = None,
    show_legend: bool = True,
) -> None:
    hues = list(dict.fromkeys(df[hue].astype(str))) if hue and hue in df.columns else [None]
    guess = float(spec.get("guess_rate", 0.0))
    lapse = float(spec.get("lapse_rate", 0.02))

    for hv in hues:
        sub = df[df[hue].astype(str) == hv] if hv is not None else df
        st = _series_style(hv, registry)
        col = st["color"]
        ls = st["linestyle"]
        marker = st.get("marker", "o")
        grp = sub.groupby(x, as_index=False)[y].agg(["mean", "sem"]).reset_index().sort_values(x)
        xv = grp[x].to_numpy(dtype=float)
        yv = grp["mean"].to_numpy(dtype=float)
        sem = np.nan_to_num(grp["sem"].to_numpy(dtype=float), nan=0.0)
        ax.errorbar(
            xv,
            yv,
            yerr=sem,
            fmt=marker,
            color=col,
            markersize=3.8,
            lw=0.9,
            capsize=2.0,
            label=str(hv) if hv is not None else None,
            zorder=4,
        )
        # Fit 2-param logistic with fixed guess/lapse
        raw_x = sub[x].to_numpy(dtype=float)
        raw_y = sub[y].to_numpy(dtype=float)
        p0 = [float(np.median(raw_x)), max(float(np.std(raw_x)) * 0.5, 1e-3)]
        try:
            popt, _ = curve_fit(
                lambda xx, a, b: _logistic_4p(xx, a, b, guess, lapse),
                raw_x,
                raw_y,
                p0=p0,
                maxfev=5000,
            )
            xg = np.linspace(xv.min(), xv.max(), 160)
            yg = _logistic_4p(xg, popt[0], popt[1], guess, lapse)
            ax.plot(xg, yg, color=col, linestyle=ls, lw=1.45, zorder=3)
            pse_y = guess + 0.5 * (1.0 - guess - lapse)
            ax.axvline(popt[0], color=col, lw=0.8, ls=":", alpha=0.8)
            ax.axhline(pse_y, color="#94a3b8", lw=0.6, ls="--", zorder=1)
        except Exception:
            ax.plot(xv, yv, color=col, linestyle=ls, lw=1.2)
    ax.set_ylim(-0.04, 1.05)
    if show_legend and len(hues) > 1:
        ax.legend(frameon=False, fontsize=5.5, loc="best")


def _draw_roc(
    ax,
    df: pd.DataFrame,
    x: str,
    y: str,
    hue: str | None,
    *,
    registry: IdentityRegistry | None = None,
    show_legend: bool = True,
) -> None:
    from sklearn.metrics import auc, roc_curve

    hues = list(dict.fromkeys(df[hue].astype(str))) if hue and hue in df.columns else [None]
    ax.plot([0, 1], [0, 1], color="#94a3b8", lw=0.85, ls="--", zorder=1)
    for hv in hues:
        sub = df[df[hue].astype(str) == hv] if hv is not None else df
        st = _series_style(hv, registry)
        col = st["color"]
        ls = st["linestyle"]
        fpr, tpr, _ = roc_curve(sub[y].to_numpy(dtype=int), sub[x].to_numpy(dtype=float))
        roc_auc = auc(fpr, tpr)
        lbl = f"{hv} (AUC = {roc_auc:.3f})" if hv is not None else f"AUC = {roc_auc:.3f}"
        ax.plot(fpr, tpr, color=col, linestyle=ls, lw=1.5, label=lbl, zorder=3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    if show_legend:
        ax.legend(frameon=False, fontsize=5.5, loc="lower right")


def _draw_heatmap(fig, ax, df: pd.DataFrame, x: str, y: str, spec: dict) -> None:
    val_col = spec.get("value")
    if val_col and val_col in df.columns:
        mat_df = df.pivot_table(index=y, columns=x, values=val_col, aggfunc="mean")
    else:
        num = df.select_dtypes(include=[np.number])
        mat_df = num.corr()
    if spec.get("cluster") and mat_df.shape[0] >= 3 and mat_df.shape[1] >= 3:
        r_ord = leaves_list(linkage(np.nan_to_num(mat_df.to_numpy(dtype=float)), method="average"))
        c_ord = (
            r_ord
            if mat_df.shape[0] == mat_df.shape[1] and list(mat_df.index) == list(mat_df.columns)
            else leaves_list(linkage(np.nan_to_num(mat_df.to_numpy(dtype=float).T), method="average"))
        )
        mat_df = mat_df.iloc[r_ord, c_ord]

    arr = mat_df.to_numpy(dtype=float)
    vmax = float(np.nanmax(np.abs(arr))) if np.isfinite(arr).any() else 1.0
    cmap = spec.get("cmap", "RdBu_r")
    im = ax.imshow(arr, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(mat_df.columns)))
    ax.set_xticklabels([str(c) for c in mat_df.columns], rotation=35, ha="right", fontsize=5.2)
    ax.set_yticks(range(len(mat_df.index)))
    ax.set_yticklabels([str(r) for r in mat_df.index], fontsize=5.2)
    if spec.get("annot", True) and arr.size <= 100:
        for ri in range(arr.shape[0]):
            for ci in range(arr.shape[1]):
                v = arr[ri, ci]
                if np.isfinite(v):
                    txt_c = "white" if abs(v) > 0.6 * vmax else "#171b21"
                    ax.text(ci, ri, f"{v:.2f}", ha="center", va="center", fontsize=4.8, color=txt_c)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.ax.tick_params(labelsize=5.2)


def _draw_forest(
    ax,
    df: pd.DataFrame,
    x: str,
    y: str,
    spec: dict,
    *,
    registry: IdentityRegistry | None = None,
) -> None:
    lo_col = spec.get("ci_low", "ci_low")
    hi_col = spec.get("ci_high", "ci_high")
    df_s = df.reset_index(drop=True)
    ys = np.arange(len(df_s))
    xv = df_s[x].to_numpy(dtype=float)
    st = _series_style(None, registry)
    col = st["color"]
    ax.axvline(float(spec.get("null_value", 0.0)), color="#64748b", ls="--", lw=0.9, zorder=1)
    if lo_col in df_s.columns and hi_col in df_s.columns:
        xerr = np.vstack([xv - df_s[lo_col].to_numpy(dtype=float), df_s[hi_col].to_numpy(dtype=float) - xv])
        ax.errorbar(
            xv,
            ys,
            xerr=xerr,
            fmt="o",
            color=col,
            ecolor="#334155",
            elinewidth=1.0,
            capsize=2.5,
            markersize=4.2,
            zorder=3,
        )
    else:
        ax.scatter(xv, ys, color=col, s=18, zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels([str(v) for v in df_s[y]])
    ax.invert_yaxis()


def draw_grammar_panel(
    fig,
    slot,
    df: pd.DataFrame,
    spec: dict,
    *,
    registry: IdentityRegistry | None = None,
):
    """Draw a general Grammar-of-Graphics panel with optional facet_row/facet_col, IdentityRegistry, and overlays."""
    geom = spec.get("geom", "scatter")
    x = spec.get("x")
    y = spec.get("y")
    hue = spec.get("hue")
    f_row = spec.get("facet_row")
    f_col = spec.get("facet_col")

    reg = (
        registry
        if registry is not None
        else IdentityRegistry.for_preset(
            spec.get("preset", "brain-paper"),
            palette_name=spec.get("palette"),
        )
    )
    if hue and hue in df.columns:
        reg.register_series_batch(list(dict.fromkeys(df[hue].dropna().astype(str))))

    r_vals = list(dict.fromkeys(df[f_row].astype(str))) if f_row and f_row in df.columns else [None]
    c_vals = list(dict.fromkeys(df[f_col].astype(str))) if f_col and f_col in df.columns else [None]
    n_r, n_c = len(r_vals), len(c_vals)
    is_faceted = (n_r > 1) or (n_c > 1)
    facet_legends = spec.get("facet_legends", "shared" if is_faceted else "each")
    show_each_legend = facet_legends == "each"
    overlay_all_facets = bool(spec.get("overlay_all_facets", True))

    if n_r == 1 and n_c == 1:
        ax_grid = np.array([[fig.add_subplot(slot)]])
    else:
        sub_gs = slot.subgridspec(n_r, n_c, hspace=0.18, wspace=0.14)
        ax_grid = np.empty((n_r, n_c), dtype=object)
        for ri in range(n_r):
            for ci in range(n_c):
                sharex = ax_grid[0, ci] if ri > 0 else None
                sharey = ax_grid[ri, 0] if ci > 0 else None
                ax_grid[ri, ci] = fig.add_subplot(sub_gs[ri, ci], sharex=sharex, sharey=sharey)

    for ri, rv in enumerate(r_vals):
        for ci, cv in enumerate(c_vals):
            ax = ax_grid[ri, ci]
            sub = df
            if rv is not None:
                sub = sub[sub[f_row].astype(str) == rv]
            if cv is not None:
                sub = sub[sub[f_col].astype(str) == cv]

            if geom in ("raincloud", "violin", "box", "bar", "strip"):
                _draw_categorical(ax, sub, x, y, hue, geom, spec, registry=reg, show_legend=show_each_legend)
            elif geom == "scatter":
                _draw_scatter(ax, sub, x, y, hue, spec, registry=reg, show_legend=show_each_legend)
            elif geom in ("line", "timeseries"):
                _draw_timeseries(ax, sub, x, y, hue, spec, registry=reg, show_legend=show_each_legend)
            elif geom == "psychometric":
                _draw_psychometric(ax, sub, x, y, hue, spec, registry=reg, show_legend=show_each_legend)
            elif geom == "roc":
                _draw_roc(ax, sub, x, y, hue, registry=reg, show_legend=show_each_legend)
            elif geom == "heatmap":
                _draw_heatmap(fig, ax, sub, x, y, spec)
            elif geom == "forest":
                _draw_forest(ax, sub, x, y, spec, registry=reg)
            else:
                raise ValueError(f"Unsupported grammar geom {geom!r}")

            if is_faceted and overlay_all_facets:
                apply_panel_overlays(ax, spec, include_structural=True, include_annotations=False)

            if ri == 0 and cv is not None:
                ax.set_title(f"{f_col} = {cv}", fontsize=6.5, fontweight="bold")
            elif ri == 0 and ci == 0 and spec.get("title") and cv is None:
                ax.set_title(spec["title"], loc="left", fontweight="bold")
            if ci == n_c - 1 and rv is not None:
                ax.text(
                    1.03,
                    0.5,
                    f"{rv}",
                    transform=ax.transAxes,
                    rotation=-90,
                    va="center",
                    ha="left",
                    fontsize=6.2,
                    fontweight="bold",
                    color="#334155",
                )

            if ri == n_r - 1:
                ax.set_xlabel(spec.get("xlabel", x or ""))
            else:
                plt.setp(ax.get_xticklabels(), visible=False)
            if ci == 0:
                ax.set_ylabel(spec.get("ylabel", y or ""))
            else:
                plt.setp(ax.get_yticklabels(), visible=False)

    all_axes = ax_grid.ravel().tolist()
    if is_faceted and facet_legends == "shared":
        handles, labels = reg.collect_legend_handles(all_axes, remove_axis_legends=True)
        if handles:
            ax_grid[0, -1].legend(handles, labels, frameon=False, fontsize=5.5, loc=spec.get("legend_loc", "best"))

    anchor = ax_grid[0, 0]
    anchor._brainplot_facet_axes = all_axes
    anchor._brainplot_structural_overlays_applied = bool(is_faceted and overlay_all_facets)
    return anchor


def plot_grammar(spec: dict, base_dir: Path | None = None) -> dict:
    """Standalone CLI entry point for grammar_plot.py."""
    preset = spec.get("preset", "brain-paper")
    p_cfg = get_preset(preset)
    w_mm = float(spec.get("width_mm", p_cfg.get("double_col_mm", p_cfg["width_mm"])))
    h_mm = float(spec.get("height_mm", 95.0))
    data_path = Path(spec["data"])
    if base_dir and not data_path.is_absolute():
        data_path = (base_dir / data_path).resolve()

    df, prov = load_any_table(
        data_path,
        sheet=spec.get("sheet"),
        query=spec.get("query"),
        mapping=spec.get("mapping"),
    )
    out_stem = Path(spec["out"])
    if base_dir and not out_stem.is_absolute():
        out_stem = (base_dir / out_stem).resolve()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_stem.with_suffix(".png")
    svg_path = out_stem.with_suffix(".svg")
    reg = IdentityRegistry.for_preset(preset, palette_name=spec.get("palette"))

    with plt.rc_context(rc_params(preset)):
        fig = plt.figure(figsize=(w_mm * MM, h_mm * MM), dpi=p_cfg["dpi"], layout="constrained")
        gs = fig.add_gridspec(1, 1)
        ax0 = draw_grammar_panel(fig, gs[0, 0], df, spec, registry=reg)
        apply_panel_overlays(
            ax0,
            spec,
            include_structural=not getattr(ax0, "_brainplot_structural_overlays_applied", False),
            include_annotations=True,
        )
        fig.savefig(png_path, dpi=p_cfg["dpi"])
        fig.savefig(svg_path)
        qa = evaluate_figure(fig, spec=spec, preset_name=preset, png_path=png_path, svg_path=svg_path)
        plt.close(fig)

    rec = {"outputs": {"png": str(png_path), "svg": str(svg_path)}, "provenance": prov, "qa": qa, "spec": spec}
    Path(f"{out_stem}_run.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf8")
    return rec


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "plot":
        print("Usage: python grammar_plot.py plot <spec.json>", file=sys.stderr)
        raise SystemExit(2)
    sp = Path(sys.argv[2])
    out = plot_grammar(json.loads(sp.read_text(encoding="utf8")), base_dir=sp.parent)
    print(f"wrote {out['outputs']['png']} (QA: {out['qa']['overall']})")
