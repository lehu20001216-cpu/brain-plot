"""Behavioral-brain & statistical summary plotting module for brain-plot.

Supports:
  - paired : paired condition dot/line + mean ± 95% CI (or SEM)
  - scatter: behavioral-brain scatter + linear regression + 95% CI + r/p annotation
  - forest : effect size + 95% CI forest plot with zero line and p/FDR tags
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import numpy as np
from scipy import stats as sp_stats

from brainplot._readers.tabular import load_stats_table
from brainplot._preset_style import IdentityRegistry
from brainplot._spec.standalone import resolve_path, run_standalone_cli, run_standalone_plot


def format_p_value(pv: float) -> str | None:
    """Format finite p in [0, 1]; return None for NaN/Inf/out-of-range so invalid p never prints 'p < 0.001'."""
    if not np.isfinite(pv) or pv < 0.0 or pv > 1.0:
        return None
    return f"p = {pv:.3f}" if pv >= 0.001 else "p < 0.001"


def draw_paired_panel(
    ax,
    df,
    x_col: str,
    y_col: str,
    subject_col: str = "subject_id",
    group_col: str | None = None,
    registry: IdentityRegistry | None = None,
    title: str = "",
    ylabel: str = "",
):
    reg = registry or IdentityRegistry()
    groups = [None] if not group_col or group_col not in df.columns else list(dict.fromkeys(df[group_col].astype(str)))
    x_levels = list(dict.fromkeys(df[x_col].astype(str)))
    x_pos = np.arange(len(x_levels), dtype=float)
    width = 0.7 / max(len(groups), 1)

    for gi, grp in enumerate(groups):
        sub = df if grp is None else df[df[group_col].astype(str) == grp]
        col, _ = reg.color_for_series(str(grp or y_col))
        offset = (gi - (len(groups) - 1) / 2.0) * width
        if subject_col in sub.columns:
            piv = sub.pivot_table(index=subject_col, columns=x_col, values=y_col, aggfunc="mean")
            piv = piv.reindex(columns=x_levels)
            # Use subject-level aggregated values for points and CI to prevent trial-level pseudoreplication
            sub_agg = piv.reset_index().melt(id_vars=subject_col, var_name=x_col, value_name=y_col).dropna()
            arr = piv.to_numpy(dtype=float)
            for row in arr:
                valid = np.isfinite(row)
                if valid.sum() >= 2:
                    ax.plot(x_pos[valid] + offset, row[valid], color=col, alpha=0.22, lw=0.65, zorder=1)
        else:
            sub_agg = sub
        means, cis = [], []
        for xi, lvl in enumerate(x_levels):
            vals = sub_agg.loc[sub_agg[x_col].astype(str) == lvl, y_col].dropna().to_numpy(dtype=float)
            jitter = np.linspace(-0.06, 0.06, len(vals)) if len(vals) > 1 else np.zeros(len(vals))
            ax.scatter(
                np.full(len(vals), x_pos[xi] + offset) + jitter,
                vals,
                color=col,
                s=12,
                alpha=0.55,
                edgecolors="none",
                zorder=2,
            )
            m = float(np.mean(vals)) if len(vals) else np.nan
            se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
            ci = float(sp_stats.t.ppf(0.975, max(len(vals) - 1, 1)) * se) if len(vals) > 1 else 0.0
            means.append(m)
            cis.append(ci)
        ax.errorbar(
            x_pos + offset,
            means,
            yerr=cis,
            fmt="o-",
            color=col,
            markersize=4.5,
            lw=1.3,
            capsize=2.5,
            label=str(grp) if grp is not None else None,
            zorder=4,
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_levels)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", fontweight="bold")
    if len(groups) > 1:
        ax.legend(frameon=False)


def draw_scatter_panel(
    ax,
    df,
    x_col: str,
    y_col: str,
    group_col: str | None = None,
    registry: IdentityRegistry | None = None,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
):
    reg = registry or IdentityRegistry()
    groups = [None] if not group_col or group_col not in df.columns else list(dict.fromkeys(df[group_col].astype(str)))
    for grp in groups:
        sub = df if grp is None else df[df[group_col].astype(str) == grp]
        x = sub[x_col].to_numpy(dtype=float)
        y = sub[y_col].to_numpy(dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        col, _ = reg.color_for_series(str(grp or f"{x_col}_vs_{y_col}"))
        ax.scatter(
            x,
            y,
            color=col,
            s=16,
            alpha=0.75,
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
            n = len(x)
            s_err = np.sqrt(np.sum((y - (res.intercept + res.slope * x)) ** 2) / max(n - 2, 1))
            t_val = sp_stats.t.ppf(0.975, max(n - 2, 1))
            ci = t_val * s_err * np.sqrt(1.0 / n + (xs - x.mean()) ** 2 / max(np.sum((x - x.mean()) ** 2), 1e-12))
            ax.fill_between(xs, ys - ci, ys + ci, color=col, alpha=0.14, lw=0, zorder=2)
            p_txt = format_p_value(float(res.pvalue))
            if len(groups) == 1 and np.isfinite(res.rvalue) and p_txt is not None:
                ax.text(
                    0.04,
                    0.94,
                    f"r = {res.rvalue:.2f}, {p_txt} (n={n})",
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    fontsize=6,
                )
        elif len(groups) == 1:
            ax.text(
                0.04,
                0.94,
                f"inestimable (zero variance, n={len(x)})",
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=5.5,
                color="#64748b",
            )

    ax.set_xlabel(xlabel or x_col)
    ax.set_ylabel(ylabel or y_col)
    if title:
        ax.set_title(title, loc="left", fontweight="bold")
    if len(groups) > 1:
        ax.legend(frameon=False)


def draw_forest_panel(
    ax,
    df,
    label_col: str = "label",
    est_col: str = "estimate",
    lo_col: str = "ci_low",
    hi_col: str = "ci_high",
    p_col: str = "p_value",
    registry: IdentityRegistry | None = None,
    title: str = "",
    xlabel: str = "Effect size (95% CI)",
):
    reg = registry or IdentityRegistry()
    y = np.arange(len(df), dtype=float)[::-1]
    est = df[est_col].to_numpy(dtype=float)
    lo = df[lo_col].to_numpy(dtype=float)
    hi = df[hi_col].to_numpy(dtype=float)
    col, _ = reg.color_for_series("forest_primary")
    ax.axvline(0.0, color="#666666", lw=0.7, ls="--", zorder=1)
    ax.errorbar(est, y, xerr=[est - lo, hi - est], fmt="s", color=col, markersize=4.0, lw=1.1, capsize=2.5, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(df[label_col].astype(str).tolist())
    if p_col in df.columns:
        xlim = ax.get_xlim()
        span = xlim[1] - xlim[0]
        ax.set_xlim(xlim[0], xlim[1] + 0.25 * span)
        for yi, pv in zip(y, df[p_col].to_numpy(dtype=float)):
            txt = format_p_value(float(pv))
            if txt is not None:
                ax.text(
                    xlim[1] + 0.03 * span,
                    yi,
                    txt.replace(" ", ""),
                    va="center",
                    ha="left",
                    fontsize=5.5,
                    color="#333333",
                )
    ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title, loc="left", fontweight="bold")


def plot_stats(spec: dict, base_dir: Path | None = None) -> dict:
    """Standalone CLI entry point for stats_plot.py."""
    data_path = resolve_path(spec["data"], base_dir=base_dir)
    assert data_path is not None
    df = load_stats_table(data_path)
    kind = spec["kind"]

    def _render(fig, slot, preset, _p_cfg):
        ax = fig.add_subplot(slot)
        reg = IdentityRegistry.for_preset(preset, palette_name=spec.get("palette"))
        if kind == "paired":
            draw_paired_panel(
                ax,
                df,
                spec["x"],
                spec["y"],
                spec.get("subject_col", "subject_id"),
                spec.get("group_col"),
                registry=reg,
                title=spec.get("title", ""),
                ylabel=spec.get("ylabel", spec["y"]),
            )
        elif kind == "scatter":
            draw_scatter_panel(
                ax,
                df,
                spec["x"],
                spec["y"],
                spec.get("group_col"),
                registry=reg,
                title=spec.get("title", ""),
                xlabel=spec.get("xlabel", spec["x"]),
                ylabel=spec.get("ylabel", spec["y"]),
            )
        elif kind == "forest":
            draw_forest_panel(
                ax,
                df,
                spec.get("label_col", "label"),
                spec.get("est_col", "estimate"),
                spec.get("lo_col", "ci_low"),
                spec.get("hi_col", "ci_high"),
                spec.get("p_col", "p_value"),
                registry=reg,
                title=spec.get("title", ""),
                xlabel=spec.get("xlabel", "Effect size (95% CI)"),
            )
        else:
            raise ValueError(f"Unsupported stats kind {kind!r}; expected 'paired', 'scatter', or 'forest'")
        return {"source": str(data_path), "kind": kind, "n_rows": len(df)}

    return run_standalone_plot(
        spec,
        base_dir=base_dir,
        default_width_key="single_col_mm",
        default_height_mm=75.0,
        layout="constrained",
        render_fn=_render,
    )


if __name__ == "__main__":
    raise SystemExit(run_standalone_cli("stats_plot.py", plot_stats))
