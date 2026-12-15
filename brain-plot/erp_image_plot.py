"""RT-sorted ERPimage module for brain-plot.

Supports:
  - unit="trials"   : single-subject or pooled trials sorted ascending by RT (fastest at bottom)
  - unit="deciles"  : within-subject RT deciles (D1..D10) equal-weight averaged across subjects
  - unit="subjects" : per-subject averages sorted ascending by subject median RT
  - bottom_erp=True : shared-x ROI ERP waveform below the heatmap (positive_up default, or negative_up)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

from brain_qa import evaluate_figure
from brain_style import MM, get_preset, rc_params
import safe_query


def load_erp_image_data(
    path: str | Path,
    channels: list[str] | None = None,
    rt_col: str = "rt_ms",
    sort_col: str | None = None,
    allow_nonpositive_sort: bool = False,
    subject_col: str = "subject_id",
    condition: str | None = None,
    query: str | None = None,
    rt_unit: str = "ms",
) -> dict:
    """Load (n_trials, n_times) ROI potential, times_ms, sort covariate (rt_ms or arbitrary sort_col), and optional subject_id."""
    active_col = sort_col or rt_col
    p = Path(path)
    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as z:
            raw = np.array(z["data"], dtype=float)
            times_ms = np.array(z["times_ms"], dtype=float)
            if active_col in z.files:
                rt_raw = np.array(z[active_col], dtype=float)
            elif "rt_ms" in z.files:
                rt_raw = np.array(z["rt_ms"], dtype=float)
            else:
                raise ValueError(f"{p}: .npz missing sort column {active_col!r}")
            ch_names = [str(c) for c in z["ch_names"]] if "ch_names" in z.files else None
            subj = np.array([str(s) for s in z[subject_col]]) if subject_col in z.files else None
        if raw.ndim == 3:
            if channels:
                if ch_names is None:
                    raise ValueError(f"{p}: channels={channels} requested but .npz has no 'ch_names'")
                missing = [c for c in channels if c not in ch_names]
                if missing:
                    raise ValueError(f"{p}: unknown channel(s) {missing}; available: {ch_names}")
                idx = [ch_names.index(c) for c in channels]
                mat = np.mean(raw[:, idx, :], axis=1)
            else:
                mat = np.mean(raw, axis=1)
        elif raw.ndim == 2:
            mat = raw
        else:
            raise ValueError(f"{p}: data must be 2D (trials, times) or 3D (trials, ch, times), got {raw.shape}")
    else:
        import mne

        epochs = mne.read_epochs(p, preload=True, verbose="error")
        if condition:
            epochs = epochs[condition]
        if query:
            if isinstance(query, str) and query in epochs.event_id:
                epochs = epochs[query]
            else:
                safe_query.validate_query(query)
                if epochs.metadata is None:
                    raise ValueError(f"{p}: query {query!r} requires epochs.metadata")
                mask = safe_query.eval_query_mask(epochs.metadata, query)
                if not mask.any():
                    raise ValueError(f"{p}: query {query!r} leaves 0 trials")
                epochs = epochs[mask.to_numpy(dtype=bool)]
        if epochs.metadata is None or active_col not in epochs.metadata.columns:
            raise ValueError(f"{p}: epochs.metadata missing sort/rt column {active_col!r}")
        if channels:
            missing = [c for c in channels if c not in epochs.ch_names]
            if missing:
                raise ValueError(f"{p}: unknown channel(s) {missing}; available: {epochs.ch_names}")
            picks = [epochs.ch_names.index(c) for c in channels]
        else:
            picks = mne.pick_types(epochs.info, eeg=True)
        mat = epochs.get_data()[:, picks, :].mean(axis=1) * 1e6  # V -> uV
        times_ms = epochs.times * 1000.0
        rt_raw = epochs.metadata[active_col].to_numpy(dtype=float)
        subj = epochs.metadata[subject_col].astype(str).to_numpy() if subject_col in epochs.metadata.columns else None

    if rt_unit == "s" and not sort_col:
        rt_raw = rt_raw * 1000.0
    n_raw = int(len(rt_raw))
    valid = np.isfinite(rt_raw) & np.all(np.isfinite(mat), axis=1)
    if not allow_nonpositive_sort:
        valid = valid & (rt_raw > 0.0)
    mat = mat[valid]
    rt_ms = rt_raw[valid]
    if subj is not None:
        subj = subj[valid]
    n_used = int(len(rt_ms))
    if n_used == 0:
        raise ValueError(f"{p}: 0 valid trials remain after filtering NaN/non-positive RT")
    return {
        "mat": mat,
        "times_ms": times_ms,
        "rt_ms": rt_ms,
        "subject_id": subj,
        "n_trials_raw": n_raw,
        "n_trials_used": n_used,
    }


def prepare_erp_image(
    data: dict,
    unit: str = "trials",
    smooth_sigma: float = 2.5,
    n_quantiles: int = 10,
    max_display_rows: int = 500,
    xlim_ms: list[float] | None = None,
) -> dict:
    """Sort by RT, smooth along trial/subject axis, and optionally bin to deciles or display rows."""
    mat = data["mat"]
    times_ms = data["times_ms"]
    rt_ms = data["rt_ms"]
    subj = data["subject_id"]

    if xlim_ms is not None and len(xlim_ms) == 2:
        t_mask = (times_ms >= float(xlim_ms[0])) & (times_ms <= float(xlim_ms[1]))
        times_ms = times_ms[t_mask]
        mat = mat[:, t_mask]

    if unit == "trials":
        order = np.argsort(rt_ms, kind="mergesort")
        mat_s = mat[order]
        rt_s = rt_ms[order]
        if smooth_sigma and smooth_sigma > 0:
            mat_s = gaussian_filter1d(mat_s, sigma=float(smooth_sigma), axis=0, mode="nearest")
        if max_display_rows and len(rt_s) > max_display_rows:
            edges = np.linspace(0, len(rt_s), max_display_rows + 1, dtype=int)
            mat_disp = np.vstack([mat_s[edges[i] : edges[i + 1]].mean(axis=0) for i in range(max_display_rows)])
            rt_disp = np.array([rt_s[edges[i] : edges[i + 1]].mean() for i in range(max_display_rows)])
        else:
            mat_disp, rt_disp = mat_s, rt_s
        y_labels = None
        n_subj = int(len(np.unique(subj))) if subj is not None else 1
    elif unit == "deciles":
        if subj is None:
            raise ValueError("unit='deciles' requires subject_id per trial")
        uniq_s = sorted(np.unique(subj))
        q_mats = np.full((len(uniq_s), n_quantiles, len(times_ms)), np.nan)
        q_rts = np.full((len(uniq_s), n_quantiles), np.nan)
        for si, sid in enumerate(uniq_s):
            m_s = subj == sid
            ord_s = np.argsort(rt_ms[m_s], kind="mergesort")
            s_mat = mat[m_s][ord_s]
            s_rt = rt_ms[m_s][ord_s]
            bins = np.array_split(np.arange(len(s_rt)), n_quantiles)
            for qi, b in enumerate(bins):
                if len(b):
                    q_mats[si, qi] = s_mat[b].mean(axis=0)
                    q_rts[si, qi] = s_rt[b].mean()
        mat_disp = np.nanmean(q_mats, axis=0)
        rt_disp = np.nanmean(q_rts, axis=0)
        y_labels = [f"D{i + 1}" for i in range(n_quantiles)]
        n_subj = len(uniq_s)
        # Also prepare raw trial order for optional fast/slow 20% ERP comparison
        order = np.argsort(rt_ms, kind="mergesort")
        mat_s, rt_s = mat[order], rt_ms[order]
    elif unit == "subjects":
        if subj is None:
            raise ValueError("unit='subjects' requires subject_id per trial")
        uniq_s = sorted(np.unique(subj))
        s_mats = np.vstack([mat[subj == sid].mean(axis=0) for sid in uniq_s])
        s_rts = np.array([float(np.median(rt_ms[subj == sid])) for sid in uniq_s])
        order = np.argsort(s_rts, kind="mergesort")
        mat_disp = s_mats[order]
        rt_disp = s_rts[order]
        if smooth_sigma and smooth_sigma > 0:
            mat_disp = gaussian_filter1d(mat_disp, sigma=float(smooth_sigma), axis=0, mode="nearest")
        mat_s, rt_s = mat_disp, rt_disp
        y_labels = None
        n_subj = len(uniq_s)
    else:
        raise ValueError(f"Unsupported erp_image unit {unit!r}; expected 'trials', 'deciles', or 'subjects'")

    # ERP waveforms (Grand mean + optional fast 20% / slow 20%)
    erp_all = mat.mean(axis=0)
    k20 = max(1, int(round(0.2 * len(rt_s))))
    erp_fast = mat_s[:k20].mean(axis=0)
    erp_slow = mat_s[-k20:].mean(axis=0)
    return {
        "mat_disp": mat_disp,
        "rt_disp": rt_disp,
        "times_ms": times_ms,
        "y_labels": y_labels,
        "erp_all": erp_all,
        "erp_fast": erp_fast,
        "erp_slow": erp_slow,
        "rt_median_ms": float(np.median(rt_ms)),
        "rt_fast20_ms": float(np.median(rt_s[:k20])),
        "rt_slow20_ms": float(np.median(rt_s[-k20:])),
        "n_trials_raw": data["n_trials_raw"],
        "n_trials_used": data["n_trials_used"],
        "n_subjects": n_subj,
        "unit": unit,
        "smooth_sigma": float(smooth_sigma) if unit != "deciles" else 0.0,
    }


def draw_erp_image_panel(
    fig,
    slot,
    prep: dict,
    bottom_erp: bool = True,
    erp_split: str = "all",
    polarity: str = "positive_up",
    show_rt_curve: bool = True,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "RdBu_r",
    title: str = "",
    show_colorbar: bool = True,
    show_xlabel: bool = True,
    show_ylabel: bool = True,
    hide_yticks: bool = False,
    xlabel: str | None = None,
    ylabel: str | None = None,
    y_ticks_mode: str = "auto",
    zero_line_halo: bool = False,
):
    """Draw RT-sorted ERPimage heatmap (top) with optional shared-x ERP waveform (bottom)."""
    mat = prep["mat_disp"]
    times = prep["times_ms"]
    rt_disp = prep["rt_disp"]

    if vmax is None or vmin is None:
        pct = 99.0 if prep["unit"] == "deciles" else 98.0
        min_v = 5.0 if prep["unit"] == "deciles" else 10.0
        v = max(float(np.percentile(np.abs(mat), pct)), min_v)
        vmin, vmax = -v, v

    if bottom_erp:
        sub = slot.subgridspec(2, 1, height_ratios=[2.1, 1.0], hspace=0.14)
        ax_img = fig.add_subplot(sub[0, 0])
        ax_erp = fig.add_subplot(sub[1, 0], sharex=ax_img)
    else:
        ax_img = fig.add_subplot(slot)
        ax_erp = None

    n_rows = mat.shape[0]
    im = ax_img.imshow(
        mat,
        aspect="auto",
        origin="lower",
        extent=[float(times[0]), float(times[-1]), -0.5, n_rows - 0.5],
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="bilinear",
    )
    if zero_line_halo:
        ax_img.axvline(0.0, color="#ffffff", lw=1.8, ls="-", alpha=0.85, zorder=2.8)
    ax_img.axvline(0.0, color="#171b21", lw=0.85, ls="--", zorder=3)
    if show_rt_curve:
        ys = np.arange(n_rows, dtype=float)
        if prep["unit"] == "deciles":
            ax_img.plot(rt_disp, ys, marker="o", color="#171b21", lw=1.25, markersize=3.0, zorder=4)
        else:
            ax_img.plot(rt_disp, ys, color="#171b21", lw=1.2, zorder=4)

    if hide_yticks:
        ax_img.set_yticks([])
    elif prep["y_labels"] is not None:
        ax_img.set_yticks(np.arange(n_rows))
        ax_img.set_yticklabels(prep["y_labels"], fontsize=5.5)
    elif y_ticks_mode == "endpoints" and n_rows >= 3:
        mid = n_rows // 2
        ax_img.set_yticks([0, mid, n_rows - 1])
        ax_img.set_yticklabels(["1 (fast)", f"{mid + 1}", f"{n_rows} (slow)"], fontsize=5.5)

    if show_ylabel:
        if ylabel is not None:
            ax_img.set_ylabel(ylabel)
        elif prep["y_labels"] is not None:
            ax_img.set_ylabel("RT decile (D1=fast)")
        else:
            ax_img.set_ylabel("Subjects (sorted)" if prep["unit"] == "subjects" else "Trials (fast → slow)")

    if show_colorbar:
        cbar = fig.colorbar(im, ax=ax_img, fraction=0.036, pad=0.03)
        cbar.set_label("µV (Red +, Blue −)", fontsize=5.8)
        cbar.ax.tick_params(labelsize=5.5)

    if title:
        ax_img.set_title(title, loc="left", fontweight="bold")

    x_lbl = xlabel if xlabel is not None else "Time relative to stimulus (ms)"
    if ax_erp is not None:
        plt.setp(ax_img.get_xticklabels(), visible=False)
        ax_erp.axhline(0.0, color="#9aa5b1", lw=0.5, zorder=1)
        ax_erp.axvline(0.0, color="#171b21", lw=0.8, ls="--", zorder=1)
        if show_rt_curve and prep["rt_median_ms"] > 0:
            ax_erp.axvline(prep["rt_median_ms"], color="#64748b", lw=0.75, ls=":", zorder=1)
        rt_lbl = f" (RT {prep['rt_median_ms']:.0f} ms)" if (show_rt_curve and prep["rt_median_ms"] > 0) else ""
        if erp_split == "extremes":
            ax_erp.plot(times, prep["erp_all"], color="#171b21", lw=1.25, label=f"All{rt_lbl}")
            ax_erp.plot(
                times,
                prep["erp_fast"],
                color="#2B5B84",
                lw=1.05,
                label=f"Fast 20% ({prep['rt_fast20_ms']:.0f} ms)" if show_rt_curve else "Low 20%",
            )
            ax_erp.plot(
                times,
                prep["erp_slow"],
                color="#C85A32",
                lw=1.05,
                label=f"Slow 20% ({prep['rt_slow20_ms']:.0f} ms)" if show_rt_curve else "High 20%",
            )
        else:
            ax_erp.plot(times, prep["erp_all"], color="#2B5B84", lw=1.25, label=f"Mean{rt_lbl}")
        if polarity == "negative_up":
            ax_erp.invert_yaxis()
        if show_xlabel:
            ax_erp.set_xlabel(x_lbl)
        else:
            plt.setp(ax_erp.get_xticklabels(), visible=False)
        if show_ylabel:
            ax_erp.set_ylabel("ERP (µV)")
        ax_erp.legend(frameon=False, loc="best", fontsize=5.5)
    else:
        if show_xlabel:
            ax_img.set_xlabel(x_lbl)
        else:
            plt.setp(ax_img.get_xticklabels(), visible=False)

    return ax_img


def plot_erp_image(spec: dict, base_dir: Path | None = None) -> dict:
    """Standalone CLI entry point for erp_image_plot.py."""
    preset = spec.get("preset", "brain-paper")
    p_cfg = get_preset(preset)
    w_mm = float(spec.get("width_mm", p_cfg["single_col_mm"]))
    h_mm = float(spec.get("height_mm", 95.0 if spec.get("bottom_erp", True) else 72.0))
    data_path = Path(spec["data"])
    if base_dir and not data_path.is_absolute():
        data_path = (base_dir / data_path).resolve()

    raw = load_erp_image_data(
        data_path,
        channels=spec.get("channels"),
        rt_col=spec.get("rt_col", "rt_ms"),
        sort_col=spec.get("sort_col"),
        allow_nonpositive_sort=bool(spec.get("allow_nonpositive_sort", False)),
        subject_col=spec.get("subject_col", "subject_id"),
        condition=spec.get("condition"),
        query=spec.get("query"),
        rt_unit=spec.get("rt_unit", "ms"),
    )
    prep = prepare_erp_image(
        raw,
        unit=spec.get("unit", "trials"),
        smooth_sigma=float(spec.get("smooth_sigma", 2.5)),
        n_quantiles=int(spec.get("n_quantiles", 10)),
        max_display_rows=int(spec.get("max_display_rows", 500)),
        xlim_ms=spec.get("xlim_ms"),
    )

    out_stem = Path(spec["out"])
    if base_dir and not out_stem.is_absolute():
        out_stem = (base_dir / out_stem).resolve()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_stem.with_suffix(".png")
    svg_path = out_stem.with_suffix(".svg")

    with plt.rc_context(rc_params(preset)):
        fig = plt.figure(figsize=(w_mm * MM, h_mm * MM), dpi=p_cfg["dpi"], layout="constrained")
        gs = fig.add_gridspec(1, 1)
        draw_erp_image_panel(
            fig,
            gs[0, 0],
            prep,
            bottom_erp=bool(spec.get("bottom_erp", True)),
            erp_split=spec.get("erp_split", "all"),
            polarity=spec.get("polarity", "positive_up"),
            show_rt_curve=bool(spec.get("show_rt_curve", True)),
            cmap=spec.get("cmap", "RdBu_r"),
            title=spec.get("title", ""),
            show_colorbar=bool(spec.get("show_colorbar", True)),
            show_xlabel=bool(spec.get("show_xlabel", True)),
            show_ylabel=bool(spec.get("show_ylabel", True)),
            hide_yticks=bool(spec.get("hide_yticks", False)),
            xlabel=spec.get("xlabel"),
            ylabel=spec.get("ylabel"),
            y_ticks_mode=spec.get("y_ticks_mode", "auto"),
            zero_line_halo=bool(spec.get("zero_line_halo", False)),
        )
        fig.savefig(png_path, dpi=p_cfg["dpi"])
        fig.savefig(svg_path)
        qa = evaluate_figure(fig, spec=spec, preset_name=preset, png_path=png_path, svg_path=svg_path)
        plt.close(fig)

    prov = {
        "source": str(data_path),
        "unit": prep["unit"],
        "n_trials_raw": prep["n_trials_raw"],
        "n_trials_used": prep["n_trials_used"],
        "n_subjects": prep["n_subjects"],
        "smooth_sigma": prep["smooth_sigma"],
    }
    rec = {"outputs": {"png": str(png_path), "svg": str(svg_path)}, "provenance": prov, "qa": qa, "spec": spec}
    Path(f"{out_stem}_run.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf8")
    return rec


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "plot":
        print("Usage: python erp_image_plot.py plot <spec.json>", file=sys.stderr)
        raise SystemExit(2)
    sp = Path(sys.argv[2])
    out = plot_erp_image(json.loads(sp.read_text(encoding="utf8")), base_dir=sp.parent)
    print(f"wrote {out['outputs']['png']} (QA: {out['qa']['overall']})")
