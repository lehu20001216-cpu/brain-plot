"""Unified CLI and declarative multi-panel Figure Contract (v2.0) compositor for brain-plot.

brainplot inspect  <data_path>
brainplot validate <figure_spec.json>
brainplot plot     <figure_spec.json>
"""

from __future__ import annotations

import json
import math
import re
import shutil
import sys
from pathlib import Path


import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

from brainplot._readers.tabular import (
    aggregate_behavior_table,
    load_any_table,
    load_connectivity,
    load_continuous_timeseries,
    load_erp_table,
    load_stats_table,
    load_subject_wide_table,
    load_tfr_precomputed,
)
from brainplot._spec.behavior import (
    draw_bar_panel,
    draw_boxplot_panel,
    draw_corr_heatmap_panel,
    draw_corr_panel,
    draw_density_panel,
    draw_line_panel,
    draw_raincloud_panel,
)
from brainplot._qa import auto_repair_layout, evaluate_figure
from brainplot._preset_style import IdentityRegistry, MM, PRESETS, get_preset, panel_label, quiet_grid, rc_params
from brainplot._spec.conn import draw_circle_panel, draw_matrix_panel
from brainplot import _export as export_utils
from brainplot._spec.grammar import apply_panel_overlays, draw_grammar_panel
from brainplot._spec.mvpa import _load_mvpa_input
from brainplot._spec.neuro_map import draw_neuro_map_panel, resolve_neuro_coordinate_space
from brainplot._provenance import format_coordinate_space_line, normalize_coordinate_space
from brainplot._spec.psd import _load_psd_input
from brainplot._safe_query import validate_query
from brainplot._spec.stats import draw_forest_panel, draw_paired_panel, draw_scatter_panel


from brainplot._render.decoding import plot_mvpa_generalization, plot_mvpa_timecourse
from brainplot._render.microstate import draw_butterfly, draw_gfp
from brainplot._render.spectral import DEFAULT_PSD_BANDS, draw_tfr_mesh, plot_psd, plot_psd_topomap
from brainplot._render.waveform import draw_waveform_trace


REQUIRED_TOP = {"panels"}


PANEL_REQUIRED_KEYS: dict[str, set[str]] = {
    "erp_table": set(),
    "erp_image": set(),
    "tfr": set(),
    "microstate_3in1": set(),
    "stats_paired": {"x", "y"},
    "stats_scatter": {"x", "y"},
    "stats_forest": set(),
    "behavior_raincloud": {"x", "y"},
    "behavior_box": {"x", "y"},
    "behavior_bar": {"x", "y"},
    "behavior_line": {"x", "y"},
    "behavior_density": {"x", "group_col"},
    "behavior_corr": {"x", "y"},
    "behavior_heatmap": {"row_cols"},
    "conn_matrix": set(),
    "conn_circle": set(),
    "grammar": set(),
    "psychometric": {"x", "y"},
    "roc": {"x", "y"},
    "timeseries": set(),
    "brain_slice": set(),
    "brain_glass": set(),
    "brain_surface": set(),
    "brain_connectome": set(),
    "psd_spectrum": set(),
    "psd_band_topomaps": set(),
    "mvpa_timecourse": set(),
    "mvpa_generalization": set(),
}


def _validate_geometry(spec: dict, panels: list) -> list[str]:
    """Catch overlaps, missing cells and invalid dimensions before loading data."""
    errors = []
    for key in ("width_mm", "height_mm"):
        if key in spec:
            n = spec[key]
            if type(n) not in (int, float) or not 0 < n <= 2000 or not math.isfinite(n):
                errors.append(f"{key} must be a positive finite number no greater than 2000 mm")
    layout = spec.get("layout", {})
    if not isinstance(layout, dict):
        return errors + ["layout must be an object"]
    cols = layout.get("cols", min(2, len(panels)))
    rows = layout.get("rows", math.ceil(len(panels) / cols) if type(cols) is int and cols > 0 else None)
    if any(type(n) is not int or n < 1 for n in (rows, cols)):
        return errors + ["layout.rows and layout.cols must be positive integers"]
    if rows * cols > 10_000:
        return errors + ["layout must have no more than 10,000 grid cells"]
    used: dict[tuple[int, int], int] = {}
    for idx, panel in enumerate(panels):
        if not isinstance(panel, dict):
            continue
        r = panel.get("row", idx // cols)
        c = panel.get("col", idx % cols)
        rs = panel.get("rowspan", 1)
        cs = panel.get("colspan", 1)
        if any(type(n) is not int for n in (r, c, rs, cs)) or min(r, c) < 0 or min(rs, cs) < 1:
            errors.append(f"Panel {idx} needs nonnegative integer row/col and positive integer spans")
            continue
        if r + rs > rows or c + cs > cols:
            errors.append(f"Panel {idx} extends beyond the declared layout")
            continue
        cells = [(i, j) for i in range(r, r + rs) for j in range(c, c + cs)]
        conflict = sorted({used[cell] for cell in cells if cell in used})
        if conflict:
            errors.append(f"Panel {idx} overlaps panel(s) {conflict}")
        used.update({cell: idx for cell in cells})
        for share_key in ("sharex_with", "sharey_with"):
            ref = panel.get(share_key)
            if ref is not None and (type(ref) is not int or not 0 <= ref < idx):
                errors.append(f"Panel {idx} {share_key} must point to an earlier panel index")
    return errors


def _safe_figure_name(value) -> bool:
    return (
        isinstance(value, str) and bool(re.fullmatch(r"[\w][\w .-]{0,119}", value)) and not value.endswith((" ", "."))
    )


def validate_contract(spec: dict, base_dir: Path | None = None) -> list[str]:
    """Validate Figure Contract v2.0 and return list of errors (empty if valid)."""
    errs = []
    if not isinstance(spec, dict):
        return ["Spec root must be a JSON object"]
    missing = REQUIRED_TOP - set(spec)
    if missing:
        errs.append(f"Missing required top-level keys: {sorted(missing)}")
    preset = spec.get("preset", "brain-paper")
    try:
        get_preset(preset)
    except ValueError as exc:
        errs.append(str(exc))
    if "formats" in spec and spec["formats"] is not None:
        try:
            export_utils.validate_formats(spec["formats"])
        except ValueError as exc:
            errs.append(str(exc))
    panels = spec.get("panels")
    if not isinstance(panels, list) or not panels:
        errs.append("'panels' must be a non-empty list")
        return errs
    errs.extend(_validate_geometry(spec, panels))
    if not _safe_figure_name(spec.get("name", "figure")):
        errs.append("name must be a plain filename stem (no paths or glob characters)")
    for qkey in ("query", "filter_query"):
        if qkey in spec and spec[qkey] is not None:
            if not isinstance(spec[qkey], str):
                errs.append(f"Top-level {qkey} must be a string")
            elif spec[qkey]:
                try:
                    validate_query(spec[qkey])
                except ValueError as exc:
                    errs.append(f"Top-level {qkey} is invalid: {exc}")
    datasets = spec.get("datasets", {})
    if not isinstance(datasets, dict) or any(not isinstance(d, dict) for d in datasets.values()):
        errs.append("datasets must be an object of dataset objects")
        return errs
    for idx, p in enumerate(panels):
        if not isinstance(p, dict) or "type" not in p:
            errs.append(f"Panel {idx} must be an object with 'type'")
            continue
        ptype = p["type"]
        if not isinstance(ptype, str) or ptype not in PANEL_REQUIRED_KEYS:
            errs.append(f"Panel {idx} has unsupported type {ptype!r}; supported: {sorted(PANEL_REQUIRED_KEYS)}")
            continue
        req_k = PANEL_REQUIRED_KEYS[ptype]
        miss_k = req_k - set(p)
        if miss_k:
            errs.append(f"Panel {idx} ({ptype}) missing required keys: {sorted(miss_k)}")
        ds_id = p.get("dataset")
        if ds_id is not None and not isinstance(ds_id, str):
            errs.append(f"Panel {idx} dataset must be a string")
            continue
        if ds_id and ds_id not in datasets and "data" not in p:
            errs.append(f"Panel {idx} references unknown dataset {ds_id!r}")
        src = p.get("data") or (datasets.get(ds_id, {}).get("path") if ds_id else None)
        if not src:
            errs.append(f"Panel {idx} ({ptype}) has no 'data' or valid 'dataset'")
        elif not isinstance(src, str):
            errs.append(f"Panel {idx} data path must be a string")
        elif base_dir is not None:
            sp = Path(src)
            if not sp.is_absolute():
                sp = (base_dir / sp).resolve()
            if not sp.exists():
                errs.append(f"Panel {idx} data path not found: {sp}")
        for qkey in ("query", "filter_query"):
            if qkey in p and p[qkey] is not None:
                if not isinstance(p[qkey], str):
                    errs.append(f"Panel {idx} {qkey} must be a string")
                elif p[qkey]:
                    try:
                        validate_query(p[qkey])
                    except ValueError as exc:
                        errs.append(f"Panel {idx} invalid {qkey}: {exc}")
    return errs


def _resolve_path(raw: str, base_dir: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base_dir / p).resolve()


def _next_versioned_stem(out_dir: Path, stem: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not _safe_figure_name(stem):
        raise ValueError("name must be a plain filename stem (no paths or glob characters)")
    active = sorted(out_dir.glob(f"{stem}_v*"))
    hist = out_dir / "_history"
    past = list(hist.glob(f"{stem}_v*")) if hist.is_dir() else []
    pattern = re.compile(re.escape(stem) + r"_v(\d+)(?:[._].*)?$")
    accessible = [f for f in (*active, *past) if f.is_file() and pattern.fullmatch(f.name)]
    ver = max((int(pattern.fullmatch(f.name)[1]) for f in accessible), default=0) + 1
    for old in active:
        if old in accessible:
            hist.mkdir(exist_ok=True)
            dest = hist / old.name
            if not dest.exists():
                shutil.move(str(old), str(dest))
    return out_dir / f"{stem}_v{ver:02d}"


def _draw_erp_table_panel(ax, p: dict, ds_path: Path, reg: IdentityRegistry, *, default_polarity: str = "positive_up"):
    tbl = load_erp_table(
        ds_path,
        group_col=p.get("group_col", "group"),
        condition_col=p.get("condition_col", "condition"),
        subject_col=p.get("subject_col", "subject_id"),
        time_col=p.get("time_col", "time_ms"),
        channel_col=p.get("channel_col", "channel"),
        value_col=p.get("value_col", "value"),
    )
    times = tbl["times_ms"]
    ch = p.get("channel", tbl["channels"][0])
    groups = p.get("groups", tbl["groups"])
    conds = p.get("conditions", tbl["conditions"])
    for key, values in (("groups", groups), ("conditions", conds)):
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError(f"ERP selection: {key} must be a non-empty list of unique names")
    for grp in groups:
        for cond in conds:
            arr = tbl["series"].get((grp, cond, ch))
            if arr is None or arr.size == 0:
                raise ValueError(f"ERP selection missing: group={grp}, condition={cond}, channel={ch}")
            sid = f"{grp}_{cond}" if len(groups) > 1 and len(conds) > 1 else (cond if len(conds) > 1 else grp)
            encoding = reg.series_encoding(sid) if reg.redundant_series else None
            if encoding:
                style = {**encoding, "markevery": max(1, len(times) // 9), "markersize": 2.8}
            else:
                col, ls = reg.color_for_series(sid)
                style = {"color": col, "linestyle": ls, "linewidth": 1.1}
            col = style["color"]
            if not np.isfinite(arr).all():
                raise ValueError(
                    f"incomplete ERP table: group={grp}, condition={cond}, channel={ch}; "
                    "every subject needs all time samples"
                )
            mean = arr.mean(axis=0)
            band = None
            if arr.shape[0] > 1 and p.get("error", "sem") == "sem":
                sem = arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0])
                band = (mean - sem, mean + sem)
            draw_waveform_trace(
                ax,
                times,
                mean,
                line_kw={"label": sid, **style},
                band=band,
                fill_kw={"color": col, "alpha": 0.18, "lw": 0},
                band_first=False,
            )
    for win in p.get("windows", []):
        ax.axvspan(float(win["tmin_ms"]), float(win["tmax_ms"]), color="#d0d7de", alpha=0.35, zorder=0)
    ax.axvline(0.0, color="#555555", lw=0.6, ls=":")
    ax.axhline(0.0, color="#555555", lw=0.5)
    if p.get("polarity", default_polarity) == "negative_up":
        ax.invert_yaxis()
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(p.get("ylabel", "Amplitude (µV)"))
    if p.get("title"):
        ax.set_title(p["title"], loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="best")


def _draw_tfr_panel(ax, p: dict, ds_path: Path, reg: IdentityRegistry):
    tfr = load_tfr_precomputed(ds_path)
    if p.get("channels"):
        missing = [c for c in p["channels"] if c not in tfr["ch_names"]]
        if missing:
            raise ValueError(f"Unknown TFR channel(s) {missing}; available: {tfr['ch_names']}")
        idx = [tfr["ch_names"].index(c) for c in p["channels"]]
    else:
        idx = [0]
    mat = np.nanmean(tfr["data"][idx], axis=0)
    times = tfr["times_ms"]
    freqs = tfr["freqs"]
    cmap = p.get("cmap", "RdBu_r" if tfr["measure"] == "power" else "Reds")
    mx = float(np.nanmax(np.abs(mat))) or 1.0
    vmin, vmax = (-mx, mx) if tfr["measure"] == "power" else (0.0, mx)
    if p.get("scale_group") and p["scale_group"] in reg.scale_groups:
        sg = reg.scale_groups[p["scale_group"]]
        vmin, vmax, cmap = sg["vmin"], sg["vmax"], sg["cmap"]
    im = draw_tfr_mesh(ax, times, freqs, mat, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
    ax.axvline(0.0, color="#171b21", lw=0.6, ls=":")
    for w in p.get("windows", []):
        from matplotlib.patches import Rectangle

        rect = Rectangle(
            (w["tmin_ms"], w["fmin"]),
            w["tmax_ms"] - w["tmin_ms"],
            w["fmax"] - w["fmin"],
            fill=False,
            edgecolor="#171b21",
            lw=0.9,
            ls="--",
        )
        ax.add_patch(rect)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Frequency (Hz)")
    if p.get("title"):
        ax.set_title(p["title"], loc="left", fontweight="bold")
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(tfr["label"], fontsize=6)
    cbar.ax.tick_params(labelsize=5.5)


def _draw_microstate_3in1_panel(fig, gs_slot, p: dict, ds_path: Path, reg: IdentityRegistry):
    """3-in-1 microstate panel: template topomaps + butterfly + GFP colored by winning template."""
    sub = gs_slot.subgridspec(3, 1, height_ratios=[1.1, 1.3, 1.2], hspace=0.22)
    ax_topo = fig.add_subplot(sub[0, 0])
    ax_bf = fig.add_subplot(sub[1, 0])
    ax_gfp = fig.add_subplot(sub[2, 0], sharex=ax_bf)

    with np.load(ds_path, allow_pickle=False) as z:
        centers = np.array(z["centers"], dtype=float)
        if "times_ms" not in z.files:
            raise ValueError(f"{ds_path}: supply times_ms for microstate_3in1")
        times_ms = np.array(z["times_ms"], dtype=float)
        evoked = np.array(z["evoked"], dtype=float) if "evoked" in z.files else None
    if times_ms.ndim != 1 or times_ms.size < 2 or not np.isfinite(times_ms).all() or np.any(np.diff(times_ms) <= 0):
        raise ValueError("times_ms must be finite and strictly increasing")
    if (
        centers.ndim != 2
        or not centers.size
        or not np.isfinite(centers).all()
        or (evoked is not None and (evoked.shape != (centers.shape[1], times_ms.size) or not np.isfinite(evoked).all()))
    ):
        raise ValueError("Expected finite centers and evoked with matching channels and times_ms")
    k_states = centers.shape[0]
    state_names = p.get("state_labels") or [f"MS{i + 1}" for i in range(k_states)]

    if len(state_names) != k_states:
        raise ValueError("state_labels must match centers")
    from brainplot._render.microstate import fill_state

    # Top strip: schematic state badges (or actual topomap if MNE info provided; works even without montage)
    ax_topo.axis("off")
    for si in range(k_states):
        col = reg.color_for_state(state_names[si])
        x0 = (si + 0.5) / k_states
        ax_topo.scatter(
            [x0], [0.55], s=180, color=col, edgecolors="#171b21", linewidths=0.7, transform=ax_topo.transAxes
        )
        ax_topo.text(
            x0,
            0.12,
            state_names[si],
            ha="center",
            va="center",
            fontsize=6,
            fontweight="bold",
            transform=ax_topo.transAxes,
        )
    if p.get("title"):
        ax_topo.set_title(p["title"], loc="left", fontweight="bold")

    if evoked is None:
        raise ValueError(
            f"{ds_path}: microstate_3in1 requires real 'evoked' waveform data (never synthesizes fake EEG); "
            "include 'evoked' and 'times_ms' in the .npz"
        )

    for ch_row in evoked:
        draw_butterfly(ax_bf, times_ms, ch_row[None, :], color="#4a5568", lw=0.45, alpha=0.6)
    ax_bf.axvline(0.0, color="#171b21", lw=0.6, ls=":")
    ax_bf.set_ylabel("µV")
    plt.setp(ax_bf.get_xticklabels(), visible=False)

    gfp = np.std(evoked, axis=0)
    # Assign each timepoint to best-matching center via centered Pearson spatial correlation
    ev_c = evoked - evoked.mean(axis=0, keepdims=True)
    c_c = centers - centers.mean(axis=1, keepdims=True)
    ev_n = ev_c / (np.linalg.norm(ev_c, axis=0, keepdims=True) + 1e-12)
    c_n = c_c / (np.linalg.norm(c_c, axis=1, keepdims=True) + 1e-12)
    winners = np.argmax(np.abs(c_n @ ev_n), axis=0)
    draw_gfp(ax_gfp, times_ms, gfp, color="#171b21", lw=0.8)
    for si in range(k_states):
        col = reg.color_for_state(state_names[si])
        mask = winners == si
        fill_state(ax_gfp, times_ms, gfp, mask, color=col, alpha=0.72, lw=0, label=state_names[si])
    ax_gfp.axvline(0.0, color="#171b21", lw=0.6, ls=":")
    ax_gfp.set_xlabel("Time (ms)")
    ax_gfp.set_ylabel("GFP (µV)")
    ax_gfp._brainplot_inline_legend_labels = tuple(state_names)
    return ax_topo


def compose_figure(spec: dict, base_dir: Path) -> dict:
    """Render a multi-panel Figure Contract v2.0 spec with auto-repair QA and structured outputs."""
    preset = spec.get("preset", "brain-paper")
    p_cfg = get_preset(preset)
    from brainplot._style import active_style_context, resolve_active_style, style_rc_overrides

    active_style = resolve_active_style(
        preset,
        palette=spec.get("palette"),
        tone=spec.get("tone"),
        panel_label_case=spec.get("panel_label_case"),
        polarity=spec.get("polarity"),
        accessible=spec.get("accessible"),
    )
    use_tone_ov = active_style.tone != p_cfg.get("tone", "cool")
    rc_use = {**rc_params(preset), **(style_rc_overrides(active_style) if use_tone_ov else {})}
    w_mm = float(spec.get("width_mm", p_cfg["width_mm"]))
    h_mm = float(spec.get("height_mm", 130.0))
    panels = spec["panels"]
    layout = spec.get("layout", {})
    n_panels = len(panels)
    cols = int(layout.get("cols", min(2, n_panels)))
    rows = int(layout.get("rows", int(np.ceil(n_panels / cols))))
    datasets = spec.get("datasets", {})
    palette_override = spec.get("palette") or active_style_context().get("palette")
    if palette_override is None and active_style.accessible:
        preset_pal = p_cfg.get("palette", "okabe_ito_print")
        if preset_pal not in {"okabe_ito_print", "okabe_ito", "colorblind", "contrast", "tol_bright", "tol_muted"}:
            palette_override = "okabe_ito_print"
    reg = IdentityRegistry.for_preset(preset, palette_name=palette_override)
    if active_style.redundant:
        reg.redundant_series = True
    panel_provenance: list[dict] = []

    # Pre-register shared TFR & erp_image scale_groups across all panels before drawing any panel
    erp_img_cache: dict[int, dict] = {}
    for idx_p, p in enumerate(panels):
        if p.get("type") == "tfr" and p.get("scale_group"):
            ds_id = p.get("dataset")
            ds_path = _resolve_path(p.get("data") or datasets[ds_id]["path"], base_dir)
            tfr = load_tfr_precomputed(ds_path)
            if p.get("channels"):
                missing = [c for c in p["channels"] if c not in tfr["ch_names"]]
                if missing:
                    raise ValueError(f"Unknown TFR channel(s) {missing}; available: {tfr['ch_names']}")
                idx = [tfr["ch_names"].index(c) for c in p["channels"]]
            else:
                idx = [0]
            mat = np.nanmean(tfr["data"][idx], axis=0)
            mx = float(np.nanmax(np.abs(mat))) or 1.0
            cmap = p.get("cmap", "RdBu_r" if tfr["measure"] == "power" else "Reds")
            vmin, vmax = (-mx, mx) if tfr["measure"] == "power" else (0.0, mx)
            reg.register_scale_values(p["scale_group"], vmin, vmax, cmap=cmap, symmetric=(tfr["measure"] == "power"))
        elif p.get("type") == "erp_image":
            from brainplot._spec.erp_image import load_erp_image_data, prepare_erp_image

            ds_id = p.get("dataset")
            ds_path = _resolve_path(p.get("data") or datasets[ds_id]["path"], base_dir)
            raw_ei = load_erp_image_data(
                ds_path,
                channels=p.get("channels"),
                rt_col=p.get("rt_col", "rt_ms"),
                sort_col=p.get("sort_col"),
                allow_nonpositive_sort=bool(p.get("allow_nonpositive_sort", False)),
                subject_col=p.get("subject_col", "subject_id"),
                condition=p.get("condition"),
                query=p.get("query"),
                rt_unit=p.get("rt_unit", "ms"),
            )
            prep_ei = prepare_erp_image(
                raw_ei,
                unit=p.get("unit", "trials"),
                smooth_sigma=float(p.get("smooth_sigma", 2.5)),
                n_quantiles=int(p.get("n_quantiles", 10)),
                max_display_rows=int(p.get("max_display_rows", 500)),
                xlim_ms=p.get("xlim_ms"),
            )
            erp_img_cache[idx_p] = prep_ei
            if p.get("scale_group"):
                pct = 99.0 if prep_ei["unit"] == "deciles" else 98.0
                min_v = 5.0 if prep_ei["unit"] == "deciles" else 10.0
                v = max(float(np.percentile(np.abs(prep_ei["mat_disp"]), pct)), min_v)
                reg.register_scale_values(p["scale_group"], -v, v, cmap=p.get("cmap", "RdBu_r"), symmetric=True)

    canvas_pt = h_mm * MM * 72
    title_size = p_cfg["title_size"] + 1.5
    title_lines = len(str(spec["title"]).splitlines()) if spec.get("title") else 0
    subtitle_lines = len(str(spec["subtitle"]).splitlines()) if spec.get("subtitle") else 0
    title_room = (1.45 * title_size * title_lines + 3.0) if title_lines else 0.0
    subtitle_y = 0.985 - title_room / canvas_pt
    header_bottom = subtitle_y - (1.4 * p_cfg["font_size"] * subtitle_lines + 7.0) / canvas_pt
    if (title_lines or subtitle_lines) and header_bottom < 0.5:
        raise ValueError("Figure is too short for the title and subtitle; increase height_mm")

    def _render(overrides: dict):
        panel_provenance.clear()
        with plt.rc_context(rc_use):
            fig = plt.figure(figsize=(w_mm * MM, h_mm * MM), dpi=p_cfg["dpi"], layout="constrained")
            eng_kw = dict(overrides)
            if spec.get("title") or spec.get("subtitle"):
                eng_kw["rect"] = (0.0, 0.0, 1.0, min(0.93, header_bottom))
            fig.get_layout_engine().set(**eng_kw)
            gs = GridSpec(rows, cols, figure=fig)
            panel_axes: list = []
            for idx, p in enumerate(panels):
                r = int(p.get("row", idx // cols))
                c = int(p.get("col", idx % cols))
                rs = int(p.get("rowspan", 1))
                cs = int(p.get("colspan", 1))
                slot = gs[r : r + rs, c : c + cs]
                ds_id = p.get("dataset")
                raw_path = p.get("data") or datasets[ds_id]["path"]
                ds_path = _resolve_path(raw_path, base_dir)
                ptype = p["type"]

                if ptype == "microstate_3in1":
                    anchor_ax = _draw_microstate_3in1_panel(fig, slot, p, ds_path, reg)
                elif ptype == "erp_image":
                    from brainplot._spec.erp_image import draw_erp_image_panel

                    prep_ei = erp_img_cache[idx]
                    panel_provenance.append(
                        {
                            "panel_index": idx,
                            "type": ptype,
                            "unit": prep_ei["unit"],
                            "n_trials_raw": prep_ei["n_trials_raw"],
                            "n_trials_used": prep_ei["n_trials_used"],
                            "n_subjects": prep_ei["n_subjects"],
                            "smooth_sigma": prep_ei["smooth_sigma"],
                        }
                    )
                    sg = reg.scale_groups.get(p["scale_group"]) if p.get("scale_group") else None
                    anchor_ax = draw_erp_image_panel(
                        fig,
                        slot,
                        prep_ei,
                        bottom_erp=bool(p.get("bottom_erp", True)),
                        erp_split=p.get("erp_split", "all"),
                        polarity=p.get("polarity", active_style.polarity),
                        show_rt_curve=bool(p.get("show_rt_curve", True)),
                        vmin=sg["vmin"] if sg else None,
                        vmax=sg["vmax"] if sg else None,
                        cmap=p.get("cmap", "RdBu_r"),
                        title=p.get("title", ""),
                        show_colorbar=bool(p.get("show_colorbar", True)),
                        show_xlabel=bool(p.get("show_xlabel", True)),
                        show_ylabel=bool(p.get("show_ylabel", True)),
                        hide_yticks=bool(p.get("hide_yticks", False)),
                        xlabel=p.get("xlabel"),
                        ylabel=p.get("ylabel"),
                        y_ticks_mode=p.get("y_ticks_mode", "auto"),
                        zero_line_halo=bool(p.get("zero_line_halo", False)),
                    )
                elif ptype in ("grammar", "psychometric", "roc", "timeseries"):
                    p_eff = dict(p)
                    if ptype != "grammar":
                        p_eff["geom"] = ptype
                    if ptype == "timeseries" and ds_path.suffix.lower() in (".fif", ".edf", ".bdf", ".vhdr", ".snirf"):
                        df_g, prov_g = load_continuous_timeseries(
                            ds_path,
                            channels=p.get("channels"),
                            tmin_s=float(p.get("tmin_s", 0.0)),
                            tmax_s=p.get("tmax_s"),
                            resample_hz=p.get("resample_hz"),
                        )
                        p_eff.setdefault("x", "time_s")
                        p_eff.setdefault("y", "value")
                        p_eff.setdefault("hue", "channel")
                    else:
                        df_g, prov_g = load_any_table(
                            ds_path,
                            sheet=p.get("sheet"),
                            query=p.get("query"),
                            mapping=p.get("mapping"),
                        )
                    panel_provenance.append({"panel_index": idx, "type": ptype, **prov_g})
                    anchor_ax = draw_grammar_panel(fig, slot, df_g, p_eff, registry=reg)
                elif ptype in ("brain_slice", "brain_glass", "brain_surface", "brain_connectome"):
                    coord_space = resolve_neuro_coordinate_space(p, data_path=ds_path)
                    panel_provenance.append(
                        {
                            "panel_index": idx,
                            "type": ptype,
                            "source": str(ds_path),
                            "coordinate_space": coord_space,
                        }
                    )
                    anchor_ax = draw_neuro_map_panel(fig, slot, p, data_path=ds_path)
                elif ptype in (
                    "behavior_raincloud",
                    "behavior_box",
                    "behavior_bar",
                    "behavior_line",
                    "behavior_density",
                    "behavior_corr",
                    "behavior_heatmap",
                ):
                    if ptype == "behavior_heatmap":
                        all_cols = list(dict.fromkeys([*p["row_cols"], *(p.get("col_cols") or [])]))
                        df_b, prov = load_subject_wide_table(
                            ds_path,
                            all_cols,
                            subject_col=p.get("subject_col", "subject_id"),
                            filter_query=p.get("filter_query"),
                        )
                        panel_provenance.append({"panel_index": idx, "type": ptype, **prov})
                        ax = fig.add_subplot(slot)
                        anchor_ax = ax
                        draw_corr_heatmap_panel(
                            ax,
                            df_b,
                            p["row_cols"],
                            p.get("col_cols"),
                            p.get("method", "pearson"),
                            p.get("triangle"),
                            p.get("cmap", "RdBu_r"),
                            correction=p.get("correction", "fdr_bh"),
                            title=p.get("title", ""),
                        )
                    elif ptype == "behavior_corr":
                        need_cols = [p["x"], p["y"]] + ([p["group_col"]] if p.get("group_col") else [])
                        df_b, prov = load_subject_wide_table(
                            ds_path,
                            need_cols,
                            subject_col=p.get("subject_col", "subject_id"),
                            group_col=p.get("group_col"),
                            filter_query=p.get("filter_query"),
                        )
                        panel_provenance.append({"panel_index": idx, "type": ptype, **prov})
                        ax = fig.add_subplot(slot)
                        anchor_ax = ax
                        draw_corr_panel(
                            ax,
                            df_b,
                            p["x"],
                            p["y"],
                            p.get("group_col"),
                            p.get("method", "pearson"),
                            partial=bool(p.get("partial", False)),
                            registry=reg,
                            title=p.get("title", ""),
                            xlabel=p.get("xlabel", p["x"]),
                            ylabel=p.get("ylabel", p["y"]),
                        )
                    else:
                        extra = [col for col in (p.get("facet_col"), p.get("hue")) if col]
                        val_col = p.get("y") or p["x"]
                        df_b, prov = aggregate_behavior_table(
                            ds_path,
                            value_col=val_col,
                            subject_col=p.get("subject_col", "subject_id"),
                            group_col=p.get("group_col"),
                            condition_col=p.get("condition_col")
                            or (None if ptype == "behavior_density" else p.get("x")),
                            x_col=None if ptype == "behavior_density" else p.get("x"),
                            extra_cols=extra,
                            agg=p.get("agg", "mean"),
                            filter_query=p.get("filter_query"),
                        )
                        panel_provenance.append({"panel_index": idx, "type": ptype, **prov})
                        if ptype == "behavior_line":
                            anchor_ax = draw_line_panel(
                                fig,
                                slot,
                                df_b,
                                p["x"],
                                p["y"],
                                p.get("hue") or p.get("group_col"),
                                p.get("facet_col"),
                                p.get("error", "ci95"),
                                p.get("fit"),
                                p.get("x_order"),
                                registry=reg,
                                title=p.get("title", ""),
                                xlabel=p.get("xlabel", p["x"]),
                                ylabel=p.get("ylabel", p["y"]),
                                within_subject=bool(p.get("within_subject", False)),
                                subject_col=p.get("subject_col", "subject_id"),
                            )
                        else:
                            ax = fig.add_subplot(slot)
                            anchor_ax = ax
                            if ptype == "behavior_raincloud":
                                draw_raincloud_panel(
                                    ax,
                                    df_b,
                                    p["x"],
                                    p["y"],
                                    p.get("subject_col", "subject_id"),
                                    p.get("group_col"),
                                    registry=reg,
                                    x_order=p.get("x_order"),
                                    title=p.get("title", ""),
                                    ylabel=p.get("ylabel", p["y"]),
                                    paired_lines=bool(p.get("paired_lines", False)),
                                    callout_format=p.get("callout_format"),
                                    show_n=bool(p.get("show_n", False)),
                                    x_sublabels=p.get("x_sublabels"),
                                    ylim=p.get("ylim"),
                                    bounds=p.get("bounds"),
                                    comparisons=p.get("comparisons"),
                                )
                            elif ptype == "behavior_box":
                                draw_boxplot_panel(
                                    ax,
                                    df_b,
                                    p["x"],
                                    p["y"],
                                    p.get("subject_col", "subject_id"),
                                    p.get("group_col"),
                                    registry=reg,
                                    x_order=p.get("x_order"),
                                    paired_lines=bool(p.get("paired_lines", False)),
                                    show_n=bool(p.get("show_n", True)),
                                    title=p.get("title", ""),
                                    ylabel=p.get("ylabel", p["y"]),
                                    comparisons=p.get("comparisons"),
                                )
                            elif ptype == "behavior_bar":
                                draw_bar_panel(
                                    ax,
                                    df_b,
                                    p["x"],
                                    p["y"],
                                    p.get("group_col"),
                                    p.get("error", "ci95"),
                                    p.get("ymin"),
                                    p.get("chance_level"),
                                    registry=reg,
                                    x_order=p.get("x_order"),
                                    title=p.get("title", ""),
                                    ylabel=p.get("ylabel", p["y"]),
                                    within_subject=bool(p.get("within_subject", False)),
                                    subject_col=p.get("subject_col", "subject_id"),
                                    comparisons=p.get("comparisons"),
                                )
                            else:
                                draw_density_panel(
                                    ax,
                                    df_b,
                                    p["x"],
                                    p["group_col"],
                                    group_order=p.get("group_order"),
                                    xlim=p.get("xlim"),
                                    cutoff_x=p.get("cutoff_x"),
                                    note_box=p.get("note_box"),
                                    scale_factor=float(p.get("scale_factor", 1000.0)),
                                    registry=reg,
                                    bounds=p.get("bounds"),
                                    title=p.get("title", ""),
                                    xlabel=p.get("xlabel", p["x"]),
                                    ylabel=p.get("ylabel", r"Density ($\mathrm{s}^{-1}$)"),
                                )
                else:
                    ax = fig.add_subplot(slot)
                    anchor_ax = ax
                    if ptype == "erp_table":
                        default_polarity = "negative_up" if preset == "legacy" else active_style.polarity
                        _draw_erp_table_panel(ax, p, ds_path, reg, default_polarity=default_polarity)
                        if preset in {"brain-editorial", "brain-accessible", "brain-talk"}:
                            quiet_grid(ax, "y")
                    elif ptype == "tfr":
                        _draw_tfr_panel(ax, p, ds_path, reg)
                    elif ptype == "stats_paired":
                        df = load_stats_table(ds_path)
                        draw_paired_panel(
                            ax,
                            df,
                            p["x"],
                            p["y"],
                            p.get("subject_col", "subject_id"),
                            p.get("group_col"),
                            registry=reg,
                            title=p.get("title", ""),
                            ylabel=p.get("ylabel", p["y"]),
                        )
                    elif ptype == "stats_scatter":
                        df = load_stats_table(ds_path)
                        draw_scatter_panel(
                            ax,
                            df,
                            p["x"],
                            p["y"],
                            p.get("group_col"),
                            registry=reg,
                            title=p.get("title", ""),
                            xlabel=p.get("xlabel", p["x"]),
                            ylabel=p.get("ylabel", p["y"]),
                        )
                    elif ptype == "stats_forest":
                        df = load_stats_table(ds_path)
                        draw_forest_panel(
                            ax,
                            df,
                            p.get("label_col", "label"),
                            p.get("est_col", "estimate"),
                            p.get("lo_col", "ci_low"),
                            p.get("hi_col", "ci_high"),
                            p.get("p_col", "p_value"),
                            registry=reg,
                            title=p.get("title", ""),
                            xlabel=p.get("xlabel", "Effect size (95% CI)"),
                        )
                    elif ptype == "conn_matrix":
                        conn = load_connectivity(ds_path)
                        draw_matrix_panel(
                            ax,
                            conn["matrix"],
                            conn["labels"],
                            conn["mask"],
                            cmap=p.get("cmap", "RdBu_r"),
                            title=p.get("title", ""),
                            cbar_label=p.get("cbar_label", "Connectivity"),
                        )
                    elif ptype == "conn_circle":
                        conn = load_connectivity(ds_path)
                        draw_circle_panel(
                            ax,
                            conn["matrix"],
                            conn["labels"],
                            top_k=int(p.get("top_k", 20)),
                            threshold=p.get("threshold"),
                            cmap=p.get("cmap", "RdBu_r"),
                            title=p.get("title", ""),
                        )
                    elif ptype == "psd_spectrum":
                        psd_data = _load_psd_input(ds_path)
                        psd_vals = np.asarray(psd_data["psd"], dtype=float)
                        if psd_vals.ndim == 3:
                            psd_vals = psd_vals.mean(axis=1)
                        plot_psd(
                            psd_data["freqs"],
                            psd_vals,
                            sem=psd_data.get("sem"),
                            labels=p.get("labels", psd_data.get("labels")),
                            bands=p.get("bands", True),
                            fmin=p.get("fmin"),
                            fmax=p.get("fmax"),
                            db=bool(p.get("db", True)),
                            unit=p.get("unit"),
                            ax=ax,
                            style=preset,
                        )
                        if p.get("title"):
                            ax.set_title(p["title"], pad=5)
                    elif ptype == "psd_band_topomaps":
                        import mne

                        psd_data = _load_psd_input(ds_path)
                        bv = np.asarray(psd_data["band_values"], dtype=float)
                        band_idx = int(p.get("band_index", 0))
                        vec = bv[band_idx] if bv.ndim == 2 else bv
                        ch_names = p.get("ch_names", psd_data.get("ch_names"))
                        if not ch_names:
                            raise ValueError("psd_band_topomaps requires ch_names in data or panel spec")
                        info = mne.create_info(ch_names=list(ch_names), sfreq=250.0, ch_types="eeg")
                        info.set_montage(
                            p.get("montage", psd_data.get("montage", "standard_1020")), on_missing="ignore"
                        )
                        band_labels = p.get("band_labels", psd_data.get("band_labels"))
                        blbl = p.get("title") or (
                            band_labels[band_idx]
                            if band_labels and band_idx < len(band_labels)
                            else DEFAULT_PSD_BANDS[band_idx % len(DEFAULT_PSD_BANDS)][0]
                        )
                        plot_psd_topomap(
                            vec,
                            info,
                            band_label=blbl,
                            vlim=p.get("vlim"),
                            cmap=p.get("cmap"),
                            ax=ax,
                            style=preset,
                        )
                    elif ptype == "mvpa_timecourse":
                        mvpa_data = _load_mvpa_input(ds_path)
                        plot_mvpa_timecourse(
                            mvpa_data["times"],
                            mvpa_data["scores"],
                            sem=mvpa_data.get("sem"),
                            chance=p.get("chance", 0.5),
                            sig_mask=mvpa_data.get("sig_mask"),
                            metric=p.get("metric", "AUC"),
                            labels=p.get("labels", mvpa_data.get("labels")),
                            time_unit=p.get("time_unit", "ms"),
                            ax=ax,
                            style=preset,
                        )
                        if p.get("title"):
                            ax.set_title(p["title"], pad=5)
                    elif ptype == "mvpa_generalization":
                        mvpa_data = _load_mvpa_input(ds_path)
                        mat = mvpa_data.get("generalization", mvpa_data.get("scores"))
                        g_sig = mvpa_data.get("gen_sig_mask")
                        if g_sig is None and mvpa_data.get("sig_mask") is not None:
                            cand = np.asarray(mvpa_data["sig_mask"])
                            if cand.ndim == 2:
                                g_sig = cand
                        plot_mvpa_generalization(
                            mvpa_data["times"],
                            mat,
                            chance=p.get("chance", 0.5),
                            sig_mask=g_sig,
                            vlim=p.get("vlim"),
                            metric=p.get("metric", "AUC"),
                            cmap=p.get("cmap"),
                            time_unit=p.get("time_unit", "ms"),
                            ax=ax,
                            style=preset,
                        )
                        if p.get("title"):
                            ax.set_title(p["title"], pad=5)
                    else:
                        raise ValueError(f"Unsupported panel type {ptype!r}")

                if p.get("coordinate_space") and ptype not in (
                    "brain_slice",
                    "brain_glass",
                    "brain_surface",
                    "brain_connectome",
                ):
                    panel_provenance.append(
                        {
                            "panel_index": idx,
                            "type": ptype,
                            "source": str(ds_path),
                            "coordinate_space": normalize_coordinate_space(p["coordinate_space"]),
                        }
                    )

                apply_panel_overlays(
                    anchor_ax,
                    p,
                    include_structural=not getattr(anchor_ax, "_brainplot_structural_overlays_applied", False),
                    include_annotations=True,
                )
                panel_axes.append(anchor_ax)
                if p.get("sharex_with") is not None:
                    ref_ax = panel_axes[int(p["sharex_with"])]
                    anchor_ax.sharex(ref_ax)
                    plt.setp(ref_ax.get_xticklabels(), visible=False)
                    ref_ax.set_xlabel("")
                if p.get("sharey_with") is not None:
                    ref_ax = panel_axes[int(p["sharey_with"])]
                    anchor_ax.sharey(ref_ax)
                    plt.setp(anchor_ax.get_yticklabels(), visible=False)
                    anchor_ax.set_ylabel("")
                lbl = p.get("label") or panel_label(idx, preset, case=active_style.panel_label_case)
                panel_tag = f"panel_{lbl}"
                anchor_ax._brainplot_panel_id = panel_tag
                for fax in getattr(anchor_ax, "_brainplot_facet_axes", []):
                    fax._brainplot_panel_id = panel_tag
                narrow_single = cols == 1 and w_mm <= 95.0
                if ptype == "microstate_3in1":
                    lx, ly = (-0.14 if narrow_single else -0.18, 1.16)
                else:
                    lx, ly = (-0.14 if narrow_single else -0.20, 1.10)
                anchor_ax.text(
                    lx,
                    ly,
                    lbl,
                    transform=anchor_ax.transAxes,
                    fontsize=p_cfg["panel_label_size"],
                    fontweight="bold",
                    va="top",
                    ha="left",
                )
            shared_leg = spec.get("shared_legend")
            if shared_leg:
                all_panel_axes = []
                for ax_item in panel_axes:
                    facets = getattr(ax_item, "_brainplot_facet_axes", None)
                    if facets:
                        all_panel_axes.extend(facets)
                    else:
                        all_panel_axes.append(ax_item)
                handles, labels = reg.collect_legend_handles(all_panel_axes, remove_axis_legends=True)
                if handles:
                    loc_mode = shared_leg if isinstance(shared_leg, str) else "bottom"
                    if loc_mode == "top":
                        fig.legend(
                            handles,
                            labels,
                            loc="outside upper center",
                            frameon=False,
                            ncol=min(len(labels), 6),
                            fontsize=p_cfg["legend_size"],
                        )
                    elif loc_mode == "right":
                        fig.legend(
                            handles,
                            labels,
                            loc="outside center right",
                            frameon=False,
                            ncol=1,
                            fontsize=p_cfg["legend_size"],
                        )
                    else:
                        fig.legend(
                            handles,
                            labels,
                            loc="outside lower center",
                            frameon=False,
                            ncol=min(len(labels), 6),
                            fontsize=p_cfg["legend_size"],
                        )
            editorial = preset in {"brain-editorial", "brain-accessible", "brain-talk"}
            heading = {"x": 0.035 if editorial else 0.5, "ha": "left" if editorial else "center"}
            if spec.get("title"):
                fig.suptitle(spec["title"], fontsize=title_size, fontweight="bold", y=0.985, **heading)
            if spec.get("subtitle"):
                fig.text(
                    heading["x"],
                    subtitle_y,
                    spec["subtitle"],
                    ha=heading["ha"],
                    va="top",
                    fontsize=p_cfg["font_size"],
                    color=active_style.muted if use_tone_ov else "#405368",
                )
            return fig

    with plt.rc_context(rc_use):
        fig, qa = auto_repair_layout(_render, spec=spec, preset_name=preset)
        out_dir = _resolve_path(spec.get("out_dir", "brain_plot_out"), base_dir)
        stem = spec.get("name", "figure")
        out_stem = _next_versioned_stem(out_dir, stem)
        export_res = export_utils.export_figure(
            fig,
            out_stem,
            formats=spec.get("formats"),
            style=preset,
            dpi=p_cfg["dpi"],
        )
        written = export_res["outputs"]
        outputs = {fmt: str(path) for fmt, path in written.items()}

        # Evaluate exported artifacts (PNG physical size + vector/TIFF checks) on the actual repaired figure
        qa_final = evaluate_figure(
            fig,
            spec=spec,
            preset_name=preset,
            png_path=written.get("png"),
            svg_path=written.get("svg"),
            pdf_path=written.get("pdf"),
            eps_path=written.get("eps"),
            tiff_path=written.get("tiff"),
        )
    qa_final["repairs_applied"] = qa.get("repairs_applied", [])
    plt.close(fig)
    plt.close("all")

    run_record = {
        "spec_version": spec.get("spec_version", "2.0"),
        "preset": preset,
        "width_mm": w_mm,
        "height_mm": h_mm,
        "outputs": outputs,
        "provenance": panel_provenance,
        "qa": qa_final,
        "spec": spec,
    }
    Path(f"{out_stem}_run.json").write_text(json.dumps(run_record, indent=2, ensure_ascii=False), encoding="utf8")

    coord_records = [
        (rec["panel_index"], rec["coordinate_space"])
        for rec in panel_provenance
        if isinstance(rec, dict) and rec.get("coordinate_space")
    ]
    cap_lines = [
        "## Whole figure",
        f"- Claim: {spec.get('claim', '(not specified)')}",
        f"- Canvas: {w_mm:g} x {h_mm:g} mm ({preset}, palette={reg.palette_name})",
    ]
    if coord_records:
        cap_lines.append("")
        cap_lines.append("## Coordinate Reference Spaces")
        for pidx, cmeta in coord_records:
            plbl = panels[pidx].get("label") or panel_label(pidx, preset, case=active_style.panel_label_case)
            cap_lines.append(f"- **Panel {plbl}**: {format_coordinate_space_line(cmeta)}")
    cap_lines.extend(["", "## Panels"])
    prov_by_idx = {
        rec["panel_index"]: rec for rec in panel_provenance if isinstance(rec, dict) and "panel_index" in rec
    }
    for idx, p in enumerate(panels):
        lbl = p.get("label") or panel_label(idx, preset, case=active_style.panel_label_case)
        note = p.get("stats_note", "source data attached")
        p_prov = prov_by_idx.get(idx, {})
        if p_prov.get("coordinate_space"):
            note = f"{note}; space={p_prov['coordinate_space'].get('space', 'unknown')}"
        cap_lines.append(f"- **{lbl}**: {p.get('title') or p['type']} ({note})")
    Path(f"{out_stem}_caption.md").write_text("\n".join(cap_lines) + "\n", encoding="utf8")
    return run_record


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    usage = (
        "Usage: brainplot <inspect|validate|plot|distribution> <path> | sequence <mode> <csv> --out <dir> | list-types"
    )
    if args in (["--help"], ["-h"]):
        print(usage)
        return 0
    if args == ["list-types"]:
        from brainplot._spec.distribution import DEFAULT_TITLES
        from brainplot._spec.sequence import MODES

        print(
            json.dumps(
                {
                    "presets": sorted(PRESETS),
                    "panels": {k: sorted(v) for k, v in sorted(PANEL_REQUIRED_KEYS.items())},
                    "standalone": {"distribution": sorted(DEFAULT_TITLES), "sequence": sorted(MODES)},
                },
                indent=2,
            )
        )
        return 0
    if args and args[0] == "sequence":
        from brainplot._spec.sequence import main as sequence_main

        return sequence_main(args[1:])
    if len(args) < 2:
        print(usage, file=sys.stderr)
        return 2
    cmd, target = args[0], Path(args[1])
    if cmd == "inspect":
        from brainplot import BrainPlotError, inspect as bp_inspect

        try:
            report = bp_inspect(target)
        except (FileNotFoundError, OSError, ValueError, BrainPlotError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    try:
        spec = json.loads(target.read_text(encoding="utf8"))
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if cmd == "distribution":
        from brainplot._spec.distribution import plot_distribution

        try:
            paths = plot_distribution(spec, base_dir=target.parent)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(json.dumps({key: str(path) for key, path in paths.items()}, ensure_ascii=False))
        return 0
    errs = validate_contract(spec, base_dir=target.parent)
    if cmd == "validate":
        if errs:
            print(json.dumps({"valid": False, "errors": errs}, indent=2, ensure_ascii=False))
            return 1
        print(json.dumps({"valid": True, "errors": []}, indent=2, ensure_ascii=False))
        return 0
    if cmd == "plot":
        if errs:
            for e in errs:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        try:
            rec = compose_figure(spec, base_dir=target.parent)
        except (OSError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(f"wrote {rec['outputs']['png']} (QA: {rec['qa']['overall']})")
        return 1 if rec["qa"]["overall"] == "FAIL" else 0
    print(f"Unknown command {cmd!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
