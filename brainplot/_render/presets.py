"""Preset composite layouts declared purely via ``compose_mosaic`` and single-plot APIs.

Follows ``docs/review/compose-layout-spec.md`` v2 (R1–R4):
- R1: Natural data-box sizes come from ``COMPOSE_CELL_MM`` in ``_tokens.py``
  (measured from signed HEAD ``d1882be``). Row/column counts match signed baselines.
- R2: Waveform panels in the same grid share one unified symmetric ``ylim`` computed
  before drawing any panel.
- R3: Inset topomaps avoid component labels, window shading, and data curves.
- R4: Legends sit tightly beside (or immediately below, for all-panel inset legends)
  the group they serve; shared colorbars span one group height centered vertically.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .._display import Display
from .._slide_helpers import STATE_COLOURS, segment
from .._style import resolve_style
from .._compose import round_symmetric_limit, shared_topo_scale
from .._tokens import COMPOSE_CELL_MM, LAYOUT_TOKENS


def _sample_mask(ms: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (ms >= lo - 1e-3) & (ms <= hi + 1e-3)


def _normalize_window(window: Any, windows: Any, component: str | None) -> tuple[float, float, str]:
    """Return ``(tmin_ms, tmax_ms, comp_name)`` from window/windows/component arguments."""
    if windows is not None:
        w0 = list(windows)[0]
        if len(w0) == 3:
            lo, hi, name = float(w0[0]), float(w0[1]), str(w0[2])
        elif len(w0) == 2:
            lo, hi, name = float(w0[0]), float(w0[1]), component or ""
        else:
            raise ValueError("Each entry in windows must be (tmin, tmax) or (tmin, tmax, name).")
    elif window is not None:
        lo, hi = float(window[0]), float(window[1])
        name = component or ""
    else:
        raise ValueError("plot_erp_combo requires window=(tmin_s, tmax_s) or windows=[(tmin_s, tmax_s, name)].")
    if abs(lo) <= 10.0 and abs(hi) <= 10.0:
        lo *= 1000.0
        hi *= 1000.0
    if not lo < hi:
        raise ValueError(f"Window start must be < end; got ({lo}, {hi}) ms.")
    return lo, hi, name


def _normalize_erp_combo_data(
    data: Any,
) -> tuple[list[str], list[str], dict[tuple[str, str], Any], Any, np.ndarray]:
    """Normalize ``{group: {cond: Evoked}}`` or ``{cond: Evoked}`` into canonical structures."""
    if not isinstance(data, Mapping) or not data:
        raise ValueError("bp.erp.combo() expects a non-empty dict of {group: {cond: Evoked}} or {cond: Evoked}.")
    first_val = next(iter(data.values()))
    if isinstance(first_val, Mapping):
        groups = list(data.keys())
        conds = list(first_val.keys())
        ev_map: dict[tuple[str, str], Any] = {}
        for g in groups:
            g_dict = data[g]
            if not isinstance(g_dict, Mapping):
                raise ValueError(f"Group {g!r} must map condition keys to Evoked objects.")
            for c in conds:
                if c not in g_dict:
                    raise ValueError(f"Condition {c!r} missing from group {g!r}.")
                ev_map[(g, c)] = g_dict[c]
    else:
        groups = ["All"]
        conds = list(data.keys())
        ev_map = {("All", c): data[c] for c in conds}

    ref_ev = ev_map[(groups[0], conds[0])]
    info = ref_ev.info
    ms = np.asarray(ref_ev.times, dtype=float) * 1000.0
    return groups, conds, ev_map, info, ms


def plot_erp_combo(
    data: Any,
    *,
    picks: Sequence[str] | str | None = None,
    window: tuple[float, float] | None = None,
    windows: Sequence[tuple[Any, ...]] | None = None,
    component: str | None = None,
    map_placement: str = "side",
    overlay: str | None = None,
    cond_labels: Mapping[str, str] | None = None,
    group_labels: Mapping[str, str] | None = None,
    grid: Sequence[Sequence[str]] | None = None,
    colors: Sequence[str] | None = None,
    linestyles: Sequence[str] | None = None,
    xlim: tuple[float, float] | None = None,
    polarity: str | None = None,
    cmap: str | None = None,
    axes_style: str | None = None,
    figsize: tuple[float, float] | None = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Declarative ERP + topomap combo figure composed via ``compose_mosaic`` (v2 R1–R4)."""
    from matplotlib.colors import Normalize

    from .. import erp as _erp
    from .. import topo as _topo
    from .._compose import ColorGuide
    from .topomap import banded_cmap
    from .._house import data_ylim
    from ..mosaic import (
        compose_mosaic,
        panel_spec,
        place_inset_topomaps,
        shared_rounded_vlim,
        topo_grid_panel_spec,
    )

    if map_placement not in ("side", "inset"):
        raise ValueError(f"map_placement must be 'side' or 'inset'; got {map_placement!r}.")
    groups, conds, ev_map, info, ms = _normalize_erp_combo_data(data)
    tmin_ms, tmax_ms, comp_name = _normalize_window(window, windows, component)
    active = resolve_style(style)
    is_legacy = active.name == "legacy"
    use_axes_style = axes_style or ("cross" if is_legacy else "box")
    is_box = use_axes_style == "box"
    use_cmap = cmap if cmap is not None else active.cmap
    use_polarity = polarity or active.polarity
    negative_up = use_polarity == "negative_up"

    if picks is None:
        roi_names = list(info["ch_names"])
    elif isinstance(picks, str):
        roi_names = [picks]
    else:
        roi_names = list(picks)
    roi_idx = [info["ch_names"].index(ch) for ch in roi_names]

    lo_ms = float(ms[0]) if xlim is None else (float(xlim[0]) * (1000.0 if abs(xlim[1]) <= 10.0 else 1.0))
    hi_ms = float(ms[-1]) if xlim is None else (float(xlim[1]) * (1000.0 if abs(xlim[1]) <= 10.0 else 1.0))
    t_mask = _sample_mask(ms, lo_ms, hi_ms)
    w_mask = _sample_mask(ms, tmin_ms, tmax_ms)
    if not w_mask.any():
        raise ValueError(f"Window [{tmin_ms}, {tmax_ms}] ms contains no samples.")

    c_lab = {c: (cond_labels[c] if cond_labels and c in cond_labels else c) for c in conds}
    g_lab = {g: (group_labels[g] if group_labels and g in group_labels else g) for g in groups}

    use_overlay = overlay or ("conditions" if map_placement == "side" else "groups")
    if use_overlay == "conditions":
        panels_meta = [(g, g_lab[g]) for g in groups]
        lines = [(c, c_lab[c]) for c in conds]
        get_ev = lambda p, l: ev_map[(p, l)]
    else:
        panels_meta = [(c, c_lab[c]) for c in conds]
        lines = [(g, g_lab[g]) for g in groups]
        get_ev = lambda p, l: ev_map[(l, p)]

    stats: dict[tuple[str, str], tuple[np.ndarray, np.ndarray | None]] = {}
    topo: dict[tuple[str, str], np.ndarray] = {}
    for p, _ in panels_meta:
        for l, _ in lines:
            ev = get_ev(p, l)
            arr_uv = np.asarray(ev.data, dtype=float) * 1e6
            stats[(p, l)] = (arr_uv[roi_idx][:, t_mask].mean(axis=0), None)
            topo[(p, l)] = arr_uv[:, w_mask].mean(axis=1)

    # Step 0: unified symmetric rounded vlim before drawing any panel
    vlim_shared = shared_rounded_vlim(list(topo.values()), info)
    win_arg = [(tmin_ms / 1000.0, tmax_ms / 1000.0, comp_name)] if comp_name else [(tmin_ms / 1000.0, tmax_ms / 1000.0)]
    times_s = ms[t_mask] / 1000.0

    if map_placement == "side":
        tok = COMPOSE_CELL_MM["erp_combo_side"]
        wave_sz = tuple(tok["wave"])
        d_topo = float(tok["topo_head"])
        ylim_shared = data_ylim(stats, wave_sz[1] * 72.0 / 25.4, negative_up)
        n_panels = len(panels_meta)
        ncol_t = int(np.ceil(np.sqrt(len(lines))))
        nrow_t = int(np.ceil(len(lines) / ncol_t))
        use_two_factor = use_overlay == "conditions" and len(lines) >= 4
        win_hdr = f"{comp_name}  {tmin_ms:g}–{tmax_ms:g} ms".strip()

        # Legend row sits under the first waveform; each head group has its own colorbar.
        layout = [[f"wf_{r}", f"topo_{r}", f"cbar:{r}"] for r in range(n_panels)]
        layout.insert(1, ["legend", ".", "."])

        panel_specs: dict[Any, Any] = {}
        for r_i, (p, plabel) in enumerate(panels_meta):
            series_dict = {lab: get_ev(p, l) for l, lab in lines}

            def _make_wf(sd=series_dict, lbl=plabel):
                def _draw(ax):
                    disp = _erp.plot(
                        sd,
                        picks=roi_names,
                        windows=win_arg,
                        two_factor=use_two_factor if linestyles is None else None,
                        linestyles=linestyles,
                        polarity=use_polarity,
                        group_label=lbl,
                        ylim=ylim_shared,
                        compose=True,
                        ax=ax,
                        style=style,
                    )
                    ax.set_xlim(lo_ms / 1000.0, hi_ms / 1000.0)
                    return disp

                return _draw

            panel_specs[f"wf_{r_i}"] = panel_spec(_make_wf(), natural_size_mm=wave_sz)

            topo_fns = []
            for l, lab in lines:
                vec = topo[(p, l)]

                def _make_t(v=vec, lb=lab):
                    return lambda ax: _topo.plot(
                        v,
                        info=info,
                        unit="µV",
                        vlim=vlim_shared,
                        cmap=use_cmap,
                        label=lb,
                        label_loc="below",
                        label_size=5.5,
                        diameter_mm=d_topo,
                        quantity="µV",
                        compose=True,
                        ax=ax,
                        style=style,
                    )

                topo_fns.append(_make_t())

            panel_specs[f"topo_{r_i}"] = topo_grid_panel_spec(
                topo_fns,
                nrow=nrow_t,
                ncol=ncol_t,
                diameter_mm=d_topo,
                col_gap_mm=float(tok["topo_col_gap"]),
                row_gap_mm=float(tok["topo_row_gap"]),
                group_header=win_hdr,
            )

        return compose_mosaic(
            layout,
            panel_specs,
            legend_ncol=min(len(lines), 3),
            style=style,
            kind="erp_combo",
        )

    # ---------- map_placement == "inset" (3 cols × 2 rows, matching signed baseline) ----------
    tok = COMPOSE_CELL_MM["erp_combo_inset"]
    wave_sz = tuple(tok["wave"])
    # R2: Unified symmetric ylim across all panels, with bottom cleared for inset heads.
    base_yl = data_ylim(stats, wave_sz[1] * 72.0 / 25.4, negative_up)
    hi_sym = float(np.ceil(max(abs(base_yl[0]), abs(base_yl[1]))))
    ylim_shared = (min(float(tok["shared_ylim_floor"]), -hi_sym), max(float(base_yl[1]), hi_sym))

    panel_keys = [k for k, _ in panels_meta]
    if grid is not None:
        rows = [list(r) for r in grid]
    else:
        n_p = len(panel_keys)
        ncol = 3 if n_p >= 3 else max(1, n_p)
        rows = [panel_keys[i : i + ncol] for i in range(0, n_p, ncol)]
    names = dict(panels_meta)
    roi_text = " · ".join(s for s in (comp_name, ", ".join(roi_names)) if s)
    c_cnt = max(len(r) for r in rows)
    layout = [[f"wf_{k}" for k in row] + ["."] * (c_cnt - len(row)) + ["cbar"] for row in rows]
    layout.append(["legend"] * c_cnt + ["."])

    panel_specs = {}
    for r_i, row in enumerate(rows):
        for c_i, key in enumerate(row):
            series_dict = {lab: get_ev(key, l) for l, lab in lines}

            def _make_wf_i(
                sd=series_dict,
                lbl=names[key],
                first=(r_i == c_i == 0),
                inner_x=(r_i + 1 < len(rows) and c_i < len(rows[r_i + 1])),
                inner_y=c_i > 0,
            ):
                def _draw(ax):
                    # Omit full-height axvspan on inset panels (matches signed baseline; keeps bottom-right clear).
                    disp = _erp.plot(
                        sd,
                        picks=roi_names,
                        windows=None,
                        linestyles=linestyles,
                        polarity=use_polarity,
                        group_label=lbl,
                        roi_label=roi_text if first or is_legacy else False,
                        ylim=ylim_shared,
                        compose=True,
                        ax=ax,
                        style=style,
                    )
                    ax.set_xlim(lo_ms / 1000.0, hi_ms / 1000.0)
                    # Enforce exact unified ylim after journal_l_axes / cross_axes
                    ax.set_ylim(ylim_shared[0], ylim_shared[1])
                    if not is_legacy:  # all panels share both scales: label the outer edge only
                        if inner_x:
                            ax.set_xlabel("")
                            ax.tick_params(labelbottom=False)
                        if inner_y:
                            ax.set_ylabel("")
                            ax.tick_params(labelleft=False)
                    return disp

                return _draw

            panel_specs[f"wf_{key}"] = panel_spec(_make_wf_i(), natural_size_mm=wave_sz)

    def _place_insets(fig, lead_axes):
        fig.canvas.draw()
        for row in rows:
            for key in row:
                ax_wf = lead_axes[f"wf_{key}"]
                place_inset_topomaps(
                    ax_wf,
                    [topo[(key, l)] for l, _ in lines],
                    info,
                    labels=[lab for _, lab in lines],
                    unit="µV",
                    vlim=vlim_shared,
                    cmap=use_cmap,
                    times=times_s,
                    series=[stats[(key, l)] for l, _ in lines],
                    negative_up=negative_up,
                    side_mm=float(tok["inset_ax"]),
                    box=is_box,
                    compose=True,
                    style=style,
                )

    shared_cg = ColorGuide(
        cmap=use_cmap if active.name == "legacy" else banded_cmap(use_cmap),
        norm=Normalize(vlim_shared[0], vlim_shared[1]),
        unit="µV",
        quantity="µV",
    )
    return compose_mosaic(
        layout,
        panel_specs,
        extra_guides=[shared_cg],
        inset_fn=_place_insets,
        legend_ncol=min(len(lines), 4),
        cbar_titles={"cbar": "µV"},
        cbar_height_by_group={"cbar": float(tok["cbar_h"])},
        style=style,
        kind="erp_combo",
    )


def plot_microstate_states(
    data: Any,
    centers: Any,
    *,
    info: Any = None,
    cond_labels: Mapping[str, str] | None = None,
    grid: Sequence[Sequence[str]] | None = None,
    window_ms: tuple[float, float] = (0.0, 1000.0),
    min_segment_ms: float = 30.0,
    polarity: str = "sensitive",
    blocks: Sequence[str] = ("topo", "butterfly", "ribbon"),
    state_labels: Sequence[str] | None = None,
    colors: Sequence[str] | None = None,
    axes_style: str | None = None,
    figsize: tuple[float, float] | None = None,
    cmap: str | None = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Declarative 3-in-1 microstate figure composed via ``compose_mosaic`` (3 cols × 2 rows)."""
    from .. import microstate as _ms
    from ..mosaic import (
        compose_mosaic,
        panel_spec,
        shared_rounded_vlim,
        stack_panel_spec,
        templates_panel_spec,
    )

    tok = COMPOSE_CELL_MM["microstate_states"]
    if isinstance(data, Mapping):
        cond_keys = list(data.keys())
        ev_map = dict(data)
    else:
        cond_keys = ["All"]
        ev_map = {"All": data}

    ref_ev = ev_map[cond_keys[0]]
    use_info = info if info is not None else ref_ev.info
    ms = np.asarray(ref_ev.times, dtype=float) * 1000.0
    lo_ms, hi_ms = float(window_ms[0]), float(window_ms[1])
    w_mask = _sample_mask(ms, lo_ms, hi_ms)
    if w_mask.sum() < 2:
        raise ValueError(f"window_ms {window_ms} lies outside data range ({ms[0]:g}–{ms[-1]:g} ms).")
    t_s = ms[w_mask] / 1000.0

    c_mat = np.asarray(centers, dtype=float)
    c_mat = c_mat - c_mat.mean(axis=1, keepdims=True)
    c_mat = c_mat / np.maximum(np.linalg.norm(c_mat, axis=1, keepdims=True), 1e-12)
    k = c_mat.shape[0]

    active = resolve_style(style)
    use_cmap = cmap if cmap is not None else active.cmap
    use_colors = list(colors) if colors is not None else [STATE_COLOURS[i % len(STATE_COLOURS)] for i in range(k)]
    use_slabels = list(state_labels) if state_labels is not None else [f"S{i + 1}" for i in range(k)]
    c_lab = {c: (cond_labels[c] if cond_labels and c in cond_labels else c) for c in cond_keys}
    sens = polarity == "sensitive"

    labels_by_cond = {}
    data_by_cond = {}
    for ck in cond_keys:
        x_uv = np.asarray(ev_map[ck].data, dtype=float) * 1e6
        data_by_cond[ck] = x_uv[:, w_mask]
        idx_lab = segment(x_uv[:, w_mask], c_mat, use_info["sfreq"], min_segment_ms, sens)
        labels_by_cond[ck] = [use_slabels[int(v)] for v in idx_lab]

    if grid is not None:
        rows = [list(r) for r in grid]
    elif len(cond_keys) <= 2:
        rows = [[ck] for ck in cond_keys]
    else:
        ncol = 3
        rows = [cond_keys[i : i + ncol] for i in range(0, len(cond_keys), ncol)]
    r_cnt, c_cnt = len(rows), max(len(r) for r in rows)

    has_topo = "topo" in blocks
    has_ribbon = "ribbon" in blocks
    vlim_map = shared_rounded_vlim(c_mat, use_info)
    ylim = (
        1.08 * min(float(x.min()) for x in data_by_cond.values()),
        1.08 * max(float(x.max()) for x in data_by_cond.values()),
    )

    layout: list[list[str]] = []
    panel_specs: dict[Any, Any] = {}
    if has_topo:
        layout.append(["topo"] * c_cnt)
        panel_specs["topo"] = templates_panel_spec(
            lambda t_axes: _ms.plot(
                c_mat,
                kind="templates",
                info=use_info,
                labels=use_slabels,
                colors=use_colors,
                vlim=vlim_map,
                cmap=use_cmap,
                frame_lw=0.9,
                axes=t_axes,
                compose=True,
                style=style,
            ),
            n_templates=k,
            diameter_mm=float(tok["template"]),
            gap_mm=float(tok["template_gap"]),
        )

    gfp_sz = tuple(tok["gfp"])
    rib_sz = tuple(tok["ribbon"])
    rib_gap = float(tok["ribbon_gap"])

    for r_i, row in enumerate(rows):
        row_keys = []
        for c_i in range(c_cnt):
            if c_i < len(row):
                ck = row[c_i]
                ckey = f"cell_{r_i}_{c_i}"
                row_keys.append(ckey)
                is_first_col = c_i == 0
                is_last_row = r_i == r_cnt - 1

                def _make_gfp(
                    d_c=data_by_cond[ck], l_c=labels_by_cond[ck], fc=is_first_col, has_r=has_ribbon, lr=is_last_row
                ):
                    def _draw(ax):
                        disp = _ms.plot(
                            d_c,
                            kind="gfp",
                            times=t_s,
                            unit="uV",
                            labels=l_c,
                            state_order=use_slabels,
                            state_colors=use_colors,
                            fill_alpha=0.45,
                            show_butterfly=True,
                            butterfly_color=active.ink,
                            butterfly_alpha=0.42,
                            butterfly_lw=0.28,
                            show_dividers=True,
                            ylim=ylim,
                            compose=True,
                            ax=ax,
                            style=style,
                        )
                        ax.set_ylabel("Amplitude (µV)" if fc else "")
                        if "topo" in blocks:  # the named template maps are the legend
                            ax._brainplot_inline_legend_labels = tuple(use_slabels)
                        if has_r:
                            ax.set_xlabel("")
                            ax.tick_params(axis="x", labelbottom=False)
                        elif not lr:
                            ax.set_xlabel("")
                        return disp

                    return _draw

                if has_ribbon:

                    def _make_rib(l_c=labels_by_cond[ck], lr=is_last_row):
                        def _draw(ax):
                            disp = _ms.plot(
                                l_c,
                                kind="ribbon",
                                times=t_s,
                                state_order=use_slabels,
                                state_colors=use_colors,
                                compose=True,
                                ax=ax,
                                style=style,
                            )
                            if not lr:
                                ax.set_xlabel("")
                            return disp

                        return _draw

                    panel_specs[ckey] = stack_panel_spec(
                        _make_gfp(),
                        _make_rib(),
                        top_size_mm=gfp_sz,
                        bottom_size_mm=rib_sz,
                        gap_mm=rib_gap,
                        title=c_lab[ck],
                    )
                else:
                    panel_specs[ckey] = panel_spec(_make_gfp(), natural_size_mm=gfp_sz)
            else:
                row_keys.append(".")
        layout.append(row_keys)

    return compose_mosaic(layout, panel_specs, style=style, kind="microstate_states")


def plot_topo_table(
    data: Mapping[str, Any],
    components: Sequence[Any],
    *,
    info: Any = None,
    cond_labels: Mapping[str, str] | None = None,
    differences: Sequence[tuple[str, str]] | None = None,
    topo_scale: str = "global",
    cmap: str | None = None,
    figsize: tuple[float, float] | None = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Declarative condition × component topomap table via ``compose_mosaic``."""
    from .. import topo as _topo
    from ..mosaic import compose_mosaic, shared_rounded_vlim, topo_panel_spec

    tok = COMPOSE_CELL_MM["topo_table"]
    if not isinstance(data, Mapping) or not data:
        raise ValueError("bp.topo.table() expects a non-empty {cond_key: Evoked} mapping.")
    conds = list(data.keys())
    c_lab = {c: (cond_labels[c] if cond_labels and c in cond_labels else c) for c in conds}
    ref_ev = data[conds[0]]
    use_info = info if info is not None else ref_ev.info
    ms = np.asarray(ref_ev.times, dtype=float) * 1000.0
    active = resolve_style(style)
    use_cmap = cmap if cmap is not None else active.cmap

    norm_comps = []
    for comp in components:
        if isinstance(comp, Mapping):
            norm_comps.append((str(comp.get("name", "")), float(comp["tmin_ms"]), float(comp["tmax_ms"])))
        else:
            name, lo, hi = comp[0], float(comp[1]), float(comp[2])
            if abs(lo) <= 10.0 and abs(hi) <= 10.0:
                lo, hi = lo * 1000.0, hi * 1000.0
            norm_comps.append((str(name), lo, hi))

    diffs = list(differences) if differences else []
    rows_meta: list[tuple[str, np.ndarray]] = []
    for c in conds:
        rows_meta.append((c_lab[c], np.asarray(data[c].data, dtype=float) * 1e6))
    for a, b in diffs:
        rows_meta.append(
            (
                f"{c_lab[a]}\n− {c_lab[b]}",
                (np.asarray(data[a].data, dtype=float) - np.asarray(data[b].data, dtype=float)) * 1e6,
            )
        )
    n_main = len(conds)
    nr, ncmp = len(rows_meta), len(norm_comps)
    vals = [[arr[:, _sample_mask(ms, lo, hi)].mean(axis=1) for _, lo, hi in norm_comps] for _, arr in rows_meta]

    def _scale(maps):
        return (
            shared_topo_scale(maps, use_info, use_cmap)
            if len(maps) >= 4
            else (shared_rounded_vlim(maps, use_info), use_cmap)
        )

    vlim_main, cmap_main = _scale([vals[i][j] for i in range(n_main) for j in range(ncmp)])
    vlim_diff, cmap_diff = (
        _scale([vals[i][j] for i in range(n_main, nr) for j in range(ncmp)]) if diffs else (vlim_main, cmap_main)
    )

    layout = [[f"c_{i}_{j}" for j in range(ncmp)] + ["cbar:main"] for i in range(n_main)]
    for i in range(len(diffs)):
        layout.append([f"d_{i}_{j}" for j in range(ncmp)] + ["cbar:diff"])

    d_cell = float(tok["topo_head"])
    panel_specs: dict[Any, Any] = {}
    for i, (r_lbl, _) in enumerate(rows_meta):
        is_diff = i >= n_main
        vl, cm = (vlim_diff, cmap_diff) if is_diff else (vlim_main, cmap_main)
        qty = "diff" if is_diff else "main"
        for j, (c_name, lo, hi) in enumerate(norm_comps):
            slot_key = f"d_{i - n_main}_{j}" if is_diff else f"c_{i}_{j}"
            hdr = (f"{c_name}\n{lo:g}–{hi:g} ms" if c_name else f"{lo:g}–{hi:g} ms") if i == 0 else None
            lbl_b = r_lbl if j == 0 else None

            def _make_cell(vec=vals[i][j], v=vl, q=qty, h=hdr, rl=lbl_b, cm=cm):
                return lambda ax: _topo.plot(
                    vec,
                    info=use_info,
                    unit="µV",
                    vlim=v,
                    cmap=cm,
                    label=h,
                    label_loc="above",
                    label_weight="bold" if h is not None else None,
                    row_label=rl,
                    diameter_mm=d_cell,
                    quantity=q,
                    compose=True,
                    ax=ax,
                    style=style,
                )

            panel_specs[slot_key] = topo_panel_spec(_make_cell(), diameter_mm=d_cell, quantity=qty)

    cbar_titles = {"cbar:main": "µV", "cbar:diff": "µV"}
    cbar_h = {"cbar:main": float(tok["cbar_h_main"]), "cbar:diff": float(tok["cbar_h_diff"])}
    return compose_mosaic(
        layout,
        panel_specs,
        cbar_titles=cbar_titles,
        cbar_height_by_group=cbar_h,
        label_panels=False,
        style=style,
        kind="topo_table",
    )


def plot_topo_timeseries(
    data: Any,
    times: Sequence[float],
    *,
    info: Any = None,
    labels: Sequence[str] | None = None,
    average: float | None = None,
    vlim: tuple[float, float] | None = None,
    cmap: str | None = None,
    axes_style: str | None = None,
    figsize: tuple[float, float] | None = None,
    style: Any = None,
) -> Display:
    """Declarative row of scalp topomaps with one shared colorbar via ``compose_mosaic``."""
    from .. import topo as _topo
    from ..mosaic import compose_mosaic, shared_rounded_vlim, topo_panel_spec

    tok = COMPOSE_CELL_MM["topo_timeseries"]
    t_list = [float(t) for t in times]
    n = len(t_list)
    if n < 1:
        raise ValueError("times must contain at least one latency in seconds.")
    use_info = info if info is not None else data.info
    if vlim is None:
        vals = []
        for t in t_list:
            idx = int(np.argmin(np.abs(data.times - t)))
            if average:
                m_win = np.abs(data.times - t) <= average / 2.0 + 1e-10
                vals.append(np.asarray(data.data[:, m_win].mean(axis=1), dtype=float) * 1e6)
            else:
                vals.append(np.asarray(data.data[:, idx], dtype=float) * 1e6)
        vlim, cmap = (
            shared_topo_scale(vals, use_info, cmap or resolve_style(style).cmap)
            if len(vals) >= 4
            else (shared_rounded_vlim(vals, use_info), cmap)
        )

    use_labels = list(labels) if labels is not None else [f"{t * 1000:g} ms" for t in t_list]
    d_cell = float(tok["topo_head"])
    layout = [[f"t_{i}" for i in range(n)] + ["cbar"]]
    panel_specs = {}
    for i, (t, lab) in enumerate(zip(t_list, use_labels)):

        def _make_t(tv=t, lb=lab):
            return lambda ax: _topo.plot(
                data,
                info=info,
                time=tv,
                average=average,
                vlim=vlim,
                cmap=cmap,
                label=lb,
                label_loc="below",
                diameter_mm=d_cell,
                quantity="µV",
                compose=True,
                ax=ax,
                style=style,
            )

        panel_specs[f"t_{i}"] = topo_panel_spec(_make_t(), diameter_mm=d_cell, quantity="µV")

    return compose_mosaic(
        layout,
        panel_specs,
        cbar_titles={"cbar": "µV"},
        cbar_height_by_group={"cbar": float(tok["cbar_h"])},
        label_panels=False,
        style=style,
        kind="topo_timeseries",
    )


def plot_erp_tfr(
    evoked: Any,
    tfr: Any,
    *,
    picks: Sequence[str] | str | None = None,
    windows: Sequence[tuple[Any, ...]] | None = None,
    unit: str = "dB",
    figsize: tuple[float, float] | None = None,
    style: Any = None,
) -> Display:
    """Stacked ERP waveform + TFR power spectrogram sharing the time axis."""
    from .. import erp as _erp
    from .. import tfr as _tfr
    from ..mosaic import compose_mosaic, panel_spec

    size = (LAYOUT_TOKENS.ts_panel_w_mm, 36.0)
    return compose_mosaic(
        [["erp", "."], ["tfr", "cbar"]],
        {
            "erp": panel_spec(
                lambda ax: _erp.plot(evoked, picks=picks, windows=windows, compose=True, ax=ax, style=style),
                natural_size_mm=size,
            ),
            "tfr": panel_spec(
                lambda ax: _tfr.plot(
                    tfr, kind="power", picks=picks, reduce="mean", unit=unit, compose=True, ax=ax, style=style
                ),
                natural_size_mm=size,
            ),
        },
        style=style,
        kind="erp_tfr",
    )


def plot_cluster_summary(
    stat_data: Any,
    *,
    times: Any,
    channels: Sequence[str],
    info: Any,
    window: tuple[float, float] | None = None,
    sig_mask: Any = None,
    vlim: tuple[float, float] | None = None,
    cmap: str | None = None,
    figsize: tuple[float, float] | None = None,
    style: Any = None,
) -> Display:
    """Cluster-permutation raster (left) + mean statistic topomap (right) via mosaic."""
    from .. import stats as _stats
    from .. import topo as _topo
    from ..mosaic import compose_mosaic, panel_spec, topo_panel_spec
    from ._axes import house_font

    active = resolve_style(style)
    is_legacy = active.name == "legacy"
    arr = np.asarray(stat_data, dtype=float)
    ts = np.asarray(times, dtype=float)
    if vlim is None:
        vmax = round_symmetric_limit(max(float(np.nanmax(np.abs(arr))), 1e-6))
        vlim = (-vmax, vmax)
    if window is None:
        if sig_mask is not None and np.any(sig_mask):
            t_idx = np.where(np.asarray(sig_mask, dtype=bool).any(axis=0))[0]
            w_lo, w_hi = float(ts[t_idx[0]]), float(ts[t_idx[-1]])
        else:
            w_lo, w_hi = float(ts[len(ts) // 2]), float(ts[-1])
    else:
        w_lo, w_hi = float(window[0]), float(window[1])
    w_mask = (ts >= w_lo - 1e-9) & (ts <= w_hi + 1e-9)
    topo_vec = np.nanmean(arr[:, w_mask], axis=1)

    ch = [str(c) for c in channels]
    stride = max(1, int(np.ceil(len(ch) / 14)))

    def _raster(ax):
        disp = _stats.plot(
            arr,
            kind="cluster",
            times=ts,
            channels=ch,
            sig_mask=sig_mask,
            highlight_window=(w_lo, w_hi),
            vlim=vlim,
            cmap=cmap,
            compose=True,
            ax=ax,
            style=style,
        )
        keep = np.arange(0, len(ch), stride)
        ax.set_yticks(
            keep, [ch[k] for k in keep], fontproperties=house_font(active.tick_size, legacy=is_legacy), color=active.ink
        )
        return disp

    size = (66.0, 44.0)
    d_topo = size[1] * LAYOUT_TOKENS.cluster_topo_to_raster_ratio
    return compose_mosaic(
        [["raster", "topo", "cbar"]],
        {
            "raster": panel_spec(_raster, natural_size_mm=size),
            "topo": topo_panel_spec(
                lambda ax: _topo.plot(
                    topo_vec,
                    info=info,
                    unit="t",
                    quantity="t",
                    vlim=vlim,
                    cmap=cmap or active.cmap,
                    label=f"{w_lo * 1000:g}–{w_hi * 1000:g} ms",
                    label_loc="below",
                    diameter_mm=d_topo,
                    compose=True,
                    ax=ax,
                    style=style,
                ),
                diameter_mm=d_topo,
                label_panel=True,
            ),
        },
        style=style,
        kind="cluster_summary",
    )


def plot_source_wave(
    stc: Any,
    evoked: Any,
    *,
    picks: Sequence[str] | str | None = None,
    windows: Sequence[tuple[Any, ...]] | None = None,
    figsize: tuple[float, float] | None = None,
    style: Any = None,
) -> Display:
    """Source-space envelope (left) + sensor-space ROI ERP waveform (right) via mosaic."""
    from .. import erp as _erp
    from .. import source as _source
    from ..mosaic import compose_mosaic, panel_spec

    size = (52.0, 38.0)
    return compose_mosaic(
        [["source", "wave"]],
        {
            "source": panel_spec(
                lambda ax: _source.plot(stc, kind="envelope", ax=ax, style=style), natural_size_mm=size
            ),
            "wave": panel_spec(
                lambda ax: _erp.plot(evoked, picks=picks, windows=windows, compose=True, ax=ax, style=style),
                natural_size_mm=size,
            ),
        },
        style=style,
        kind="source_wave",
    )


def plot_erp_rt_image(
    epochs: Any,
    *,
    picks: Sequence[str] | str | None = None,
    sort_by: str | Sequence[float] = "RT",
    sigma: float = 3.0,
    overlay_times: Any = None,
    figsize: tuple[float, float] | None = None,
    style: Any = None,
) -> Display:
    """D-group layout: delegate to native ``mne.viz.plot_epochs_image`` and apply house styling."""
    import mne
    from matplotlib.ticker import FuncFormatter
    from .._house import MM
    from .._tokens import LAYOUT_TOKENS
    from ..mosaic import mosaic
    from ._axes import house_font

    active = resolve_style(style)
    is_legacy = active.name == "legacy"

    rt_vals: np.ndarray | None = None
    if isinstance(sort_by, str):
        if getattr(epochs, "metadata", None) is not None and sort_by in epochs.metadata:
            raw = np.asarray(epochs.metadata[sort_by], dtype=float)
            rt_vals = raw / 1000.0 if np.nanmedian(np.abs(raw[np.isfinite(raw)])) > 10.0 else raw
    elif sort_by is not None:
        rt_vals = np.asarray(sort_by, dtype=float).ravel()

    ov_vals: np.ndarray | None = None
    if overlay_times is not None:
        ov_vals = np.asarray(overlay_times, dtype=float).ravel()
    elif rt_vals is not None:
        ov_vals = rt_vals

    ep_plot = epochs
    order_idx: np.ndarray | None = None
    if rt_vals is not None:
        valid = np.isfinite(rt_vals)
        if not valid.all():
            ep_plot = epochs[valid]
            rt_vals = rt_vals[valid]
            if ov_vals is not None:
                ov_vals = ov_vals[valid]
        order_idx = np.argsort(rt_vals, kind="mergesort")

    w_in, h_in = (LAYOUT_TOKENS.single_panel_fig_w_mm * MM, 110.0 * MM) if figsize is None else figsize
    hspace_tok = max(0.08, LAYOUT_TOKENS.combo_gap_v_mm / 36.0)
    with mosaic(
        [["image", "cbar"], ["erp", "."]],
        figsize=(w_in, h_in),
        height_ratios=[1.25, 1.0],
        width_ratios=[1.0, 0.045],
        hspace=hspace_tok,
        wspace=0.06,
        style=style,
    ) as m:
        ax_img = m.ax("image")
        ax_ev = m.ax("erp")
        cax = m.ax("cbar")
        mne.viz.plot_epochs_image(
            ep_plot,
            picks=picks if picks is not None else "eeg",
            sigma=float(sigma),
            colorbar=True,
            order=order_idx,
            overlay_times=ov_vals,
            combine="mean",
            evoked=True,
            cmap=active.cmap,
            axes=[ax_img, ax_ev, cax],
            show=False,
            title=None,
            ts_args=dict(colors={"cond": active.colors[0]}, show_sensors=False, legend=False, time_unit="s"),
        )
        fp_font = house_font(active.font_size, legacy=is_legacy)

        for ax_cur in (ax_img, ax_ev):
            ax_cur.set_title("")
            ax_cur.spines["top"].set_visible(False)
            ax_cur.spines["right"].set_visible(False)
            for sp in ("left", "bottom"):
                ax_cur.spines[sp].set_color(active.ink)
                ax_cur.spines[sp].set_linewidth(active.axes_linewidth)
            ax_cur.tick_params(
                labelsize=active.tick_size,
                colors=active.ink,
                width=active.axes_linewidth,
                length=active.tick_length,
            )

        for ln in ax_img.lines:
            xdata = np.asarray(ln.get_xdata(), dtype=float)
            if xdata.size >= 3:
                ln.set_color(active.ink)
                ln.set_linewidth(0.75)
                ln.set_zorder(5)
            elif xdata.size == 2 and np.allclose(xdata, 0.0):
                ln.set_color(active.zero_v_color)
                ln.set_linewidth(active.zero_v_lw)
                ln.set_linestyle("--")
        ax_img.set_ylabel(
            "Trials (sorted)" if order_idx is not None else "Trials", fontproperties=fp_font, color=active.ink
        )
        ax_img.set_xlabel("")
        ax_img.tick_params(axis="x", labelbottom=False)
        ax_img.xaxis.set_major_formatter(FuncFormatter(lambda x, _p: f"{x * 1000:g}"))

        for ln in ax_ev.lines:
            xdata = np.asarray(ln.get_xdata(), dtype=float)
            if xdata.size >= 3:
                ln.set_color(active.colors[0])
                ln.set_linewidth(active.linewidth)
            elif xdata.size == 2 and np.allclose(xdata, 0.0):
                ln.set_color(active.zero_v_color)
                ln.set_linewidth(active.zero_v_lw)
                ln.set_linestyle("--")
        ax_ev.set_xlabel("Time (ms)", fontproperties=fp_font, color=active.ink)
        ax_ev.set_ylabel("Amplitude (µV)", fontproperties=fp_font, color=active.ink)
        ax_ev.xaxis.set_major_formatter(FuncFormatter(lambda x, _p: f"{x * 1000:g}"))

        m.fig._brainplot_rt_order = order_idx
        m.fig._brainplot_rt_overlay_s = (
            ov_vals[order_idx] if (ov_vals is not None and order_idx is not None) else ov_vals
        )
        img_mappable = ax_img.images[0] if ax_img.images else None
        m.apply_rules(
            clear_titles=True,
            merge_legends=False,
            merge_colorbars=(img_mappable is not None),
            cbar_axes=cax if img_mappable is not None else None,
            cbar_mappable=img_mappable,
            cbar_vlim=img_mappable.get_clim() if img_mappable is not None else None,
            cbar_title="µV",
            label_panels=True,
            panel_keys=["image", "erp"],
            style=style,
        )
        return m.to_display(kind="erp_rt_image")


def plot_microstate_compare_grid(
    evoked: Any,
    templates_by_method: Mapping[str, Any],
    *,
    window_ms: tuple[float, float] = (0.0, 1000.0),
    min_segment_ms: float = 30.0,
    polarity: str = "sensitive",
    cmap: str | None = None,
    figsize: tuple[float, float] | None = None,
    style: Any = None,
) -> Display:
    """Declarative multi-method/multi-K template row + GFP grid via ``compose_mosaic`` (side-by-side)."""
    from .. import microstate as _ms
    from ..mosaic import compose_mosaic, panel_spec, shared_rounded_vlim, templates_panel_spec

    tok = COMPOSE_CELL_MM["microstate_compare_grid"]
    active = resolve_style(style)
    use_cmap = cmap if cmap is not None else active.cmap
    methods = list(templates_by_method.keys())
    if not methods:
        raise ValueError("templates_by_method must be a non-empty {label: centers} mapping.")
    info = evoked.info
    ms = np.asarray(evoked.times, dtype=float) * 1000.0
    lo_ms, hi_ms = float(window_ms[0]), float(window_ms[1])
    w_mask = _sample_mask(ms, lo_ms, hi_ms)
    t_s = ms[w_mask] / 1000.0
    x_uv = np.asarray(evoked.data, dtype=float)[:, w_mask] * 1e6
    sens = polarity == "sensitive"

    gfp_sz = tuple(tok["gfp"])
    tpl_d = float(tok["template"])
    tpl_gap = float(tok["template_gap"])

    # Same map, same colour in every row, whatever its number in that solution.
    colors_by_method = _ms.match_state_colours([templates_by_method[m] for m in methods], sensitive=sens)

    layout: list[list[str]] = []
    panel_specs: dict[Any, Any] = {}
    for i, label in enumerate(methods):
        c_mat = np.asarray(templates_by_method[label], dtype=float)
        c_mat = c_mat - c_mat.mean(axis=1, keepdims=True)
        c_mat = c_mat / np.maximum(np.linalg.norm(c_mat, axis=1, keepdims=True), 1e-12)
        k = c_mat.shape[0]
        s_labs = [f"S{j + 1}" for j in range(k)]
        colors = colors_by_method[i]
        vlim = shared_rounded_vlim(c_mat, info)
        idx_lab = segment(x_uv, c_mat, info["sfreq"], min_segment_ms, sens)
        lab_strs = [s_labs[int(v)] for v in idx_lab]
        is_last = i == len(methods) - 1

        layout.append([f"tpl_{i}", f"gfp_{i}"])

        def _make_tpl(cm=c_mat, sl=s_labs, col=colors, vl=vlim):
            return lambda t_axes: _ms.plot(
                cm,
                kind="templates",
                info=info,
                labels=sl,
                colors=col,
                vlim=vl,
                cmap=use_cmap,
                frame_lw=0.9,
                axes=t_axes,
                compose=True,
                style=style,
            )

        def _make_gfp(ls=lab_strs, sl=s_labs, col=colors, last=is_last):
            def _draw(ax):
                disp = _ms.plot(
                    x_uv,
                    kind="gfp",
                    times=t_s,
                    unit="uV",
                    labels=ls,
                    state_order=sl,
                    state_colors=col,
                    fill_alpha=0.55,
                    compose=True,
                    ax=ax,
                    style=style,
                )
                if not last:
                    ax.set_xlabel("")
                    ax.set_xticklabels([])
                return disp

            return _draw

        panel_specs[f"tpl_{i}"] = templates_panel_spec(_make_tpl(), n_templates=k, diameter_mm=tpl_d, gap_mm=tpl_gap)
        panel_specs[f"gfp_{i}"] = panel_spec(_make_gfp(), natural_size_mm=gfp_sz, title=label.replace("K=", "K = "))

    return compose_mosaic(layout, panel_specs, style=style, kind="microstate_compare_grid")


def plot_microstate_subject_ribbons(
    subject_evokeds: Sequence[Any],
    centers: Any,
    *,
    subject_labels: Sequence[str] | None = None,
    window_ms: tuple[float, float] = (0.0, 1000.0),
    min_segment_ms: float = 30.0,
    polarity: str = "sensitive",
    cmap: str | None = None,
    figsize: tuple[float, float] | None = None,
    style: Any = None,
) -> Display:
    """Declarative template maps row + per-subject segmentation ribbons via ``compose_mosaic``."""
    from .. import microstate as _ms
    from ..mosaic import compose_mosaic, panel_spec, shared_rounded_vlim, templates_panel_spec

    tok = COMPOSE_CELL_MM["microstate_subject_ribbons"]
    active = resolve_style(style)
    use_cmap = cmap if cmap is not None else active.cmap
    ev_list = list(subject_evokeds)
    if not ev_list:
        raise ValueError("subject_evokeds must be non-empty.")
    info = ev_list[0].info
    ms = np.asarray(ev_list[0].times, dtype=float) * 1000.0
    lo_ms, hi_ms = float(window_ms[0]), float(window_ms[1])
    w_mask = _sample_mask(ms, lo_ms, hi_ms)
    t_s = ms[w_mask] / 1000.0
    c_mat = np.asarray(centers, dtype=float)
    c_mat = c_mat - c_mat.mean(axis=1, keepdims=True)
    c_mat = c_mat / np.maximum(np.linalg.norm(c_mat, axis=1, keepdims=True), 1e-12)
    k = c_mat.shape[0]
    s_order = [f"S{j + 1}" for j in range(k)]
    colors = [STATE_COLOURS[j % len(STATE_COLOURS)] for j in range(k)]
    vlim = shared_rounded_vlim(c_mat, info)
    sens = polarity == "sensitive"
    s_labs = list(subject_labels) if subject_labels is not None else [f"S{i + 1:02d}" for i in range(len(ev_list))]

    ribbon_rows = [
        [
            s_order[int(v)]
            for v in segment(
                np.asarray(ev.data, dtype=float)[:, w_mask] * 1e6, c_mat, info["sfreq"], min_segment_ms, sens
            )
        ]
        for ev in ev_list
    ]

    layout = [["topo"], ["ribbons"]]
    panel_specs = {
        "topo": templates_panel_spec(
            lambda t_axes: _ms.plot(
                c_mat,
                kind="templates",
                info=info,
                labels=s_order,
                colors=colors,
                vlim=vlim,
                cmap=use_cmap,
                frame_lw=0.9,
                axes=t_axes,
                compose=True,
                style=style,
            ),
            n_templates=k,
            diameter_mm=float(tok["template"]),
            # Spread the maps so the row starts and ends flush with the ribbons below.
            gap_mm=max(
                float(tok["template_gap"]),
                (float(tok["ribbons"][0]) - k * float(tok["template"])) / max(1, k - 1),
            ),
        ),
        "ribbons": panel_spec(
            lambda ax: _ms.plot(
                ribbon_rows,
                kind="ribbon",
                times=t_s,
                state_order=s_order,
                state_colors=colors,
                row_labels=s_labs,
                compose=True,
                ax=ax,
                style=style,
            ),
            natural_size_mm=tuple(tok["ribbons"]),
        ),
    }

    return compose_mosaic(layout, panel_specs, style=style, kind="microstate_subject_ribbons")
