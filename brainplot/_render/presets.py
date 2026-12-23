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

import math
from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any

import numpy as np

from .._design import factors_of, shown
from .._display import Display
from .._slide_helpers import STATE_COLOURS, segment
from .._style import resolve_style
from .._compose import name_width_mm, round_symmetric_limit, scale_for
from .._tokens import COMPOSE_CELL_MM, LAYOUT_TOKENS


def _sample_mask(ms: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (ms >= lo - 1e-3) & (ms <= hi + 1e-3)


def _grid_rows(grid: Any) -> list[list[str]]:
    if not isinstance(grid, (list, tuple)) or not all(isinstance(r, (list, tuple)) for r in grid):
        raise ValueError(f"grid= takes rows of names, such as [['A', 'B'], ['C', 'D']]; got {grid!r}.")
    return [list(r) for r in grid]


def _needs_key(evoked: Any) -> bool:
    return isinstance(evoked, Mapping) and len(evoked) > 1


def _normalize_window(first: Any, component: str | None) -> tuple[float, float, str]:
    """Return ``(tmin_ms, tmax_ms, comp_name)`` of one window."""
    if first is None:
        raise ValueError("plot_erp_combo requires window=(tmin_s, tmax_s) or windows=[(tmin_s, tmax_s, name)].")
    if isinstance(first, str) or len(first) not in (2, 3):
        raise ValueError("A window must be (tmin, tmax) or (tmin, tmax, name).")
    lo, hi, name = float(first[0]), float(first[1]), str(first[2]) if len(first) == 3 else component or ""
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
        raise ValueError(
            "bp.erp.waveform_topomap() expects a non-empty dict of {group: {cond: Evoked}} or {cond: Evoked}."
        )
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
        groups = [""]
        conds = list(data.keys())
        ev_map = {("", c): data[c] for c in conds}

    ref_ev = ev_map[(groups[0], conds[0])]
    info = ref_ev.info
    ms = np.asarray(ref_ev.times, dtype=float) * 1000.0
    return groups, conds, ev_map, info, ms


def full_rows(n: int) -> int:
    """Rows for ``n`` equal panels with no empty cell, never taller than wide: 4 is 2 by 2, 6 is 2 by 3, 5 one row."""
    return max(r for r in range(1, math.isqrt(n) + 1) if n % r == 0)


def map_rows(names: Sequence[str]) -> int:
    """Rows for one map per condition: with crossed factors one row per level of the first, if that is not too tall."""
    parts = factors_of(names)
    n_first = len({p[0] for p in parts}) if parts else 0
    crossed = n_first and len(parts) % n_first == 0 and n_first <= len(parts) // n_first
    return n_first if crossed else full_rows(len(names))


def plot_erp_combo(
    data: Any,
    *,
    picks: Sequence[str] | str | None = None,
    window: tuple[float, float] | None = None,
    windows: Sequence[tuple[Any, ...]] | None = None,
    component: str | None = None,
    map_placement: str | None = None,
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
) -> Display:
    """Declarative ERP + topomap combo figure composed via ``compose_mosaic`` (v2 R1–R4)."""
    if figsize is not None:
        raise ValueError(
            "figsize= has no effect on waveform_topomap: its panels set the size. Use max width in a mosaic."
        )
    from matplotlib.colors import Normalize

    from .. import erp as _erp
    from .. import topo as _topo
    from .._compose import ColorGuide
    from .topomap import banded_cmap
    from .._house import data_ylim, room_for_names
    from .._parts import part_looks
    from ..mosaic import (
        compose_mosaic,
        panel_spec,
        place_inset_topomaps,
        shared_rounded_vlim,
        topo_grid_panel_spec,
        topo_maps_panel_spec,
    )

    if map_placement not in (None, "side", "below", "inset"):
        raise ValueError(f"map_placement must be 'side', 'below' or 'inset'; got {map_placement!r}.")
    groups, conds, ev_map, info, ms = _normalize_erp_combo_data(data)
    wins = [_normalize_window(w, component) for w in ([window] if windows is None else windows)]
    if not wins:
        raise ValueError("windows= is empty; it needs at least one (tmin, tmax) or (tmin, tmax, name).")
    if len(wins) > 1 and map_placement == "inset":
        raise ValueError(
            "map_placement='inset' has room for the maps of one window; use 'side' or 'below' for several."
        )
    comp_name = wins[0][2]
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
    w_masks = [_sample_mask(ms, lo, hi) for lo, hi, _ in wins]
    for (lo, hi, _), w_mask in zip(wins, w_masks):
        if not w_mask.any():
            raise ValueError(f"Window [{lo}, {hi}] ms contains no samples.")

    c_lab = {c: (cond_labels[c] if cond_labels and c in cond_labels else c) for c in conds}
    g_lab = {g: (group_labels[g] if group_labels and g in group_labels else g) for g in groups}

    use_overlay = overlay or ("groups" if map_placement == "inset" and len(groups) > 1 else "conditions")
    if use_overlay == "conditions":
        panels_meta = [(g, g_lab[g]) for g in groups]
        lines = [(c, c_lab[c]) for c in conds]
        get_ev = lambda p, l: ev_map[(p, l)]
    else:
        panels_meta = [(c, c_lab[c]) for c in conds]
        lines = [(g, g_lab[g]) for g in groups]
        get_ev = lambda p, l: ev_map[(l, p)]

    stats: dict[tuple[str, str], tuple[np.ndarray, np.ndarray | None]] = {}
    topo: dict[tuple[str, str], list[np.ndarray]] = {}  # one map per window
    for p, _ in panels_meta:
        for l, _ in lines:
            ev = get_ev(p, l)
            arr_uv = np.asarray(ev.data, dtype=float) * 1e6
            stats[(p, l)] = (arr_uv[roi_idx][:, t_mask].mean(axis=0), None)
            topo[(p, l)] = [arr_uv[:, w_mask].mean(axis=1) for w_mask in w_masks]

    # Step 0: unified symmetric rounded vlim before drawing any panel
    vlim_shared = shared_rounded_vlim([m for maps in topo.values() for m in maps], info)
    win_arg = [(lo / 1000.0, hi / 1000.0, *([name] if name else [])) for lo, hi, name in wins]
    times_s = ms[t_mask] / 1000.0

    names_c = shown(n for _, n in lines)
    heads = [f"{name}\n{lo:g}–{hi:g} ms".strip() for lo, hi, name in wins]
    tok = COMPOSE_CELL_MM["erp_combo_side"]
    if map_placement is None:  # a block as high as the waveform goes beside it, a wide one below
        fits = (
            tok["wave"][0] + len(wins) * (tok["topo_head"] + tok["topo_col_gap"]) < 135.0
        )  # leaves room for the names
        map_placement = "side" if len(lines) in ((1, 2, 4) if len(wins) == 1 else (2,)) and fits else "below"
    if map_placement != "inset":
        lost = [n for n, v in (("axes_style", axes_style), ("grid", grid)) if v is not None]
        if lost:
            raise ValueError(f"{', '.join(lost)} has no effect here; it belongs to map_placement='inset'.")
        below = map_placement == "below"
        wave_w, wave_h = tok["wave"]
        d_topo, col_gap = float(tok["topo_head"]), float(tok["topo_col_gap"])
        nrow_t = 2 if len(lines) == 2 and not below else map_rows([n for _, n in lines])  # two: high as the waveform
        ncol_t = len(lines) // nrow_t
        table = len(wins) > 1  # a row per condition and a column per window, in the order of the time axis
        if table:
            nrow_t, ncol_t = len(lines), len(wins)
        above = [part for h in heads for part in h.split("\n")]
        widest = name_width_mm(above, active.title_size) if table else name_width_mm(names_c)
        col_gap = max(col_gap, widest + 1.0 - d_topo)  # names must not touch
        if below:  # maps and waveform share both edges; the waveform widens before the heads shrink
            wave_w = max(wave_w, ncol_t * d_topo + (ncol_t - 1) * col_gap)
            col_gap = (wave_w - ncol_t * d_topo) / max(1, ncol_t - 1)
        wave_sz = (wave_w, wave_h)
        ylim_shared = data_ylim(stats, wave_sz[1] * 72.0 / 25.4, negative_up)
        if not is_legacy:
            curves, panel_pt = np.array([m for m, _ in stats.values()]), [v * 72.0 / 25.4 for v in wave_sz]
            ylim_shared = room_for_names(
                ylim_shared, times_s, curves.min(0), curves.max(0), win_arg, active.title_size, panel_pt, negative_up
            )
        n_panels = len(panels_meta)
        win_hdr = heads[0].replace("\n", "  ")

        # Legend row sits under the first waveform; each head group has its own colorbar.
        if not below:
            layout = [[f"wf_{r}", f"topo_{r}", f"cbar:{r}"] for r in range(n_panels)]
            layout.insert(1, ["legend", ".", "."])
        elif n_panels * (wave_w + 14.0) <= LAYOUT_TOKENS.max_fig_width_mm:  # 14 mm: tick and axis labels
            layout = [
                [*(f"wf_{r}" for r in range(n_panels)), "."],
                [*["legend"] * n_panels, "."],
                [*(f"topo_{r}" for r in range(n_panels)), "cbar:0"],
            ]
        else:
            layout = [row for r in range(n_panels) for row in ([f"wf_{r}", "."], [f"topo_{r}", f"cbar:{r}"])]
            layout.insert(1, ["legend", "."])

        panel_specs: dict[Any, Any] = {}
        for r_i, (p, plabel) in enumerate(panels_meta):
            series_dict = {lab: get_ev(p, l) for l, lab in lines}

            def _make_wf(sd=series_dict, lbl=plabel):
                def _draw(ax):
                    disp = _erp.plot(
                        sd,
                        picks=roi_names,
                        windows=win_arg,
                        colors=colors,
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

            if table:
                panel_specs[f"topo_{r_i}"] = topo_grid_panel_spec(
                    [
                        partial(
                            _topo.plot,
                            m,
                            info=info,
                            unit="µV",
                            vlim=vlim_shared,
                            cmap=use_cmap,
                            label=heads[j] if i == 0 else None,
                            row_label=names_c[i] if j == 0 else None,
                            **({"name_size": active.title_size, "name_weight": "bold"} if i == 0 or j == 0 else {}),
                            **({"name_loc": "above"} if i == 0 else {}),
                            style=style,
                        )
                        for i, (l, _) in enumerate(lines)
                        for j, m in enumerate(topo[(p, l)])
                    ],
                    nrow=nrow_t,
                    ncol=ncol_t,
                    diameter_mm=d_topo,
                    col_gap_mm=col_gap,
                    row_gap_mm=float(tok["topo_row_gap"]),
                    flush=below,
                )
                if below:  # the name of the first column starts left of the panel edge, where the letter is
                    lines_up = max(h.count("\n") + 1 for h in heads)
                    panel_specs[f"topo_{r_i}"].meta["letter_up"] = 1.25 * lines_up * active.title_size
                continue
            panel_specs[f"topo_{r_i}"] = topo_maps_panel_spec(
                [topo[(p, l)][0] for l, _ in lines],
                info,
                labels=names_c,
                vlim=vlim_shared,
                cmap=use_cmap,
                nrow=nrow_t,
                diameter_mm=d_topo,
                col_gap_mm=col_gap,
                row_gap_mm=float(tok["topo_row_gap"]),
                group_header=win_hdr,
                flush=below,
                middle=len(lines) == 1,
                style=style,
            )

        two_rows = 2 * d_topo + float(tok["topo_row_gap"])
        return compose_mosaic(
            layout,
            panel_specs,
            # a bar never grows past the two rows it has beside a waveform
            cbar_height_by_group={f"cbar:{r}": 0.85 * two_rows for r in range(n_panels)} if nrow_t > 2 else None,
            legend_ncol=max(
                ncol_t, min(len(lines), 2)
            ),  # the key reads like the maps: same rows, same order, no short row
            style=style,
            kind="erp_combo",
            legend_inside=True,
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
        rows = _grid_rows(grid)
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
            ):
                def _draw(ax):
                    # Omit full-height axvspan on inset panels (matches signed baseline; keeps bottom-right clear).
                    disp = _erp.plot(
                        sd,
                        picks=roi_names,
                        windows=None,
                        colors=colors,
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
                    [topo[(key, l)][0] for l, _ in lines],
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
        cmap=use_cmap
        if active.name == "legacy"
        else banded_cmap(use_cmap, part_looks("topomap", active)("image")["steps"]),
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
        outer_labels="" if is_legacy else "xy",  # all panels share both scales
        style=style,
        kind="erp_combo",
        legend_inside=True,
    )


def plot_microstate_states(
    data: Any,
    centers: Any,
    *,
    info: Any = None,
    cond_labels: Mapping[str, str] | None = None,
    grid: Sequence[Sequence[str]] | None = None,
    window_ms: tuple[float, float] = (0.0, 800.0),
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
    c_lab = {c: (cond_labels or {}).get(c, s) for c, s in zip(cond_keys, shown(cond_keys))}
    sens = polarity == "sensitive"

    labels_by_cond = {}
    data_by_cond = {}
    for ck in cond_keys:
        x_uv = np.asarray(ev_map[ck].data, dtype=float) * 1e6
        data_by_cond[ck] = x_uv[:, w_mask]
        idx_lab = segment(x_uv[:, w_mask], c_mat, use_info["sfreq"], min_segment_ms, sens)
        labels_by_cond[ck] = [use_slabels[int(v)] for v in idx_lab]

    if grid is not None:
        rows = _grid_rows(grid)
    else:
        ncol = min(3, max(1, len(cond_keys) // full_rows(len(cond_keys))))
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
            partial(
                _ms.plot,
                c_mat,
                kind="templates",
                info=use_info,
                labels=use_slabels,
                colors=use_colors,
                vlim=vlim_map,
                cmap=use_cmap,
                frame_lw=0.9,
                style=style,
            ),
            n_templates=k,
            diameter_mm=float(tok["template"]),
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
                            butterfly_color=active.butterfly_color,
                            butterfly_alpha=0.5,
                            butterfly_lw=0.4,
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
    from ..mosaic import compose_mosaic, topo_panel_spec

    tok = COMPOSE_CELL_MM["topo_table"]
    if not isinstance(data, Mapping) or not data:
        raise ValueError("bp.topo.topomap(components=...) expects a non-empty {cond_key: Evoked} mapping.")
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

    vlim_main, cmap_main = scale_for([vals[i][j] for i in range(n_main) for j in range(ncmp)], use_info, use_cmap)
    vlim_diff, cmap_diff = (
        scale_for([vals[i][j] for i in range(n_main, nr) for j in range(ncmp)], use_info, use_cmap)
        if diffs
        else (vlim_main, cmap_main)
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

            cell = partial(
                _topo.plot,
                vals[i][j],
                info=use_info,
                unit="µV",
                vlim=vl,
                cmap=cm,
                label=hdr,
                **({} if hdr is None else {"name_loc": "above", "name_weight": "bold"}),
                row_label=lbl_b,
                diameter_mm=d_cell,
                quantity=qty,
                style=style,
            )
            panel_specs[slot_key] = topo_panel_spec(cell, diameter_mm=d_cell, quantity=qty)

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
    from ..mosaic import compose_mosaic, topo_panel_spec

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
        vlim, cmap = scale_for(vals, use_info, cmap, style)

    use_labels = list(labels) if labels is not None else [f"{t * 1000:g} ms" for t in t_list]
    d_cell = float(tok["topo_head"])
    layout = [[f"t_{i}" for i in range(n)] + ["cbar"]]
    panel_specs = {}
    for i, (t, lab) in enumerate(zip(t_list, use_labels)):
        draw = partial(
            _topo.plot,
            data,
            info=info,
            time=t,
            average=average,
            vlim=vlim,
            cmap=cmap,
            label=lab,
            diameter_mm=d_cell,
            quantity="µV",
            style=style,
        )
        panel_specs[f"t_{i}"] = topo_panel_spec(draw, diameter_mm=d_cell, quantity="µV")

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
    disp = compose_mosaic(
        [["erp", "."], ["tfr", "cbar"]] + [["legend", "."]] * _needs_key(evoked),
        {
            "erp": panel_spec(partial(_erp.plot, evoked, picks=picks, windows=windows, style=style), size),
            "tfr": panel_spec(partial(_tfr.plot, tfr, picks=picks, reduce="mean", unit=unit, style=style), size),
        },
        style=style,
        kind="erp_tfr",
        legend_inside=True,
        outer_labels="x",
    )
    stacked = [ax for ax in disp.fig.axes if not hasattr(ax, "_colorbar")]
    start, stop = zip(*(ax.get_xlim() for ax in stacked))
    for ax in stacked:  # the two recordings rarely span the same time; one axis serves both only where they overlap
        ax.set_xlim(max(start), min(stop))
    return disp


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
            kind="raster",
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
                partial(
                    _topo.plot,
                    topo_vec,
                    info=info,
                    unit="t",
                    quantity="t",
                    vlim=vlim,
                    cmap=cmap or active.cmap,
                    label=f"{w_lo * 1000:.0f}–{w_hi * 1000:.0f} ms".replace("-", "−"),
                    diameter_mm=d_topo,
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
        [["source", "wave"]] + [[".", "legend"]] * _needs_key(evoked),
        {
            "source": panel_spec(partial(_source.plot, stc, kind="envelope", style=style), size),
            "wave": panel_spec(partial(_erp.plot, evoked, picks=picks, windows=windows, style=style), size),
        },
        style=style,
        kind="source_wave",
        legend_inside=True,
    )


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

        layout.append([f"tpl_{i}", f"gfp_{i}"])

        maps = partial(
            _ms.plot,
            c_mat,
            kind="templates",
            info=info,
            labels=s_labs,
            colors=colors,
            vlim=vlim,
            cmap=use_cmap,
            frame_lw=0.9,
            style=style,
        )
        gfp = partial(
            _ms.plot,
            x_uv,
            kind="gfp",
            times=t_s,
            unit="uV",
            labels=lab_strs,
            state_order=s_labs,
            state_colors=colors,
            fill_alpha=0.55,
            style=style,
        )
        panel_specs[f"tpl_{i}"] = templates_panel_spec(maps, n_templates=k, diameter_mm=tpl_d, gap_mm=tpl_gap)
        panel_specs[f"gfp_{i}"] = panel_spec(gfp, gfp_sz, title=label.replace("K=", "K = "))

    return compose_mosaic(layout, panel_specs, outer_labels="x", style=style, kind="microstate_compare_grid")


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

    row_w = float(tok["ribbons"][0])
    map_d = min(LAYOUT_TOKENS.topo_row_mm, max(float(tok["template"]), (row_w - (k - 1) * 6.0) / k))
    layout = [["topo"], ["ribbons"]]
    panel_specs = {
        "topo": templates_panel_spec(
            partial(
                _ms.plot,
                c_mat,
                kind="templates",
                info=info,
                labels=s_order,
                colors=colors,
                vlim=vlim,
                cmap=use_cmap,
                frame_lw=0.9,
                style=style,
            ),
            n_templates=k,
            diameter_mm=map_d,
        ),
        "ribbons": panel_spec(
            partial(
                _ms.plot,
                ribbon_rows,
                kind="ribbon",
                times=t_s,
                state_order=s_order,
                state_colors=colors,
                row_labels=s_labs,
                style=style,
            ),
            natural_size_mm=tuple(tok["ribbons"]),
        ),
    }

    return compose_mosaic(layout, panel_specs, style=style, kind="microstate_subject_ribbons")
