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
from functools import partial
from typing import Any

import numpy as np

from .._panels import BLOCK_HEAD_MM, TEMPLATE_BOX, full_rows
from .._design import shown
from .._display import Display
from .._slide_helpers import STATE_COLOURS, segment, without_bads
from .._style import resolve_style
from .._guides import round_symmetric_limit
from .._tokens import COMPOSE_CELL_MM


def _sample_mask(ms: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (ms >= lo - 1e-3) & (ms <= hi + 1e-3)


def _grid_rows(grid: Any) -> list[list[str]]:
    if not isinstance(grid, (list, tuple)) or not all(isinstance(r, (list, tuple)) for r in grid):
        raise ValueError(f"grid= takes rows of names, such as [['A', 'B'], ['C', 'D']]; got {grid!r}.")
    return [list(r) for r in grid]


def _normalize_window(first: Any, component: str | None) -> tuple[float, float, str]:
    """Return ``(tmin_ms, tmax_ms, comp_name)`` of one window (input in seconds)."""
    if first is None:
        raise ValueError("waveform_topomap requires windows=(tmin_s, tmax_s) or windows=[(tmin_s, tmax_s, name)].")
    if isinstance(first, str) or len(first) not in (2, 3):
        raise ValueError("A window must be (tmin, tmax) or (tmin, tmax, name) in seconds.")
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


def _resolve_combo_roi(ref_ev: Any, info: Any, picks: Any, combine: Any) -> list[str]:
    from .._masks import check_multi_channel_picks, validate_combine

    validate_combine(combine)
    check_multi_channel_picks(ref_ev, picks, combine, caller="bp.erp.waveform_topomap")
    if picks is None:
        return list(info["ch_names"])
    if isinstance(picks, str):
        return list(ref_ev.copy().pick(picks).ch_names) if picks not in info["ch_names"] else [picks]
    return list(picks)


def _combo_xlim_ms(ms: np.ndarray, xlim: Any) -> tuple[float, float]:
    if xlim is None:
        return float(ms[0]), float(ms[-1])
    from .._pipeline import _parse_axis_limits

    lo_s, hi_s = _parse_axis_limits(xlim, "xlim")
    data_span_s = abs(float(ms[-1] - ms[0])) / 1000.0
    req_span_s = abs(hi_s - lo_s)
    if data_span_s > 0 and req_span_s > 20.0 * data_span_s:
        raise ValueError(
            f"xlim=({lo_s:g}, {hi_s:g}) spans {req_span_s:g} s, more than 20x the data time span ({data_span_s:g} s). "
            f"xlim is in seconds; use xlim=({lo_s / 1000:g}, {hi_s / 1000:g})."
        )
    return lo_s * 1000.0, hi_s * 1000.0


def plot_erp_combo(
    data: Any,
    *,
    picks: Sequence[str] | str | None = None,
    combine: Any = None,
    windows: tuple[Any, ...] | Sequence[tuple[Any, ...]] | None = None,
    component: str | None = None,
    map_placement: str | None = None,
    overlay: str | None = None,
    cond_labels: Mapping[str, str] | None = None,
    group_labels: Mapping[str, str] | None = None,
    grid: Sequence[Sequence[str]] | None = None,
    colors: Sequence[str] | None = None,
    linestyles: Sequence[str] | None = None,
    xlim: tuple[float, float] | None = None,
    cmap: str | None = None,
    style: Any = None,
) -> Display:
    """Waveforms and their scalp maps: ``bp.compose`` panels, or maps inside the waveforms (``inset``)."""
    from .. import erp as _erp
    from .. import topo as _topo
    from .._assemble import compose
    from .._masks import normalize_windows

    if map_placement not in (None, "side", "below", "inset"):
        raise ValueError(f"map_placement must be 'side', 'below' or 'inset'; got {map_placement!r}.")
    groups, conds, ev_map, info, ms = _normalize_erp_combo_data(data)
    win_norm = normalize_windows(windows)
    if not win_norm:
        raise ValueError("windows= needs at least one (tmin, tmax) or (tmin, tmax, name) in seconds.")
    wins = [_normalize_window(w, component) for w in win_norm]
    if len(wins) > 1 and map_placement == "inset":
        raise ValueError(
            "map_placement='inset' has room for the maps of one window; use 'side' or 'below' for several."
        )
    comp_name = wins[0][2]
    active = resolve_style(style)
    use_cmap = cmap if cmap is not None else active.cmap
    negative_up = active.polarity == "negative_up"

    roi_names = _resolve_combo_roi(ev_map[(groups[0], conds[0])], info, picks, combine)
    roi_idx = [info["ch_names"].index(ch) for ch in roi_names]

    lo_ms, hi_ms = _combo_xlim_ms(ms, xlim)
    t_mask = _sample_mask(ms, lo_ms, hi_ms)
    for lo, hi, _ in wins:
        w_mask = _sample_mask(ms, lo, hi)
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

    if map_placement != "inset":
        if grid is not None:
            raise ValueError("grid= has no effect here; it belongs to map_placement='inset'.")
        sets = [{lab: get_ev(p, l) for l, lab in lines} for p, _ in panels_meta]
        look = dict(colors=colors, linestyles=linestyles, invert_y=negative_up, xlim=(lo_ms / 1000.0, hi_ms / 1000.0))
        waves = [
            _erp.waveform.panel(s, title=label or None, picks=roi_names, **look)
            for s, (_, label) in zip(sets, panels_meta)
        ]
        spans = [(lo / 1000.0, hi / 1000.0, *([name] if name else [])) for lo, hi, name in wins]
        maps = [_topo.topomap.panel(s, windows=spans if len(spans) > 1 else spans[0], cmap=use_cmap) for s in sets]
        if map_placement is None:  # a block as high as the waveform goes beside it, a larger one below
            beside = len(lines) <= 4 if len(wins) == 1 else len(lines) == 2 and len(wins) <= 4
            map_placement = "side" if beside else "below"
        if map_placement == "side":
            rows = [list(row) for row in zip(waves, maps)]
        elif len(sets) * len(lines) * len(wins) <= 6:
            rows = [waves, maps]
        else:
            rows = [[panel] for row in zip(waves, maps) for panel in row]
        return compose(*rows, style=style)

    from matplotlib.colors import Normalize

    from .._guides import ColorGuide
    from .._house import data_ylim
    from .._parts import part_looks
    from ..mosaic import compose_mosaic, panel_spec, place_inset_topomaps, shared_rounded_vlim
    from .topomap import banded_cmap

    stats: dict[tuple[str, str], tuple[np.ndarray, np.ndarray | None]] = {}
    topo: dict[tuple[str, str], np.ndarray] = {}
    for p, _ in panels_meta:
        for l, _ in lines:
            arr_uv = np.asarray(get_ev(p, l).data, dtype=float) * 1e6
            stats[(p, l)] = (arr_uv[roi_idx][:, t_mask].mean(axis=0), None)
            topo[(p, l)] = arr_uv[:, w_mask].mean(axis=1)
    vlim_shared = shared_rounded_vlim(list(topo.values()), info)
    times_s = ms[t_mask] / 1000.0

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
                        invert_y=negative_up,
                        group_label=lbl,
                        roi_label=roi_text if first else False,
                        ylim=ylim_shared,
                        compose=True,
                        ax=ax,
                        style=style,
                    )
                    ax.set_xlim(lo_ms / 1000.0, hi_ms / 1000.0)
                    # Enforce exact unified ylim after journal_l_axes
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
                    compose=True,
                    style=style,
                )

    shared_cg = ColorGuide(
        cmap=banded_cmap(use_cmap, part_looks("topomap", active)("image")["steps"]),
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
        outer_labels="xy",  # all panels share both scales
        style=style,
        kind="erp_combo",
        legend_inside=True,
    )


def _first_window_ms(windows: Any) -> tuple[float, float]:
    from .._masks import normalize_windows

    win_norm = normalize_windows(windows)
    if not win_norm or len(win_norm) != 1:
        raise ValueError("windows must be a single (tmin, tmax) pair in seconds.")
    return (float(win_norm[0][0]) * 1000.0, float(win_norm[0][1]) * 1000.0)


def plot_microstate_states(
    data: Any,
    centers: Any,
    *,
    info: Any = None,
    cond_labels: Mapping[str, str] | None = None,
    grid: Sequence[Sequence[str]] | None = None,
    windows: tuple[float, float] = (0.0, 0.8),
    min_segment_ms: float = 30.0,
    polarity: str = "sensitive",
    blocks: Sequence[str] = ("topo", "butterfly", "ribbon"),
    state_labels: Sequence[str] | None = None,
    reference: Any = None,
    correlation: bool = False,
    layout: str = "side",
    colors: Sequence[str] | None = None,
    cmap: str | None = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Templates above the channels, GFP and state ribbon of each condition.

    ``centers`` is one set of templates, or ``{condition: templates}``: then each condition is a row with its own maps,
    such as averages of 1, 2, 4 and 8 trials. ``reference`` is a set of templates that gives these states their order;
    ``correlation=True`` writes the correlation with it below each map. ``layout="stacked"`` puts the maps of a row close above its GFP instead of
    beside it. ``windows`` is ``(tmin, tmax)`` in seconds.
    """
    from .. import microstate as _ms
    from ..mosaic import (
        compose_mosaic,
        panel_spec,
        shared_rounded_vlim,
        stack_panel_spec,
        templates_panel_spec,
    )

    window_ms = _first_window_ms(windows)
    tok = COMPOSE_CELL_MM["microstate_states"]
    if isinstance(data, Mapping):
        cond_keys = list(data.keys())
        ev_map = dict(data)
    else:
        cond_keys = ["All"]
        ev_map = {"All": data}

    if layout not in ("side", "stacked"):
        raise ValueError(f"layout must be 'side' or 'stacked'; got {layout!r}.")
    if isinstance(centers, Mapping):
        if set(centers) != set(ev_map):
            raise ValueError(f"centers= needs one set of templates per condition: {cond_keys}; got {list(centers)}.")
        lost = {"state_labels": state_labels, "colors": colors, "grid": grid}
        if lost := [n for n, v in lost.items() if v is not None]:
            raise ValueError(f"{', '.join(lost)} has no effect when each condition has its own templates.")
        return _plot_states_by_row(
            {(cond_labels or {}).get(c, s): ev_map[c] for c, s in zip(cond_keys, shown(cond_keys))},
            {(cond_labels or {}).get(c, s): centers[c] for c, s in zip(cond_keys, shown(cond_keys))},
            reference=reference,
            correlation=correlation,
            window_ms=window_ms,
            min_segment_ms=min_segment_ms,
            sensitive=polarity == "sensitive",
            stacked=layout == "stacked",
            cmap=cmap if cmap is not None else resolve_style(style).cmap,
            style=style,
        )
    if correlation:
        raise ValueError(
            "correlation= is for conditions with their own templates; give centers={condition: templates}."
        )
    if layout != "side":
        raise ValueError("layout= arranges conditions with their own templates; give centers={condition: templates}.")
    if reference is not None:
        raise ValueError(
            "reference= orders templates that differ between conditions; give centers={condition: templates}."
        )

    ref_ev = ev_map[cond_keys[0]]
    raw_info = info if info is not None else ref_ev.info
    c_mat, use_info = without_bads(centers, raw_info)
    ms = np.asarray(ref_ev.times, dtype=float) * 1000.0
    lo_ms, hi_ms = float(window_ms[0]), float(window_ms[1])
    w_mask = _sample_mask(ms, lo_ms, hi_ms)
    if w_mask.sum() < 2:
        raise ValueError(f"windows {windows} lies outside data range ({ms[0] / 1000:g}–{ms[-1] / 1000:g} s).")
    t_s = ms[w_mask] / 1000.0

    c_mat = np.asarray(c_mat, dtype=float)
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
        x_uv = without_bads(np.asarray(ev_map[ck].data, dtype=float).T, raw_info)[0].T * 1e6
        data_by_cond[ck] = x_uv[:, w_mask]
        idx_lab = segment(x_uv[:, w_mask], c_mat, use_info["sfreq"], min_segment_ms, sens)
        labels_by_cond[ck] = [use_slabels[int(v)] for v in idx_lab]

    if grid is not None:
        rows = _grid_rows(grid)
    else:
        ncol = min(3, max(1, len(cond_keys) // full_rows(len(cond_keys))))
        rows = [cond_keys[i : i + ncol] for i in range(0, len(cond_keys), ncol)]
    r_cnt, c_cnt = len(rows), max(len(r) for r in rows)

    # Small maps, close together; a lone plot is as wide as they are
    gfp_sz, rib_sz = tuple(tok["gfp"]), tuple(tok["ribbon"])
    d_map, gaps, between = TEMPLATE_BOX * BLOCK_HEAD_MM, 4.0 * (k - 1), 8.3
    if "topo" in blocks:
        room = c_cnt * gfp_sz[0] + (c_cnt - 1) * between
        d_map = max(14.0, min(d_map, (room - gaps) / k)) if c_cnt > 1 else d_map
        plot_w = max(gfp_sz[0], (k * d_map + gaps - (c_cnt - 1) * between) / c_cnt)
        gfp_sz, rib_sz = (plot_w, gfp_sz[1]), (plot_w, rib_sz[1])

    has_topo = "topo" in blocks
    has_ribbon = "ribbon" in blocks
    vlim_map = shared_rounded_vlim(c_mat, use_info)
    ylim = (
        1.08 * min(float(x.min()) for x in data_by_cond.values()),
        1.08 * max(float(x.max()) for x in data_by_cond.values()),
    )

    mosaic: list[list[str]] = []
    panel_specs: dict[Any, Any] = {}
    if has_topo:
        mosaic.append(["topo"] * c_cnt)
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
            diameter_mm=d_map,
        )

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
                    panel_specs[ckey] = panel_spec(_make_gfp(), natural_size_mm=gfp_sz, title=c_lab[ck])
            else:
                row_keys.append(".")
        mosaic.append(row_keys)

    return compose_mosaic(mosaic, panel_specs, style=style, kind="microstate_states")


def plot_topo_table(
    data: Mapping[str, Any],
    components: Sequence[Any],
    *,
    cond_labels: Mapping[str, str] | None = None,
    differences: Sequence[tuple[str, str]] | None = None,
    cmap: str | None = None,
    style: Any = None,
) -> Display:
    """Scalp maps with a row per condition or difference and a column per component, all on one colour scale."""
    from .. import topo as _topo
    from .._assemble import compose

    if not isinstance(data, Mapping) or not data:
        raise ValueError("bp.topo.topomap(components=...) expects a non-empty {cond_key: Evoked} mapping.")
    names = {c: (cond_labels or {}).get(c, c) for c in data}
    rows = {names[c]: ev for c, ev in data.items()}
    for a, b in differences or ():
        rows[f"{names[a]} − {names[b]}"] = data[a].copy()
        rows[f"{names[a]} − {names[b]}"].data -= data[b].data
    spans = []
    for comp in components:
        name, *span = [comp[k] for k in ("name", "tmin_ms", "tmax_ms")] if isinstance(comp, Mapping) else comp
        start, stop = map(float, span)
        in_ms = isinstance(comp, Mapping) or max(abs(start), abs(stop)) > 10.0
        spans.append((start / 1000, stop / 1000, name) if in_ms else (start, stop, name))
    return compose([_topo.topomap.panel(rows, windows=spans, **({"cmap": cmap} if cmap else {}))], style=style)


def plot_erpimage_waveform(
    data: Any,
    *,
    times: Any = None,
    picks: Any = None,
    combine: Any = None,
    unit: str | None = None,
    sort_by: Any = None,
    time_unit: str = "ms",
    erp_split: str = "all",
    ci: Any = False,
    xlabel: str | None = None,
    style: Any = None,
    **image: Any,
) -> Display:
    """The trials as rows of colour, and below them their average on the same time axis.

    ``erp_split="extremes"`` averages the first and the last fifth of the trials in the order of ``sort_by``;
    ``ci`` shades an uncertainty band (``False``/``None`` none, ``True``/``0.95`` 95% CI, ``"se"`` SE).
    """
    from .. import erp as _erp
    from .._adapters import extract_epochs_matrix
    from .._masks import ci_caption_text, ci_half_width, parse_ci_spec
    from .._page import compose_mosaic
    from .._compose import panel_spec

    if erp_split not in ("all", "extremes"):
        raise ValueError(f"erp_split must be 'all' or 'extremes'; got {erp_split!r}.")
    trials, t = extract_epochs_matrix(data, times=times, picks=picks, unit=unit, combine=combine)
    if sort_by is not None:
        trials = trials[np.argsort(np.asarray(sort_by, dtype=float).ravel())]
    split = erp_split == "extremes" and len(trials) >= 5
    fifth = max(1, round(0.2 * len(trials)))
    groups = {"Fast 20%": trials[:fifth], "Slow 20%": trials[-fifth:]} if split else {"": trials}
    no_unit = unit in ("a.u.", "au")
    ci_kind, _ = parse_ci_spec(ci)
    band_arr = (
        np.array([ci_half_width(g, ci) for g in groups.values()])
        if ci_kind in ("se", "ci") and fifth > 1
        else (ci if ci_kind == "precomputed" else None)
    )
    band_lbl = ci_caption_text(ci) if ci_kind in ("se", "ci") and fifth > 1 else None

    def draw_image(ax):
        out = _erp.erpimage(
            data,
            times=times,
            picks=picks,
            combine=combine,
            unit=unit,
            sort_by=sort_by,
            time_unit=time_unit,
            ax=ax,
            style=style,
            **image,
        )
        ax.tick_params(axis="x", labelbottom=False)
        ax.set_xlabel("")
        return out

    draw_average = partial(
        _erp.waveform,
        np.array([g.mean(0) for g in groups.values()]),
        times=t,
        unit="uV",
        labels=list(groups) if split else None,
        ci=band_arr,
        band_label=band_lbl,
        time_unit=time_unit,
        style=style,
        **({"ylabel": "Amplitude (a.u.)"} if no_unit else {}),
        **({"xlabel": xlabel} if xlabel else {}),
    )
    bar = image.get("colorbar") is not False
    out = compose_mosaic(
        [["image", *["cbar"] * bar], ["erp", *["."] * bar], *([["legend"] * (1 + bar)] if split else [])],
        {"image": panel_spec(draw_image, (61.0, 40.0)), "erp": panel_spec(draw_average, (61.0, 27.0))},
        panel_gap_mm=2.5,
        label_panels=False,
        legend_inside=True,
        style=style,
    )
    axes = {k: placed[0] for k, placed in out.fig._brainplot_compose_slots.items()}
    axes |= {"cbar": ax for ax in out.fig.axes if hasattr(ax, "_colorbar")}
    return Display(out.fig, axes, kind="erp_image")


def plot_erp_tfr(
    evoked: Any,
    tfr: Any,
    *,
    picks: Sequence[str] | str | None = None,
    windows: Sequence[tuple[Any, ...]] | None = None,
    baseline: tuple[float | None, float | None] | None = None,
    mode: str | None = None,
    force: bool = False,
    unit: str | None = None,
    style: Any = None,
) -> Display:
    """Stacked ERP waveform + TFR power spectrogram sharing the time axis."""
    from .. import erp as _erp
    from .. import tfr as _tfr
    from .._assemble import compose

    tfr_kw: dict[str, Any] = {"picks": picks, "combine": "mean", "unit": unit}
    if baseline is not None:
        tfr_kw["baseline"] = baseline
    if mode is not None:
        tfr_kw["mode"] = mode
    if force:
        tfr_kw["force"] = force
    disp = compose(
        [_erp.waveform.panel(evoked, picks=picks, windows=windows)],
        [_tfr.tfr.panel(tfr, **tfr_kw)],
        style=style,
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
    info: Any,
    ch_names: Sequence[str] | None = None,
    windows: tuple[float, float] | Sequence[tuple[float, float]] | None = None,
    mask: Any = None,
    alpha: float = 0.05,
    vlim: tuple[float, float] | None = None,
    cmap: str | None = None,
    style: Any = None,
) -> Display:
    """Cluster-permutation raster (left) + mean statistic topomap (right) via mosaic.

    When ``info=`` is supplied, ``ch_names`` is optional and MNE ``(n_times, n_channels)`` arrays
    are transposed automatically whenever ``n_times != n_channels``. When both dimensions are equal,
    ``(n_channels, n_times)`` orientation is assumed.
    """
    from .. import stats as _stats
    from .. import topo as _topo
    from .._assemble import compose
    from .._masks import normalize_windows, orient_channel_time, resolve_mask
    from .._panels import panel_maker
    from .._parts import note
    from ._axes import house_font

    active = resolve_style(style)
    ts = np.asarray(times, dtype=float)
    arr, resolved_ch, transposed = orient_channel_time(stat_data, times=ts, ch_names=ch_names, info=info)
    if resolved_ch is None:
        raise ValueError("raster_topomap requires info= (or ch_names=).")
    sig_bool, mask_note = (
        resolve_mask(mask, expected_shape=arr.shape, times=ts, alpha=alpha, allow_transpose=True, transposed=transposed)
        if mask is not None
        else (None, None)
    )
    if info is not None and info.get("bads") and arr.shape[0] == len(info["ch_names"]):
        from .._slide_helpers import without_bads

        bads = set(info["bads"])
        good = [i for i, name in enumerate(info["ch_names"]) if name not in bads]
        orig_info = info
        trimmed, info = without_bads(arr.T, orig_info)
        arr = trimmed.T
        if sig_bool is not None:
            sig_bool = without_bads(sig_bool.T, orig_info)[0].T.astype(bool)
        resolved_ch = [resolved_ch[i] for i in good]
    if vlim is None:
        vmax = round_symmetric_limit(max(float(np.nanmax(np.abs(arr))), 1e-6))
        vlim = (-vmax, vmax)
    win_norm = normalize_windows(windows)
    if not win_norm:
        if sig_bool is not None and np.any(sig_bool):
            t_idx = np.where(sig_bool.any(axis=0))[0]
            w_lo, w_hi = float(ts[t_idx[0]]), float(ts[t_idx[-1]])
        else:
            w_lo, w_hi = float(ts[len(ts) // 2]), float(ts[-1])
    else:
        w_lo, w_hi = float(win_norm[0][0]), float(win_norm[0][1])
    w_mask = (ts >= w_lo - 1e-9) & (ts <= w_hi + 1e-9)
    topo_vec = np.nanmean(arr[:, w_mask], axis=1)

    ch = [str(c) for c in resolved_ch]
    stride = max(1, int(np.ceil(len(ch) / 14)))

    def _raster(ax):
        disp = _stats.plot(
            arr,
            kind="raster",
            times=ts,
            ch_names=ch,
            mask=sig_bool,
            windows=(w_lo, w_hi),
            vlim=vlim,
            cmap=cmap,
            compose=True,
            ax=ax,
            style=style,
        )
        keep = np.arange(0, len(ch), stride)
        ax.set_yticks(keep, [ch[k] for k in keep], fontproperties=house_font(active.tick_size), color=active.ink)
        return disp

    span = f"{w_lo * 1000:.0f}–{w_hi * 1000:.0f} ms".replace("-", "−")
    out = compose(
        [
            panel_maker("stats.raster", _raster)(size=(66.0, 44.0)),
            _topo.topomap.panel(topo_vec, info=info, unit="t", vlim=vlim, cmap=cmap or active.cmap, title=span),
        ],
        style=style,
    )
    if mask_note is not None:
        note(mask_note)
        if out.caption() is None:
            out.caption(mask_note)
    return out


def plot_source_wave(
    stc: Any,
    evoked: Any,
    *,
    picks: Sequence[str] | str | None = None,
    windows: Sequence[tuple[Any, ...]] | None = None,
    style: Any = None,
) -> Display:
    """Source-space envelope (left) + sensor-space ROI ERP waveform (right) via mosaic."""
    from .. import erp as _erp
    from .. import source as _source
    from .._assemble import compose

    return compose(
        [_source.envelope.panel(stc), _erp.waveform.panel(evoked, picks=picks, windows=windows)], style=style
    )


def match_states(centers: Any, reference: Any, sensitive: bool) -> tuple[np.ndarray, list[int], list[float] | None]:
    """Unit templates, the number of each state and its r with ``reference``.

    With a reference the states take the order and the numbers of its best one-to-one matches; others come after.
    """
    from scipy.optimize import linear_sum_assignment

    def unit(m: Any) -> np.ndarray:
        m = np.atleast_2d(np.asarray(m, dtype=float))
        m = m - m.mean(axis=1, keepdims=True)
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)

    c = unit(centers)
    if reference is None:
        return c, list(range(len(c))), None
    corr = unit(reference) @ c.T
    ref, own = linear_sum_assignment(-corr if sensitive else -np.abs(corr))
    rest = [i for i in range(len(c)) if i not in own]
    number = [*map(int, ref), *range(len(corr), len(corr) + len(rest))]
    return c[[*own, *rest]], number, [*corr[ref, own], *(float("nan") for _ in rest)]


def number_states(
    solutions: Mapping[Any, Any], reference: Any, sensitive: bool
) -> dict[Any, tuple[np.ndarray, list[int], list[float] | None]]:
    """``match_states`` for several solutions: the same map has the same number in all of them.

    Without a reference the smallest solution numbers its states first, and larger ones add theirs.
    """
    if reference is not None:
        return {n: match_states(c, reference, sensitive) for n, c in solutions.items()}
    known, out = None, {}
    for name in sorted(solutions, key=lambda n: len(np.atleast_2d(solutions[n]))):
        c, number, _ = match_states(solutions[name], known, sensitive)
        new = [i for i, k in enumerate(number) if known is None or k >= len(known)]
        known = c if known is None else np.vstack([known, c[new]])
        out[name] = c, number, None
    return {n: out[n] for n in solutions}


def _back_fit(
    x_uv: np.ndarray, c: np.ndarray, names: list[str], sfreq: float, min_ms: float, sensitive: bool
) -> tuple[np.ndarray, float]:
    """The state of every sample, and the variance the states explain."""
    lab = np.asarray(segment(x_uv, c, sfreq, min_ms, sensitive), dtype=int)
    u = x_uv - x_uv.mean(axis=0)
    return np.array(names)[lab], float(((u * c[lab].T).sum(axis=0) ** 2).sum() / (u**2).sum())


def r_text(r: Sequence[float] | None, shown: bool) -> list[str] | None:
    """What stands below the maps: nothing, or the correlation with the reference."""
    if not shown:
        return None
    if r is None:
        raise ValueError("correlation=True needs reference=, the templates to correlate with.")
    return ["" if np.isnan(v) else f"r = {v:.2f}".replace("-", "−") for v in r]


def plot_microstate_compare_grid(
    evoked: Any,
    templates_by_method: Mapping[str, Any],
    *,
    reference: Any = None,
    correlation: bool = False,
    windows: tuple[float, float] = (0.0, 1.0),
    min_segment_ms: float = 30.0,
    polarity: str = "sensitive",
    cmap: str | None = None,
    style: Any = None,
) -> Display:
    """One cell per solution: its templates above the GFP coloured by them, with the variance they explain.

    ``evoked`` is one recording, or one per solution under the same names. ``reference`` is a set of templates that
    gives the states their order; ``correlation=True`` writes the correlation with it below each map. ``windows`` is
    ``(tmin, tmax)`` in seconds.
    """
    from .. import microstate as _ms
    from ..mosaic import compose_mosaic, panel_spec, shared_rounded_vlim, templates_panel_spec

    window_ms = _first_window_ms(windows)

    methods = list(templates_by_method)
    if not methods:
        raise ValueError("templates_by_method must be a non-empty {label: centers} mapping.")
    evokeds = dict(evoked) if isinstance(evoked, Mapping) else dict.fromkeys(methods, evoked)
    if missing := set(methods) - set(evokeds):
        raise ValueError(f"no recording for {sorted(missing)}; give one Evoked, or one under each name.")
    tok = COMPOSE_CELL_MM["microstate_compare_grid"]
    use_cmap = cmap if cmap is not None else resolve_style(style).cmap
    raw_info = evokeds[methods[0]].info
    ms = np.asarray(evokeds[methods[0]].times, dtype=float) * 1000.0
    w_mask = _sample_mask(ms, float(window_ms[0]), float(window_ms[1]))
    sens = polarity == "sensitive"
    x = {m: without_bads(np.asarray(evokeds[m].data, dtype=float).T, raw_info)[0].T[:, w_mask] * 1e6 for m in methods}
    clean_templates = {}
    info = raw_info
    for m in methods:
        clean_templates[m], info = without_bads(templates_by_method[m], raw_info)
    ref_clean = without_bads(reference, raw_info)[0] if reference is not None else None
    fits = {}
    for m, (c, number, r) in number_states(clean_templates, ref_clean, sens).items():
        names = [f"S{i + 1}" for i in number]
        fits[m] = c, names, *_back_fit(x[m], c, names, info["sfreq"], min_segment_ms, sens), r
    vlim = shared_rounded_vlim(np.concatenate([fits[m][0] for m in methods]), info)
    top = 1.2 * max(float(v.std(axis=0).max()) for v in x.values())  # room for the GEV

    n = len(methods)
    ncol = next((c for c in (3, 2) if n % c == 0), min(n, 3))
    width, height = tok["gfp_narrow" if ncol == 3 else "gfp"]
    k = max(len(fits[m][0]) for m in methods)
    gap = float(tok["template_gap"])
    d_map = min(float(tok["template"]), (width - (k - 1) * gap) / k)
    layout: list[list[str]] = []
    specs: dict[Any, Any] = {}
    for r in range(0, n, ncol):
        cells = [str(i) if i < n else None for i in range(r, r + ncol)]
        layout += [[f"{kind}_{i}" if i else "." for i in cells] for kind in ("tpl", "gfp")]
    for i, m in enumerate(methods):
        c, names, seq, gev, corr = fits[m]
        colors = [STATE_COLOURS[(int(n[1:]) - 1) % len(STATE_COLOURS)] for n in names]
        look = dict(
            info=info, labels=names, sub_labels=r_text(corr, correlation), colors=colors, vlim=vlim, cmap=use_cmap
        )
        specs[f"tpl_{i}"] = templates_panel_spec(
            partial(_ms.plot, c, kind="templates", style=style, **look),
            n_templates=len(c),
            diameter_mm=d_map,
            title=m.replace("K=", "K = "),
        )
        states = dict(labels=seq, state_order=names, state_colors=colors, fill_alpha=0.55)
        gfp = partial(
            _ms.plot, x[m], kind="gfp", times=ms[w_mask] / 1000.0, unit="uV", ylim=(0.0, top), gev=gev, **states
        )
        specs[f"gfp_{i}"] = panel_spec(partial(gfp, style=style), (width, height), label_panel=False)
    return compose_mosaic(layout, specs, outer_labels="xy", style=style, kind="microstate_compare_grid")


def _plot_states_by_row(
    evokeds: Mapping[str, Any],
    centers: Mapping[str, Any],
    *,
    reference: Any,
    correlation: bool,
    window_ms: tuple[float, float],
    min_segment_ms: float,
    sensitive: bool,
    stacked: bool,
    cmap: Any,
    style: Any,
) -> Display:
    """A row per recording with templates of its own: maps, GFP, and channels above the ribbon.

    They stand side by side, or ``stacked``: the maps close above the GFP, the channels as high as both.
    """
    from .. import erp as _erp
    from .. import microstate as _ms
    from ..mosaic import compose_mosaic, panel_spec, shared_rounded_vlim, stack_panel_spec, templates_panel_spec

    tok = COMPOSE_CELL_MM["microstate_stacked" if stacked else "microstate_rows"]
    wave_w, wave_h = tok["wave"]
    if stacked and correlation:
        wave_h += float(tok["r"])
    names = list(evokeds)
    raw_info = evokeds[names[0]].info
    ms = np.asarray(evokeds[names[0]].times, dtype=float) * 1000.0
    w_mask = _sample_mask(ms, *map(float, window_ms))
    t_s = ms[w_mask] / 1000.0
    x = {n: without_bads(np.asarray(evokeds[n].data, dtype=float).T, raw_info)[0].T[:, w_mask] * 1e6 for n in names}
    clean_centers = {}
    info = raw_info
    for n in names:
        clean_centers[n], info = without_bads(centers[n], raw_info)
    ref_clean = without_bads(reference, raw_info)[0] if reference is not None else None
    fits = {}
    for n, (c, number, r) in number_states(clean_centers, ref_clean, sensitive).items():
        labels = [f"S{i + 1}" for i in number]
        fits[n] = c, labels, *_back_fit(x[n], c, labels, info["sfreq"], min_segment_ms, sensitive), r
    vlim = shared_rounded_vlim(np.concatenate([f[0] for f in fits.values()]), info)
    top = 1.25 * max(float(v.std(axis=0).max()) for v in x.values())
    amp = 1.08 * max(float(np.abs(v).max()) for v in x.values())

    span = t_s[0], t_s[-1] + 1.0 / info["sfreq"]  # to the end of the last sample
    same = all(f[1] == fits[names[0]][1] for f in fits.values())  # then the first row names the columns of maps
    layout = []
    for i in range(len(names)):
        tpl, gfp, wave = f"tpl_{i}", f"gfp_{i}", f"wave_{i}"
        layout += [[tpl, wave], [gfp, wave]] if stacked else [[tpl, gfp, wave]]
    specs: dict[Any, Any] = {}
    for i, name in enumerate(names):
        c, labels, seq, gev, corr = fits[name]
        colors = [STATE_COLOURS[(int(s[1:]) - 1) % len(STATE_COLOURS)] for s in labels]
        states = dict(state_order=labels, state_colors=colors, style=style)
        last = i == len(names) - 1
        shown_names = [""] * len(c) if same and i else labels
        maps = dict(
            info=info, labels=shown_names, sub_labels=r_text(corr, correlation), colors=colors, vlim=vlim, cmap=cmap
        )
        gap = float(tok["template_gap"])
        d_map = min(float(tok["template"]), (tok["templates_w"] - (len(c) - 1) * gap) / len(c))
        specs[f"tpl_{i}"] = templates_panel_spec(
            partial(_ms.plot, c, kind="templates", style=style, **maps),
            n_templates=len(c),
            diameter_mm=d_map,
            gap_mm=gap,
            title=name,
        )
        power = partial(_ms.plot, x[name], kind="gfp", times=t_s, unit="uV", labels=seq, fill_alpha=0.55, gev=gev)
        specs[f"gfp_{i}"] = panel_spec(partial(power, ylim=(0.0, top), **states), tok["gfp"], label_panel=False)

        def channels(ax, name=name):
            disp = _erp.plot(x[name], kind="butterfly", times=t_s, unit="uV", ax=ax, style=style)
            ax.set(ylim=(-amp, amp), xlabel="", xlim=span)
            ax.tick_params(axis="x", labelbottom=False)
            return disp

        def ribbon(ax, seq=seq, states=states, last=last):
            disp = _ms.plot(seq, kind="ribbon", times=t_s, compose=True, ax=ax, **states)
            ax.set_xlim(span)
            if not last:
                ax.set_xlabel("")
                ax.tick_params(axis="x", labelbottom=False)
            return disp

        specs[f"wave_{i}"] = stack_panel_spec(
            channels,
            ribbon,
            top_size_mm=(wave_w, wave_h),
            label_panel=False,
            bottom_size_mm=tok["ribbon"],
            gap_mm=float(tok["ribbon_gap"]),
        )
    return compose_mosaic(
        layout, specs, outer_labels="x", panel_gap_mm=float(tok["gap"]), style=style, kind="microstate_states"
    )


def plot_tanova_combo(
    evokeds: Mapping[str, Any],
    dissimilarity: Any,
    *,
    windows: Sequence[tuple[Any, ...]],
    times: Any = None,
    mask: Any = None,
    alpha: float = 0.05,
    difference_colors: Sequence[Any] | None = None,
    colors: Sequence[Any] | None = None,
    cmap: str | None = None,
    style: Any = None,
) -> Display:
    """Where the maps of conditions differ: dissimilarity, GFP, and the maps in the windows of interest.

    ``dissimilarity`` is a curve or ``{comparison: curve}`` computed before; ``mask`` marks its significant times.
    ``evokeds`` is ``{condition: Evoked}``. ``windows`` is ``(start, end)`` or ``[(start, end[, name])]`` in seconds.
    """
    from .. import erp as _erp
    from .. import microstate as _ms
    from .. import topo as _topo
    from .._assemble import compose
    from .._masks import normalize_windows

    spans = normalize_windows(windows)
    if not evokeds or not spans:
        raise ValueError("evokeds= and windows= need at least one entry.")
    active = resolve_style(style)
    use_cmap = cmap if cmap is not None else active.cmap
    own = list(active.colors)
    colors = list(colors) if colors is not None else own[: len(evokeds)]
    others = [c for c in own if c not in colors] or own  # comparisons are not conditions
    times = next(iter(evokeds.values())).times if times is None else times
    curves = _ms.tanova.panel(
        dissimilarity, times=times, mask=mask, alpha=alpha, colors=list(difference_colors or others), size=(50.0, 30.0)
    )
    power = _erp.gfp.panel(evokeds, colors=colors, size=(50.0, 30.0))
    look = dict(cmap=use_cmap)
    if len(evokeds) <= 2:  # side by side, each under its name
        rows = [
            [_topo.topomap.panel(ev, windows=spans, title=n, **look) for n, ev in zip(shown(evokeds), evokeds.values())]
        ]
    else:  # a row per window
        rows = [[_topo.topomap.panel(evokeds, windows=w, **look)] for w in spans]
    return compose([curves, power], *rows, style=style)
