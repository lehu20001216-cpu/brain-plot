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

from collections.abc import Iterable, Mapping, Sequence
from functools import partial
from typing import Any
import warnings

import numpy as np

from .._namespace import caller_level
from .._panels import BLOCK_HEAD_MM, TEMPLATE_BOX, full_rows
from .._design import shown
from .._parts import with_colors
from .._display import Display
from .._slide_helpers import check_templates_channels, segment, state_palette, without_bads
from .._style import resolve_style
from .._guides import round_symmetric_limit
from .._house import CLUSTER_CMAP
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
    if _is_mne_recording(data):
        data = {data.comment or "Mean": data}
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
    from .._masks import check_multi_channel_picks, validate_combine, validate_picks

    validate_combine(combine)
    validate_picks(ref_ev, picks, caller="bp.erp.waveform_topomap")
    check_multi_channel_picks(ref_ev, picks, combine, caller="bp.erp.waveform_topomap")
    if picks is None:
        return list(info["ch_names"])
    if isinstance(picks, str):
        return list(ref_ev.copy().pick(picks).ch_names) if picks not in info["ch_names"] else [picks]
    return list(picks)


def _combo_regions(ref_ev: Any, info: Any, picks: Any, combine: Any, place: Any) -> dict[str | None, list[str]]:
    """The electrodes of each waveform row by region name; None names the one row of plain ``picks``."""
    from .._masks import validate_combine, validate_picks

    if not isinstance(picks, Mapping):
        return {None: _resolve_combo_roi(ref_ev, info, picks, combine)}
    validate_combine(combine)
    validate_picks(ref_ev, picks, caller="bp.erp.waveform_topomap")
    if len(picks) > 1 and place == "inset":
        raise ValueError(
            "bp.erp.waveform_topomap(): map_placement='inset' supports one region; "
            "use map_placement='side' or 'below' for multiple regions."
        )
    return {str(region): [chs] if isinstance(chs, str) else list(chs) for region, chs in picks.items()}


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


def _by_name_shown(values: Any, lines: Sequence[tuple[str, str]]) -> Any:
    """``{condition: value}`` under the names the panels know the curves by."""
    return {dict(lines).get(k, k): v for k, v in values.items()} if isinstance(values, Mapping) else values


_ONE_COLUMN_MM = 100.0  # a narrower page has no room for a waveform beside a table of maps


def _waves_and_maps(
    sets: list[dict[str, Any]],
    names: list[str | None],
    wins: list[tuple[float, float, str]],
    place: str | None,
    cmap: Any,
    look: dict[str, Any],
    regions: Mapping[str | None, list[str]],
) -> list[list[Any]]:
    """Rows of ``bp.compose``: a waveform per set of conditions, with its maps beside or below."""
    from .. import erp as _erp
    from .. import topo as _topo
    from .._panels import map_blocks
    from .._parts import asked_size_mm

    spans = [(lo / 1000.0, hi / 1000.0, *([name] if name else [])) for lo, hi, name in wins]
    maps = [_topo.topomap.panel(s, windows=spans if len(spans) > 1 else spans[0], cmap=cmap) for s in sets]
    rows = [
        [
            _erp.waveform.panel(
                s, title=None if i else name, picks=chs, **({"roi_label": region} if region else {}), **look
            )
            for s, name in zip(sets, names)
        ]
        for i, (region, chs) in enumerate(regions.items())
    ]
    if len(rows) > 1:
        return [*rows, *map_blocks(maps)]
    waves = rows[0]
    n, crossed = len(sets[0]), maps[0].crossed is not None
    if place is None:  # more maps than this make a block much higher than the waveform beside it
        asked = asked_size_mm()
        narrow = asked is not None and asked[0] < _ONE_COLUMN_MM and len(wins) > 1
        place = "side" if n * len(wins) <= 6 and not narrow else "below"
    if place == "side":
        return [list(row) for row in zip(waves, maps)]
    if len(sets) * n * len(wins) <= 6 or (crossed and len(sets) < 3):
        return [waves, *map_blocks(maps)]
    return [[panel] for row in zip(waves, maps) for panel in row]


def _ends_mm(ax: Any, heads: Sequence[Any]) -> tuple[float, float]:
    """Lower and upper end of the heads, above the time axis of ``ax``."""
    boxes, mm, floor = [h.get_window_extent() for h in heads], 25.4 / ax.figure.dpi, ax.get_window_extent().y0
    return (min(b.y0 for b in boxes) - floor) * mm, (max(b.y1 for b in boxes) - floor) * mm


def plot_erp_combo(
    data: Any,
    *,
    picks: Sequence[str] | str | None = None,
    combine: Any = None,
    windows: tuple[Any, ...] | Sequence[tuple[Any, ...]] | None = None,
    component: str | None = None,
    mask_window: Any = None,
    mask_title: Any = None,
    map_placement: str | None = None,
    overlay: str | None = None,
    cond_labels: Mapping[str, str] | None = None,
    group_labels: Mapping[str, str] | None = None,
    grid: Sequence[Sequence[str]] | None = None,
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    linestyles: Any = None,
    xlim: tuple[float, float] | None = None,
    cmap: str | None = None,
    style: Any = None,
) -> Display:
    """Waveforms and their scalp maps: ``bp.compose`` panels, or maps inside the waveforms (``inset``)."""
    from .. import erp as _erp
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

    regions = _combo_regions(ev_map[(groups[0], conds[0])], info, picks, combine, map_placement)
    roi_names = next(iter(regions.values()))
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
    colors, linestyles = _by_name_shown(colors, lines), _by_name_shown(linestyles, lines)

    if map_placement != "inset":
        if grid is not None:
            raise ValueError("grid= has no effect here; it belongs to map_placement='inset'.")
        sets = [{lab: get_ev(p, l) for l, lab in lines} for p, _ in panels_meta]
        look = dict(colors=colors, linestyles=linestyles, invert_y=negative_up, xlim=xlim)
        look |= dict(mask_window=mask_window, mask_title=mask_title)
        names = [label or None for _, label in panels_meta]
        return compose(*_waves_and_maps(sets, names, wins, map_placement, use_cmap, look, regions), style=style)

    if mask_window is not None:
        raise ValueError("mask_window= has no room beside maps inside the frame; use map_placement='side' or 'below'.")
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    from .._house import data_ylim
    from .._inset import bar_beside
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
    layout = [[f"wf_{k}" for k in row] + ["."] * (c_cnt - len(row)) for row in rows]
    layout.append(["legend"] * c_cnt)
    scale = ScalarMappable(
        Normalize(*vlim_shared), banded_cmap(use_cmap, part_looks("topomap", active)("image")["steps"])
    )
    bar = {"vlim": vlim_shared, "unit": "µV", "active": active}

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
                        colors=colors,
                        linestyles=linestyles,
                        invert_y=negative_up,
                        group_label=lbl,
                        roi_label=roi_text if first else False,
                        ylim=ylim_shared,
                        xlim=xlim,
                        compose=True,
                        ax=ax,
                        style=style,
                    )
                    # Enforce exact unified ylim after journal_l_axes
                    ax.set_ylim(ylim_shared[0], ylim_shared[1])
                    bar_beside(ax, scale, 0.0, float(tok["inset_ax"]), **bar)  # asks for its room; put level later
                    return disp

                return _draw

            panel_specs[f"wf_{key}"] = panel_spec(_make_wf_i(), natural_size_mm=wave_sz)

    def _place_insets(fig, lead_axes):
        fig.canvas.draw()
        for row in rows:
            for key in row:
                ax_wf = lead_axes[f"wf_{key}"]
                heads = place_inset_topomaps(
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
                ax_wf.child_axes[-1].remove()
                bar_beside(ax_wf, scale, *_ends_mm(ax_wf, heads), **bar)

    return compose_mosaic(
        layout,
        panel_specs,
        inset_fn=_place_insets,
        legend_ncol=min(len(lines), 4),
        outer_labels="xy",  # all panels share both scales
        style=style,
        kind="erp_combo",
        legend_inside=True,
    )


def _combo_bar_people_error() -> ValueError:
    return ValueError(
        "bp.erp.waveform_topomap_bar() needs per-person Evoked objects (at least two per condition) "
        "to draw bars with error bars and subject dots; pass one Evoked per person "
        "(e.g. a table from bp.read_evokeds() or {condition: [evoked, ...]}), "
        "or use bp.erp.waveform_topomap() for grand averages."
    )


def _normalize_erp_combo_bar_data(
    data: Any,
) -> tuple[list[str], list[str], dict[tuple[str, str], list[Any]], Any, np.ndarray]:
    """Normalize ``{group: {cond: [Evoked, ...]}}`` or ``{cond: [Evoked, ...]}`` into per-person lists."""
    if _is_mne_recording(data) or not isinstance(data, Mapping) or not data:
        raise _combo_bar_people_error()

    first_val = next(iter(data.values()))
    if isinstance(first_val, Mapping):
        groups = list(data.keys())
        conds = list(first_val.keys())
        ev_lists: dict[tuple[str, str], list[Any]] = {}
        for g in groups:
            g_dict = data[g]
            if not isinstance(g_dict, Mapping):
                raise ValueError(f"bp.erp.waveform_topomap_bar(): group {g!r} must map condition keys to Evoked lists.")
            for c in conds:
                if c not in g_dict:
                    raise ValueError(f"bp.erp.waveform_topomap_bar(): condition {c!r} missing from group {g!r}.")
                val = g_dict[c]
                if _is_mne_recording(val) or not isinstance(val, (list, tuple)) or len(val) < 2:
                    raise _combo_bar_people_error()
                if not all(_is_mne_recording(ev) for ev in val):
                    raise _combo_bar_people_error()
                ev_lists[(g, c)] = list(val)
    else:
        groups = [""]
        conds = list(data.keys())
        ev_lists = {}
        for c in conds:
            val = data[c]
            if _is_mne_recording(val) or not isinstance(val, (list, tuple)) or len(val) < 2:
                raise _combo_bar_people_error()
            if not all(_is_mne_recording(ev) for ev in val):
                raise _combo_bar_people_error()
            ev_lists[("", c)] = list(val)

    ref_ev = ev_lists[(groups[0], conds[0])][0]
    info = ref_ev.info
    ms = np.asarray(ref_ev.times, dtype=float) * 1000.0
    return groups, conds, ev_lists, info, ms


def _compute_combo_bar_data(
    panels_meta: list[tuple[str, str]],
    lines: list[tuple[str, str]],
    get_evs: Any,
    wins: list[tuple[float, float, str]],
    t_mask: np.ndarray,
    *,
    picks: Any,
    combine: Any,
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]], dict[tuple[str, str], tuple[np.ndarray, None]]]:
    from .._inputs import mean_evoked
    from ..compute import extract_window_amplitude
    from .waveform import _evoked_trace

    mean_sets: list[dict[str, Any]] = []
    bar_rows: list[list[dict[str, Any]]] = [[] for _ in wins]
    all_curves_for_ylim: dict[tuple[str, str], tuple[np.ndarray, None]] = {}

    for p_key, p_lab in panels_meta:
        mset: dict[str, Any] = {}
        for l_key, l_lab in lines:
            evs = get_evs(p_key, l_key)
            mset[l_lab] = mean_evoked(evs, l_lab)
            subj_curves = []
            for ev in evs:
                ts, _, curve_uv = _evoked_trace(ev, picks, combine)
                subj_curves.append(curve_uv)
                for w_i, (w_lo, w_hi, _) in enumerate(wins):
                    amp = float(extract_window_amplitude(curve_uv, ts, (w_lo / 1000.0, w_hi / 1000.0), method="mean"))
                    bar_rows[w_i].append({"group": p_lab or "All", "condition": l_lab, "amplitude": amp})
            all_curves_for_ylim[(p_lab, l_lab)] = (np.mean(subj_curves, axis=0)[t_mask], None)
        mean_sets.append(mset)
    return mean_sets, bar_rows, all_curves_for_ylim


def _combo_bar_geometry(
    n_groups: int, n_comp: int, n_conds: int, arrangement: str
) -> tuple[str, float, float, float, float, float]:
    """Compute arrangement ('a'/'b') and panel dimensions (mm) within 180 mm."""
    use_arrangement = arrangement if (n_groups == 1 and n_conds <= 2) else "b"
    if use_arrangement == "a":
        head_mm = 18.0
        maps_block_w = n_conds * head_mm + max(0, n_conds - 1) * 5.0
        bar_w_mm = min(maps_block_w, max(24.0, 9.5 * n_conds + 7.0))
        if n_comp == 1:
            wave_h_mm = 32.0
            bar_h_mm = 32.0
        else:
            bar_h_mm = max(21.0, head_mm + 3.0)
            wave_h_mm = max(36.0, n_comp * (bar_h_mm + 5.0) - 5.0)
        wave_w_mm = 72.0
    else:
        head_mm = 19.0 if n_conds <= 2 else 17.0 if n_conds == 3 else 15.0
        maps_block_w = n_conds * head_mm + max(0, n_conds - 1) * 5.0
        bar_w_mm = min(64.0, max(32.0, 7.5 * n_groups * n_conds + 10.0))
        bar_h_mm = 25.0
        wave_w_mm = 72.0
        wave_h_mm = max(44.0, n_comp * (head_mm + 11.0) - 8.0)
        if n_groups == 1:  # the bars are as wide as the maps above them
            bar_w_mm = maps_block_w
    return use_arrangement, head_mm, bar_w_mm, bar_h_mm, wave_w_mm, wave_h_mm


def _make_combo_bar_drawer(
    df_comp: Any,
    y_label: str,
    *,
    has_groups: bool,
    group_order: list[str],
    line_labels: list[str],
    line_colors: list[Any],
    active: Any,
    negative_up: bool,
    style: Any,
) -> Any:
    from .. import behavior as _behavior
    from .._render._axes import house_font

    def _draw(ax):
        if has_groups:
            _behavior.bar(
                df_comp,
                x="group",
                y="amplitude",
                hue="condition",
                order=group_order,
                hue_order=line_labels,
                colors=line_colors,
                ax=ax,
                compose=True,
                style=style,
            )
        else:
            _behavior.bar(
                df_comp,
                x="condition",
                y="amplitude",
                order=line_labels,
                colors=line_colors,
                ax=ax,
                compose=True,
                style=style,
            )
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        ax.set_xlabel("")
        ax.set_ylabel(y_label, fontproperties=house_font(active.font_size))
        if negative_up:
            ax.invert_yaxis()
        return ax

    return _draw


def _build_combo_bar_layout(use_arrangement: str, n_groups: int, n_comp: int) -> tuple[list[list[str]], bool]:
    layout: list[list[str]] = []
    if use_arrangement == "a":
        for w_i in range(n_comp):
            layout.append(["W", f"M{w_i}", f"cbar:M{w_i}", f"B{w_i}"])
        layout.append(["legend", "legend", "legend", "legend"])
        return layout, True
    n_cols = max(3, n_comp)
    if n_groups == 1:
        if n_comp == 1:
            layout.append(["W", "M0", "cbar:M0"])
            layout.append(["W", "B0", "."])
            layout.append(["legend", "legend", "legend"])
        else:
            w_cols = max(1, n_cols - 2)
            for w_i in range(n_comp):
                layout.append(["W"] * w_cols + [f"M{w_i}", f"cbar:M{w_i}"])
            bar_row = [f"B{w_i}" for w_i in range(n_comp)]
            bar_row += ["."] * (len(layout[0]) - len(bar_row))
            layout.append(bar_row)
            layout.append(["legend"] * len(layout[0]))
        return layout, True
    w_cols = max(1, n_cols - 2)
    for g_i in range(n_groups):
        for w_i in range(n_comp):
            layout.append([f"W{g_i}"] * w_cols + [f"M{g_i}_{w_i}", f"cbar:M{g_i}_{w_i}"])
    bar_row = [f"B{w_i}" for w_i in range(n_comp)]
    bar_row += ["."] * (len(layout[0]) - len(bar_row))
    layout.append(bar_row)
    layout.append(["legend"] * len(layout[0]))
    return layout, False


def _draw_erp_combo_bar(
    data: Any,
    *,
    picks: Sequence[str] | str | None = None,
    combine: Any = None,
    windows: Mapping[str, tuple[float, float]] | tuple[Any, ...] | Sequence[tuple[Any, ...]] | None = None,
    component: str | None = None,
    mask_window: Any = None,
    mask_title: Any = None,
    overlay: str | None = None,
    cond_labels: Mapping[str, str] | None = None,
    group_labels: Mapping[str, str] | None = None,
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    linestyles: Any = None,
    xlim: tuple[float, float] | None = None,
    cmap: str | None = None,
    style: Any = None,
    arrangement: str = "a",
) -> Display:
    """Render ERP waveforms + per-component scalp maps + per-component amplitude bars via ``compose_mosaic``."""
    import pandas as pd

    from .. import erp as _erp
    from .. import topo as _topo
    from .._compose import panel_spec
    from .._guides import shared_rounded_vlim
    from .._house import data_ylim
    from .._masks import normalize_windows
    from .._page import compose_mosaic

    if arrangement not in ("a", "b"):
        raise ValueError(f"arrangement must be 'a' or 'b'; got {arrangement!r}.")

    groups, conds, ev_lists, info, ms = _normalize_erp_combo_bar_data(data)
    win_norm = normalize_windows(windows)
    if not win_norm:
        raise ValueError(
            "bp.erp.waveform_topomap_bar() requires windows=(tmin_s, tmax_s), "
            "[(tmin_s, tmax_s, name), ...], or {name: (tmin_s, tmax_s)} in seconds."
        )
    wins = [_normalize_window(w, component) for w in win_norm]

    if len(wins) > 4:
        raise ValueError(
            f"bp.erp.waveform_topomap_bar() supports at most 4 component windows; got {len(wins)}. "
            "Split into two figures or use bp.erp.waveform_topomap()."
        )

    lo_ms, hi_ms = _combo_xlim_ms(ms, xlim)
    for lo, hi, _ in wins:
        if not _sample_mask(ms, lo, hi).any():
            raise ValueError(
                f"bp.erp.waveform_topomap_bar(): window [{lo:g}, {hi:g}] ms contains no samples "
                f"(data span {ms[0]:g} to {ms[-1]:g} ms)."
            )

    active = resolve_style(style)
    use_cmap = cmap if cmap is not None else active.cmap
    negative_up = active.polarity == "negative_up"

    c_lab = {c: (cond_labels[c] if cond_labels and c in cond_labels else c) for c in conds}
    g_lab = {g: (group_labels[g] if group_labels and g in group_labels else g) for g in groups}

    use_overlay = overlay or "conditions"
    if use_overlay not in ("conditions", "groups"):
        raise ValueError(f"bp.erp.waveform_topomap_bar(): overlay must be 'conditions' or 'groups'; got {overlay!r}.")
    if use_overlay == "conditions":
        panels_meta = [(g, g_lab[g]) for g in groups]
        lines = [(c, c_lab[c]) for c in conds]
        get_evs = lambda p, l: ev_lists[(p, l)]
    else:
        panels_meta = [(c, c_lab[c]) for c in conds]
        lines = [(g, g_lab[g]) for g in groups]
        get_evs = lambda p, l: ev_lists[(l, p)]

    if len(lines) > 6 or len(panels_meta) > 4:
        raise ValueError(
            f"bp.erp.waveform_topomap_bar() cannot lay out {len(panels_meta)} panel(s) × {len(lines)} condition(s) "
            "sensibly within 180 mm; filter to fewer groups/conditions or draw waveform_topomap and bar separately."
        )

    line_labels = [lab for _, lab in lines]
    colored = with_colors(active, _by_name_shown(colors, lines), line_labels)
    line_colors = list(colored.colors[: len(line_labels)])
    color_map = dict(zip(line_labels, line_colors))
    user_linestyles = _by_name_shown(linestyles, lines)

    mean_sets, bar_rows, all_curves_for_ylim = _compute_combo_bar_data(
        panels_meta, lines, get_evs, wins, _sample_mask(ms, lo_ms, hi_ms), picks=picks, combine=combine
    )

    n_groups, n_comp, n_conds = len(panels_meta), len(wins), len(line_labels)
    map_panels: dict[tuple[int, int], Any] = {}
    for g_i, mset in enumerate(mean_sets):
        for w_i, (w_lo, w_hi, w_name) in enumerate(wins):
            span = (w_lo / 1000.0, w_hi / 1000.0, *([w_name] if w_name else []))
            map_panels[(g_i, w_i)] = _topo.topomap.panel(mset, windows=span, cmap=use_cmap, nrow=1)

    vlim_shared = shared_rounded_vlim([m for mp in map_panels.values() for m in mp.maps], info)
    use_arrangement, head_mm, bar_w_mm, bar_h_mm, wave_w_mm, wave_h_mm = _combo_bar_geometry(
        n_groups, n_comp, n_conds, arrangement
    )
    shared_wf_ylim = data_ylim(all_curves_for_ylim, wave_h_mm * 72.0 / 25.4, negative_up) if n_groups > 1 else None

    from .._caption import note_waves_maps_bars

    note_waves_maps_bars(line_labels, picks, wins)
    specs: dict[str, Any] = {}
    cbar_heights: dict[str, float] = {}
    wave_look = dict(
        picks=picks,
        combine=combine,
        colors=color_map,
        linestyles=user_linestyles,
        invert_y=negative_up,
        xlim=xlim,
        mask_window=mask_window,
        mask_title=mask_title,
    )
    if shared_wf_ylim is not None:
        wave_look["ylim"] = shared_wf_ylim

    for g_i, (_, g_name) in enumerate(panels_meta):
        w_key = "W" if n_groups == 1 else f"W{g_i}"
        wf_panel = _erp.waveform.panel(mean_sets[g_i], title=g_name or None, **wave_look)
        specs[w_key] = wf_panel.spec(
            {"legend": False} if n_groups > 1 else {},
            size=(wave_w_mm, wave_h_mm),
            inset={"bar": False, "key": False, "largest": head_mm},
            style=style,
        )
        for w_i in range(n_comp):
            m_key = f"M{w_i}" if n_groups == 1 else f"M{g_i}_{w_i}"
            specs[m_key] = map_panels[(g_i, w_i)].spec(
                {"vlim": vlim_shared}, head=head_mm, rows=1, flush=True, style=style
            )
            specs[m_key].label_panel = w_i == 0  # one letter for all maps, one for all bars
            cbar_heights[f"cbar:{m_key}"] = 0.6 * head_mm

    group_order = [lab for _, lab in panels_meta]
    for w_i, (w_lo, w_hi, w_name) in enumerate(wins):
        df_comp = pd.DataFrame(bar_rows[w_i])
        y_label = f"{w_name} (µV)" if w_name else f"{w_lo:g}–{w_hi:g} ms (µV)"
        specs[f"B{w_i}"] = panel_spec(
            _make_combo_bar_drawer(
                df_comp,
                y_label,
                has_groups=n_groups > 1,
                group_order=group_order,
                line_labels=line_labels,
                line_colors=line_colors,
                active=active,
                negative_up=negative_up,
                style=style,
            ),
            natural_size_mm=(bar_w_mm, bar_h_mm),
            label_panel=w_i == 0,
        )

    layout, legend_inside = _build_combo_bar_layout(use_arrangement, n_groups, n_comp)
    return compose_mosaic(
        layout,
        specs,
        style=style,
        max_width_mm=180.0,
        cbar_height_by_group=cbar_heights,
        legend_inside=legend_inside,
        kind="erp_combo_bar",
    )


def plot_erp_combo_bar(
    data: Any,
    *,
    picks: Sequence[str] | str | None = None,
    combine: Any = None,
    windows: Mapping[str, tuple[float, float]] | tuple[Any, ...] | Sequence[tuple[Any, ...]] | None = None,
    component: str | None = None,
    mask_window: Any = None,
    mask_title: Any = None,
    overlay: str | None = None,
    cond_labels: Mapping[str, str] | None = None,
    group_labels: Mapping[str, str] | None = None,
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    linestyles: Any = None,
    xlim: tuple[float, float] | None = None,
    cmap: str | None = None,
    style: Any = None,
) -> Display:
    """Waveforms, per-component scalp maps, and per-component amplitude bars."""
    return _draw_erp_combo_bar(
        data,
        picks=picks,
        combine=combine,
        windows=windows,
        component=component,
        mask_window=mask_window,
        mask_title=mask_title,
        overlay=overlay,
        cond_labels=cond_labels,
        group_labels=group_labels,
        colors=colors,
        linestyles=linestyles,
        xlim=xlim,
        cmap=cmap,
        style=style,
    )


def _first_window_ms(windows: Any) -> tuple[float, float]:
    from .._masks import normalize_windows

    win_norm = normalize_windows(windows)
    if not win_norm or len(win_norm) != 1:
        raise ValueError("windows must be a single (tmin, tmax) pair in seconds.")
    return (float(win_norm[0][0]) * 1000.0, float(win_norm[0][1]) * 1000.0)


def _is_mne_recording(obj: Any) -> bool:
    mod = (type(obj).__module__ or "").split(".", 1)[0]
    return mod == "mne" and hasattr(obj, "data") and hasattr(obj, "info")


def _is_recording(obj: Any) -> bool:
    if _is_mne_recording(obj):
        return True
    return isinstance(obj, Mapping) and bool(obj) and all(_is_mne_recording(v) for v in obj.values())


def _templates_before_recording(
    first: Any,
    second: Any,
    *,
    caller: str,
    old_desc: str,
    new_desc: str,
) -> tuple[Any, Any]:
    """Return ``(first, second)`` in the new order, warning when given in the old recording-first order."""
    if _is_recording(first) and not _is_recording(second):
        warnings.warn(
            f"{caller} now takes {new_desc}, not {old_desc}; the old order still works.",
            FutureWarning,
            stacklevel=caller_level(),
        )
        first, second = second, first
    recordings = second.values() if isinstance(second, Mapping) else [second]
    if any(not hasattr(r, "times") for r in recordings):
        raise TypeError(f"{caller} takes {new_desc} with an MNE Evoked as the second; got {type(second).__name__}.")
    return first, second


def plot_microstate_states(
    templates: Any,
    evoked: Any,
    *,
    info: Any = None,
    cond_labels: Mapping[str, str] | None = None,
    grid: Sequence[Sequence[str]] | None = None,
    windows: tuple[float, float] = (0.0, 0.8),
    min_ms: float = 30.0,
    polarity: str = "sensitive",
    blocks: Sequence[str] = ("topo", "butterfly", "ribbon"),
    state_labels: Sequence[str] | None = None,
    reference: Any = None,
    correlation: bool = False,
    layout: str = "side",
    colors: Sequence[Any] | Mapping[Any, Any] | None = None,
    cmap: str | None = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Templates above the channels, GFP and state ribbon of each condition.

    ``templates`` is one set of templates, or ``{condition: templates}``: then each condition is a row with its own
    maps, such as averages of 1, 2, 4 and 8 trials. ``reference`` is a set of templates that gives these states their
    order; ``correlation=True`` writes the correlation with it below each map. ``layout="stacked"`` puts the maps of a
    row close above its GFP instead of beside it. ``windows`` is ``(tmin, tmax)`` in seconds. ``colors`` gives one
    colour per state, in order or by name.
    """
    from .. import microstate as _ms
    from ..mosaic import (
        compose_mosaic,
        panel_spec,
        shared_rounded_vlim,
        stack_panel_spec,
        templates_panel_spec,
    )

    centers, data = _templates_before_recording(
        templates,
        evoked,
        caller="templates_butterfly_ribbon",
        old_desc="(evoked, templates)",
        new_desc="(templates, evoked)",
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
            raise ValueError(f"templates= needs one set of templates per condition: {cond_keys}; got {list(centers)}.")
        lost = {"state_labels": state_labels, "colors": colors, "grid": grid}
        if lost := [n for n, v in lost.items() if v is not None]:
            raise ValueError(f"{', '.join(lost)} has no effect when each condition has its own templates.")
        return _plot_states_by_row(
            {(cond_labels or {}).get(c, s): ev_map[c] for c, s in zip(cond_keys, shown(cond_keys))},
            {(cond_labels or {}).get(c, s): centers[c] for c, s in zip(cond_keys, shown(cond_keys))},
            reference=reference,
            correlation=correlation,
            window_ms=window_ms,
            min_ms=min_ms,
            sensitive=polarity == "sensitive",
            stacked=layout == "stacked",
            cmap=cmap if cmap is not None else resolve_style(style).cmap,
            style=style,
        )
    if correlation:
        raise ValueError(
            "correlation= is for conditions with their own templates; give templates={condition: templates}."
        )
    if layout != "side":
        raise ValueError("layout= arranges conditions with their own templates; give templates={condition: templates}.")
    if reference is not None:
        raise ValueError(
            "reference= orders templates that differ between conditions; give templates={condition: templates}."
        )

    ref_ev = ev_map[cond_keys[0]]
    raw_info = info if info is not None else ref_ev.info
    centers = check_templates_channels(centers, len(raw_info["ch_names"]), what="templates", against="the recording")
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
    use_slabels = list(state_labels) if state_labels is not None else [f"S{i + 1}" for i in range(k)]
    use_colors = state_palette(use_slabels, colors, active)
    c_lab = {c: (cond_labels or {}).get(c, s) for c, s in zip(cond_keys, shown(cond_keys))}
    sens = polarity == "sensitive"

    labels_by_cond = {}
    data_by_cond = {}
    for ck in cond_keys:
        x_uv = without_bads(np.asarray(ev_map[ck].data, dtype=float).T, raw_info)[0].T * 1e6
        data_by_cond[ck] = x_uv[:, w_mask]
        idx_lab = segment(x_uv[:, w_mask], c_mat, use_info["sfreq"], min_ms, sens)
        labels_by_cond[ck] = [use_slabels[int(v)] for v in idx_lab]
    recordings = dict(zip(c_lab.values(), data_by_cond.values()))
    _remind_polarity(recordings, [c_mat] * len(recordings), use_info["sfreq"], min_ms, sens)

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
                            colors=use_colors,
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
                                colors=use_colors,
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
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    xlabel: str | None = None,
    style: Any = None,
    **image: Any,
) -> Display:
    """The trials as rows of colour, and below them their average on the same time axis.

    ``erp_split="extremes"`` averages the first and the last fifth of the trials in the order of ``sort_by``;
    ``ci`` shades an uncertainty band (``False``/``None`` none, ``True``/``0.95`` 95% CI, ``"se"`` SE).
    ``colors`` gives one colour per average, in order or by name.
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
        colors=colors,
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
        cbar_height_by_group={"cbar": 28.0},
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
    mask_window: Any = None,
    mask_title: Any = None,
    baseline: tuple[float | None, float | None] | None = None,
    mode: str | None = None,
    force: bool = False,
    unit: str | None = None,
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    style: Any = None,
) -> Display:
    """Stacked ERP waveform + TFR power spectrogram sharing the time axis.

    ``colors`` gives one colour per condition of the waveform, in order or by name.
    """
    from .. import erp as _erp
    from .. import tfr as _tfr
    from .._assemble import compose

    if hasattr(evoked, "freqs") and not hasattr(tfr, "freqs"):
        raise TypeError("waveform_tfr() takes (evoked, tfr), not (tfr, evoked); swap the two arguments.")

    tfr_kw: dict[str, Any] = {"picks": picks, "combine": "mean", "unit": unit}
    if baseline is not None:
        tfr_kw["baseline"] = baseline
    if mode is not None:
        tfr_kw["mode"] = mode
    if force:
        tfr_kw["force"] = force
    wave = _erp.waveform.panel(evoked, picks=picks, mask_window=mask_window, mask_title=mask_title, colors=colors)
    if isinstance(tfr, Mapping) and len(tfr) > 1:  # each condition its own power, below the waveforms of all
        maps = [_tfr.tfr.panel(t, title=name, **tfr_kw) for name, t in zip(shown(tfr), tfr.values())]
        if len(maps) > 3:
            across = 2 if len(maps) == 4 else 3
            return compose([wave], *(maps[i : i + across] for i in range(0, len(maps), across)), style=style)
        return _on_one_time_axis(compose([wave], *([m] for m in maps), style=style))
    tfr = next(iter(tfr.values())) if isinstance(tfr, Mapping) else tfr
    return _on_one_time_axis(compose([wave], [_tfr.tfr.panel(tfr, **tfr_kw)], style=style))


def _on_one_time_axis(disp: Display) -> Display:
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
    mask_window: Any = None,
    mask: Any = None,
    alpha: float = 0.05,
    vlim: tuple[float, float] | None = None,
    cmap: str | None = None,
    statistic: str = "t",
    style: Any = None,
) -> Display:
    """Cluster-permutation raster (left) + mean statistic topomap (right), or multi-contrast ``columns`` layout.

    When *stat_data* is a mapping of 1 to 3 contrasts (``{title: result, ...}``), renders the ``columns``
    layout with Left / Midline / Right hemisphere rasters above 8-bin (or ``windows=``) topomap rows.
    When *stat_data* is a single statistic array, draws the single-contrast raster + topomap figure.
    """
    if isinstance(stat_data, Mapping):
        from .cluster_layouts import plot_cluster_columns

        if mask_window is not None:
            raise ValueError("mask_window= outlines a time on the raster of one contrast; leave it out for several.")
        return plot_cluster_columns(
            stat_data,
            times=times,
            info=info,
            ch_names=ch_names,
            windows=windows,
            mask=mask,
            alpha=alpha,
            vlim=vlim,
            cmap=cmap,
            statistic=statistic,
            style=style,
        )
    from .. import stats as _stats
    from .. import topo as _topo
    from .._assemble import compose
    from .._auto import say
    from .._inputs import seconds
    from .._masks import normalize_windows, orient_channel_time, resolve_mask
    from .._panels import panel_maker
    from .._parts import note
    from ._axes import house_font

    active = resolve_style(style)
    ts = seconds(times)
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
        vlim = (0.0 if statistic == "F" else -vmax, vmax)
    cmap = cmap or (CLUSTER_CMAP["F"] if statistic == "F" else active.cmap)
    win_norm = normalize_windows(windows)
    if len(win_norm or ()) > 1:
        raise ValueError(
            "One contrast has one map, so give one window; for a map per window name the contrast: {'A - B': data}."
        )
    if not win_norm:
        if sig_bool is not None and np.any(sig_bool):
            t_idx = np.where(sig_bool.any(axis=0))[0]
            w_lo, w_hi = float(ts[t_idx[0]]), float(ts[t_idx[-1]])
        else:
            peak = float(ts[int(np.argmax(np.nanstd(arr, axis=0)))])
            w_lo, w_hi = max(peak - 0.025, float(ts[0])), min(peak + 0.025, float(ts[-1]))
        say({"windows": (round(w_lo, 3), round(w_hi, 3))})
    else:
        w_lo, w_hi = float(win_norm[0][0]), float(win_norm[0][1])
    w_mask = (ts >= w_lo - 1e-9) & (ts <= w_hi + 1e-9)
    if not np.any(w_mask):
        raise ValueError(f"windows=({w_lo:g}, {w_hi:g}) has no samples in times ({ts[0]:g} to {ts[-1]:g} s).")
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
            mask_window=mask_window,
            vlim=vlim,
            cmap=cmap,
            statistic=statistic,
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
            _topo.topomap.panel(topo_vec, info=info, unit=statistic, vlim=vlim, cmap=cmap, title=span),
        ],
        style=style,
    )
    if mask_note is not None:
        note(mask_note)
        cur = out.caption()
        if not cur:
            out.caption(mask_note)
        elif mask_note not in cur:
            out.caption(f"{cur} {mask_note}")
    return out


def plot_source_wave(
    stc: Any,
    evoked: Any,
    *,
    picks: Sequence[str] | str | None = None,
    mask_window: Any = None,
    mask_title: Any = None,
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    style: Any = None,
) -> Display:
    """Source-space envelope (left) + sensor-space ROI ERP waveform (right) via mosaic.

    ``colors`` gives one colour per condition of the waveform, in order or by name.
    """
    from .. import erp as _erp
    from .. import source as _source
    from .._assemble import compose
    from .._auto import auto_picks, say

    ev_ref = next(iter(evoked.values())) if isinstance(evoked, Mapping) else evoked
    if isinstance(ev_ref, list) and ev_ref:
        ev_ref = ev_ref[0]
    stc_t = getattr(stc, "times", None)
    ev_t = getattr(ev_ref, "times", None)
    shared_note = None
    xlim = None
    if stc_t is not None and ev_t is not None and len(stc_t) and len(ev_t):
        s_lo, s_hi = float(stc_t[0]), float(stc_t[-1])
        e_lo, e_hi = float(ev_t[0]), float(ev_t[-1])
        if not (np.isclose(s_lo, e_lo, atol=1e-6) and np.isclose(s_hi, e_hi, atol=1e-6)):
            o_lo, o_hi = max(s_lo, e_lo), min(s_hi, e_hi)
            if o_lo >= o_hi:
                raise ValueError(
                    f"source and evoked have no shared time span ({s_lo:g} to {s_hi:g} s vs {e_lo:g} to {e_hi:g} s)."
                )
            xlim = (o_lo, o_hi)
            shared_note = f"Both panels show the shared time span ({o_lo:g} to {o_hi:g} s)."

    if picks is None and (picks := auto_picks(evoked, one=True) or None):
        say({"picks": picks})
    wave = _erp.waveform.panel(evoked, picks=picks, mask_window=mask_window, mask_title=mask_title, colors=colors)
    disp = compose([_source.envelope.panel(stc), wave], style=style)
    if xlim is not None:
        for ax_i in disp.fig.axes:
            if not hasattr(ax_i, "_colorbar"):
                ax_i.set_xlim(*xlim)
        disp.caption(" ".join(filter(None, [disp.caption(), shared_note])))
    return disp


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


def _remind_polarity(
    recordings: Mapping[str, np.ndarray], templates: Iterable[np.ndarray], sfreq: float, min_ms: float, sensitive: bool
) -> None:
    """Say so when templates fit their recording badly only because opposite maps count as different."""
    from .._parts import remind

    said = []
    for (name, x_uv), c in zip(recordings.items(), templates) if sensitive else ():
        names = [str(i) for i in range(len(c))]
        kept, ignored = (_back_fit(x_uv, c, names, sfreq, min_ms, s)[1] for s in (True, False))
        if kept < 0.5 * ignored:
            said.append(f"{name}: {kept:.2f}, against {ignored:.2f} when polarity is ignored")
    if said:
        remind(
            f"The templates explain little of the variance with polarity='sensitive' ({'; '.join(said)}). "
            "Templates clustered without regard to polarity need polarity='insensitive'."
        )


def r_text(r: Sequence[float] | None, shown: bool) -> list[str] | None:
    """What stands below the maps: nothing, or the correlation with the reference."""
    if not shown:
        return None
    if r is None:
        raise ValueError("correlation=True needs reference=, the templates to correlate with.")
    return ["" if np.isnan(v) else f"r = {v:.2f}".replace("-", "−") for v in r]


def plot_microstate_compare_grid(
    templates: Mapping[str, Any],
    evoked: Any,
    *,
    reference: Any = None,
    correlation: bool = False,
    windows: tuple[float, float] = (0.0, 1.0),
    min_ms: float = 30.0,
    polarity: str = "sensitive",
    cmap: str | None = None,
    style: Any = None,
) -> Display:
    """One cell per solution: its templates above the GFP coloured by them, with the variance they explain.

    ``templates`` is a ``{label: centers}`` mapping. ``evoked`` is one recording, or one per solution under the same
    names. ``reference`` is a set of templates that gives the states their order; ``correlation=True`` writes the
    correlation with it below each map. ``windows`` is ``(tmin, tmax)`` in seconds.
    """
    from .. import microstate as _ms
    from ..mosaic import compose_mosaic, panel_spec, shared_rounded_vlim, templates_panel_spec

    templates_by_method, evoked = _templates_before_recording(
        templates,
        evoked,
        caller="templates_gfp",
        old_desc="(evoked, templates)",
        new_desc="(templates, evoked)",
    )
    window_ms = _first_window_ms(windows)

    if not isinstance(templates_by_method, Mapping):
        raise TypeError("templates_gfp compares solutions: give templates={name: array of (states, channels)}.")
    methods = list(templates_by_method)
    if not methods:
        raise ValueError("templates must be a non-empty {label: centers} mapping.")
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
        checked = check_templates_channels(
            templates_by_method[m], len(raw_info["ch_names"]), what="templates", against="the recording"
        )
        clean_templates[m], info = without_bads(checked, raw_info)
    ref_clean = without_bads(reference, raw_info)[0] if reference is not None else None
    fits = {}
    for m, (c, number, r) in number_states(clean_templates, ref_clean, sens).items():
        names = [f"S{i + 1}" for i in number]
        fits[m] = c, names, *_back_fit(x[m], c, names, info["sfreq"], min_ms, sens), r
    _remind_polarity(x, [fits[m][0] for m in methods], info["sfreq"], min_ms, sens)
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
        look = dict(info=info, labels=names, sub_labels=r_text(corr, correlation), vlim=vlim, cmap=use_cmap)
        specs[f"tpl_{i}"] = templates_panel_spec(
            partial(_ms.plot, c, kind="templates", style=style, **look),
            n_templates=len(c),
            diameter_mm=d_map,
            title=m.replace("K=", "K = "),
        )
        states = dict(labels=seq, state_order=names, fill_alpha=0.55)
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
    min_ms: float,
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
        checked = check_templates_channels(
            centers[n], len(raw_info["ch_names"]), what="templates", against="the recording"
        )
        clean_centers[n], info = without_bads(checked, raw_info)
    ref_clean = without_bads(reference, raw_info)[0] if reference is not None else None
    fits = {}
    for n, (c, number, r) in number_states(clean_centers, ref_clean, sensitive).items():
        labels = [f"S{i + 1}" for i in number]
        fits[n] = c, labels, *_back_fit(x[n], c, labels, info["sfreq"], min_ms, sensitive), r
    _remind_polarity(x, [fits[n][0] for n in names], info["sfreq"], min_ms, sensitive)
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
        colors = state_palette(labels, None, resolve_style(style))
        states = dict(state_order=labels, colors=colors, style=style)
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
            disp = _erp.plot(x[name], kind="butterfly", times=t_s, unit="uV", show_gfp=False, ax=ax, style=style)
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
    dissimilarity: Any,
    evokeds: Mapping[str, Any],
    *,
    windows: Sequence[tuple[Any, ...]] | None = None,
    times: Any = None,
    mask: Any = None,
    alpha: float = 0.05,
    difference_colors: Sequence[Any] | Mapping[str, Any] | None = None,
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    cmap: str | None = None,
    style: Any = None,
) -> Display:
    """Where the maps of conditions differ: dissimilarity, GFP, and the maps in the windows of interest.

    ``dissimilarity`` is a curve or ``{comparison: curve}`` computed before; ``mask`` marks its significant times.
    ``evokeds`` is ``{condition: Evoked}``. ``windows`` is ``(start, end)`` or ``[(start, end[, name])]`` in seconds;
    without it 50 ms around the higher of the two most prominent peaks of the global field power. ``colors`` (one per condition) and ``difference_colors`` (one per comparison) are given in order or by name.
    """
    from .. import erp as _erp
    from .. import microstate as _ms
    from .. import topo as _topo
    from .._assemble import compose
    from .._auto import auto_windows, say
    from .._masks import normalize_windows

    dissimilarity, evokeds = _templates_before_recording(
        dissimilarity,
        evokeds,
        caller="tanova_gfp_topomap",
        old_desc="(evokeds, dissimilarity)",
        new_desc="(dissimilarity, evokeds)",
    )

    if not evokeds:
        raise ValueError("evokeds= needs at least one entry.")
    if windows is None:
        windows = auto_windows(evokeds, 1)[0]
        say({"windows": windows})
    spans = normalize_windows(windows)
    if not spans:
        raise ValueError("windows= needs at least one (start, end) in seconds.")
    active = resolve_style(style)
    use_cmap = cmap if cmap is not None else active.cmap
    own = list(active.colors)
    colors = own[: len(evokeds)] if colors is None else list(with_colors(active, colors, list(evokeds)).colors)
    others = [c for c in own if c not in colors] or own  # comparisons are not conditions
    n = len(dissimilarity) if isinstance(dissimilarity, Mapping) else 1
    difference_colors = difference_colors or [others[i % len(others)] for i in range(n)]
    times = next(iter(evokeds.values())).times if times is None else times
    curves = _ms.tanova.panel(
        dissimilarity, times=times, mask=mask, alpha=alpha, colors=difference_colors, size=(50.0, 30.0)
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
