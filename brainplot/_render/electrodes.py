"""Scalp electrode position and ROI maps (``bp.topo.electrodes``)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from .._house import MM
from .._parts import LOOKS, _trial, size_in, tag
from .._slide_helpers import centred, common_sphere
from .._style import contrast_ratio, resolve_active_style
from .._tokens import HOUSE_COLORS
from ._axes import house_font, measure_on

_MIN_LEGIBLE_PT = 4.5
_MAX_CIRCLE_DIAM_MM = 7.0


def _extract_info(source: Any):
    import mne

    if isinstance(source, mne.Info):
        return source
    if isinstance(source, mne.channels.DigMontage):
        if not source.ch_names:
            raise ValueError("bp.topo.electrodes(): DigMontage has no channels.")
        info = mne.create_info(list(source.ch_names), 100.0, "eeg")
        info.set_montage(source, on_missing="ignore")
        return info
    if hasattr(source, "info") and isinstance(source.info, mne.Info):
        return source.info
    if isinstance(source, Sequence) and not isinstance(source, (str, bytes)) and source and hasattr(source[0], "info"):
        if isinstance(source[0].info, mne.Info):
            return source[0].info
    raise TypeError(f"bp.topo.electrodes(): expected Info/Evoked/Epochs/Raw/DigMontage; got {type(source).__name__}.")


def _parse_rois(rois: Any, all_eeg: list[str], bad_set: set[str], palette: Sequence[str]):
    if rois is None:
        return {}, {}, False
    eeg_set, unnamed = set(all_eeg), False
    if isinstance(rois, Mapping):
        if not rois:
            raise ValueError("bp.topo.electrodes(): rois dict must not be empty.")
        raw = {}
        for gname, chs in rois.items():
            if isinstance(chs, (str, bytes)) or not isinstance(chs, (Sequence, set)) or not chs:
                raise ValueError(f"bp.topo.electrodes(): ROI {gname!r} must be a non-empty list of channel names.")
            raw[str(gname)] = [str(c) for c in chs]
    elif isinstance(rois, (Sequence, set)) and not isinstance(rois, (str, bytes)) and rois:
        raw, unnamed = {"ROI": [str(c) for c in rois]}, True
    else:
        raise ValueError(f"bp.topo.electrodes(): rois must be a non-empty dict, list, or None; got {rois!r}.")

    seen: dict[str, str] = {}
    groups: dict[str, list[str]] = {}
    for gname, ch_list in raw.items():
        if missing := [c for c in ch_list if c not in eeg_set]:
            raise ValueError(f"bp.topo.electrodes(): unknown channel(s) in ROI {gname!r}: {', '.join(missing)}.")
        deduped = list(dict.fromkeys(ch_list))
        for c in deduped:
            if c in seen:
                raise ValueError(f"bp.topo.electrodes(): electrode {c!r} is in both {seen[c]!r} and {gname!r}.")
            seen[c] = gname
        groups[gname] = [c for c in deduped if c not in bad_set]
    return groups, {g: palette[i % len(palette)] for i, g in enumerate(groups)}, unnamed


def _min_pair_dist(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return math.inf
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    return float(d.min())


def _fit_font_in_circle(ax: Axes, labels: Sequence[str], radius_px: float, max_pt: float = 7.5) -> float | None:
    if not labels or radius_px <= 0:
        return None
    renderer = measure_on(ax)
    target_r = radius_px * 0.92
    probe = ax.text(0.0, 0.0, "", ha="center", va="center")
    try:
        worst = 0.0
        for lab in labels:
            probe.set(text=lab, fontproperties=house_font(10.0))
            bb = probe.get_window_extent(renderer)
            worst = max(worst, 0.5 * math.hypot(bb.width, bb.height))
        pt = min(max_pt, 10.0 * (target_r / worst)) if worst > 0 else 0.0
        while pt >= _MIN_LEGIBLE_PT:
            ok = True
            for lab in labels:
                probe.set(text=lab, fontproperties=house_font(pt))
                bb = probe.get_window_extent(renderer)
                if 0.5 * math.hypot(bb.width, bb.height) > target_r:
                    ok = False
                    break
            if ok:
                return round(pt, 2)
            pt -= 0.15
    finally:
        probe.remove()
    return None


def _roi_radius(good_pos: np.ndarray, all_pos: np.ndarray, roi_idx: list[int], r_full: float, r_small: float) -> float:
    r_roi = min(r_full, 0.45 * _min_pair_dist(good_pos[roi_idx])) if len(roi_idx) > 1 else r_full
    other = np.delete(all_pos, roi_idx, axis=0)
    if len(other):
        d_other = float(np.linalg.norm(good_pos[roi_idx, None, :] - other[None, :, :], axis=2).min())
        r_roi = min(r_roi, max(r_small, 0.92 * d_other - r_small))
    return r_roi


def _names_that_fit(ax, names, good_names, roi_idx, good_pos, all_pos, r_full, r_small, px_per_data):
    """The radius of each circle, the electrodes that get their name, and its size in points (None: no names)."""
    n_good = len(good_names)
    radii = np.full(n_good, r_small, dtype=float)
    label_idx: list[int] = []
    label_pt: float | None = None

    if names is True:
        pt_all = _fit_font_in_circle(ax, good_names, r_full * px_per_data)
        if pt_all is not None:
            radii[:], label_idx, label_pt = r_full, list(range(n_good)), pt_all
        else:
            if roi_idx:
                r_roi = _roi_radius(good_pos, all_pos, roi_idx, r_full, r_small)
                pt_roi = _fit_font_in_circle(ax, [good_names[i] for i in roi_idx], r_roi * px_per_data)
                if pt_roi is not None:
                    radii[roi_idx], label_idx, label_pt = r_roi, roi_idx, pt_roi
            if not _trial.get():
                note = "showing ROI names only" if label_idx else "hiding all names"
                print(
                    f"Electrode circles are too small for {n_good} names (>= {_MIN_LEGIBLE_PT:g} pt); {note}. "
                    "Pass a larger size_mm= or names='rois'."
                )
    elif names == "rois" and roi_idx:
        r_roi = _roi_radius(good_pos, all_pos, roi_idx, r_full, r_small)
        pt_roi = _fit_font_in_circle(ax, [good_names[i] for i in roi_idx], r_roi * px_per_data)
        if pt_roi is not None:
            radii[roi_idx], label_idx, label_pt = r_roi, roi_idx, pt_roi
        elif not _trial.get():
            print(
                f"ROI circles are too small for names (>= {_MIN_LEGIBLE_PT:g} pt); hiding names. Pass a larger size_mm=."
            )
    return radii, label_idx, label_pt


def plot_electrodes(
    info: Any,
    rois: Any = None,
    names: bool | str = True,
    *,
    ax: Axes | None = None,
    style: Any = None,
    compose: bool = False,
) -> Axes:
    """Draw a scalp electrode map with names centred inside circles and optional coloured ROIs."""
    import mne
    from mne.channels.layout import _find_topomap_coords
    from mne.viz.topomap import _draw_outlines, _make_head_outlines, _prepare_topomap_plot

    if not (isinstance(names, bool) or names == "rois"):
        raise ValueError(f"bp.topo.electrodes(): names must be True, False, or 'rois'; got {names!r}.")

    mne_info = _extract_info(info)
    all_names, bad_set = list(mne_info["ch_names"]), set(mne_info["bads"])
    eeg_idx = [i for i, t in enumerate(mne_info.get_channel_types()) if t == "eeg"]
    if not eeg_idx:
        raise ValueError("bp.topo.electrodes(): no EEG channels found in info (EOG and non-EEG channels are excluded).")

    good_idx = [i for i in eeg_idx if all_names[i] not in bad_set]
    bad_idx = [i for i in eeg_idx if all_names[i] in bad_set]
    if len(good_idx) < 2:
        raise ValueError(
            f"bp.topo.electrodes(): need at least 2 good EEG channels with positions; got {len(good_idx)}."
        )

    active = resolve_active_style(style)
    roi_groups, roi_colors, unnamed_roi = _parse_rois(rois, [all_names[i] for i in eeg_idx], bad_set, HOUSE_COLORS)
    if bad_idx and not _trial.get():
        print(f"Bad channels (shown as grey x, excluded from ROIs): {', '.join(all_names[i] for i in bad_idx)}.")

    sphere = common_sphere(mne.pick_info(mne_info, good_idx, copy=True))
    mne_info, sphere = centred(mne_info, sphere)
    good_info = mne.pick_info(mne_info, good_idx, copy=True)
    _, good_pos, _, good_names, _, sphere_out, clip_origin = _prepare_topomap_plot(good_info, "eeg", sphere=sphere)
    outlines = _make_head_outlines(sphere_out, good_pos, "head", clip_origin)
    valid_bad = [
        i
        for i in bad_idx
        if np.isfinite(mne_info["chs"][i]["loc"][:3]).all() and np.any(mne_info["chs"][i]["loc"][:3] != 0)
    ]
    bad_pos = _find_topomap_coords(mne_info, picks=valid_bad, sphere=sphere_out) if valid_bad else np.empty((0, 2))

    hx, hy = outlines["head"]
    head_cx, head_cy = float(np.mean(hx)), float(np.mean(hy))
    head_r = float(np.mean(np.hypot(hx - head_cx, hy - head_cy)))
    has_legend, n_good = bool(roi_groups) and not unnamed_roi, len(good_names)

    if ax is None:
        head_mm = 80.0 if n_good <= 36 else 110.0
        axes_mm = head_mm * 1.18  # head diameter + nose/ears margin
        fig_w_mm = min(180.0, axes_mm / 0.94)
        legend_mm = (11.0 + 5.0 * max(0, (len(roi_groups) - 1) // 3)) if has_legend else 3.0
        fig_h_mm = axes_mm / 0.94 + legend_mm
        fig = Figure(figsize=size_in((fig_w_mm * MM, fig_h_mm * MM)), dpi=300, facecolor=active.facecolor)
        FigureCanvasAgg(fig)
        b_frac = (legend_mm / fig_h_mm) if has_legend else 0.02
        ax = fig.add_axes((0.03, b_frac, 0.94, 0.97 - b_frac))
    elif not isinstance(ax, Axes):
        raise TypeError("bp.topo.electrodes(): ax must be a matplotlib Axes.")

    ax.set_facecolor(active.facecolor)
    ax.set_axis_off()
    ax.set_aspect("equal")

    before = set(ax.lines)
    _draw_outlines(ax, outlines)
    head_look = LOOKS["topomap"]["head"]
    for ln in ax.lines:
        if ln not in before:
            ln.set(color=head_look["color"], linewidth=head_look["width"], zorder=2.0)
            tag("head", ln)

    pad = head_r * 0.18
    ax.set_xlim(head_cx - head_r - pad, head_cx + head_r + pad)
    ax.set_ylim(head_cy - head_r - pad * 0.70, head_cy + head_r + pad * 1.05)
    ax.apply_aspect()

    p0 = ax.transData.transform((head_cx, head_cy))
    p1 = ax.transData.transform((head_cx + head_r, head_cy))
    px_per_data = max(abs(p1[0] - p0[0]) / max(head_r, 1e-9), 1.0)
    data_per_mm = 1.0 / (px_per_data * (25.4 / ax.figure.dpi))

    all_pos = np.vstack([good_pos, bad_pos]) if len(bad_pos) else good_pos
    d_min = _min_pair_dist(all_pos)
    r_full = min(0.475 * d_min, (_MAX_CIRCLE_DIAM_MM / 2.0) * data_per_mm)
    r_small = min(r_full, 1.35 * data_per_mm)

    ch_to_roi = {c: g for g, chs in roi_groups.items() for c in chs}
    roi_idx = [i for i, ch in enumerate(good_names) if ch in ch_to_roi]
    radii, label_idx, label_pt = _names_that_fit(
        ax, names, good_names, roi_idx, good_pos, all_pos, r_full, r_small, px_per_data
    )

    ink, label_set = active.ink, set(label_idx)
    for i, ch in enumerate(good_names):
        px, py = float(good_pos[i, 0]), float(good_pos[i, 1])
        gname = ch_to_roi.get(ch)
        face = roi_colors[gname] if gname is not None else active.facecolor
        circ = Circle((px, py), radii[i], facecolor=face, edgecolor=ink, linewidth=0.65, zorder=5.0 if gname else 4.0)
        ax.add_patch(circ)
        tag("sensor", circ)
        if i in label_set and label_pt is not None:
            txt_col = "#FFFFFF" if gname and contrast_ratio("#FFFFFF", face) >= contrast_ratio(ink, face) else ink
            t = ax.text(
                px, py, ch, ha="center", va="center", color=txt_col, fontproperties=house_font(label_pt), zorder=8.0
            )
            t._brainplot_electrode_label = True
            t._brainplot_electrode_index = i
            tag("name", t)

    if len(bad_pos):
        bad_sc = ax.scatter(
            bad_pos[:, 0],
            bad_pos[:, 1],
            s=max(12.0, (r_small * px_per_data) ** 2 * 0.9),
            marker="x",
            color="#8A94A0",
            linewidths=0.95,
            zorder=6.0,
        )
        bad_sc._brainplot_bad_sensors = True
        tag("sensor", bad_sc)

    if has_legend:
        handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                markersize=5.0,
                markerfacecolor=roi_colors[g],
                markeredgecolor=ink,
                markeredgewidth=0.6,
                label=g,
            )
            for g in roi_groups
        ]
        leg = ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=min(len(handles), 3),
            frameon=False,
            handletextpad=0.35,
            columnspacing=0.9,
            prop=house_font(active.legend_size),
        )
        tag("legend", leg)

    ax._brainplot_electrode_pos = good_pos
    ax._brainplot_electrode_names = list(good_names)
    ax._brainplot_electrode_radii = radii
    ax._brainplot_head_radius = head_r
    ax._brainplot_head_center = (head_cx, head_cy)
    ax._brainplot_roi_colors = dict(roi_colors)
    return ax
