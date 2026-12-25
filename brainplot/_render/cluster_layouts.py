"""Cluster-permutation layouts: ``columns`` (multi-contrast raster + maps) and ``waves`` (per-cluster map + ERP)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any

import numpy as np

from .._display import Display
from .._guides import ColorGuide, round_symmetric_limit, shared_rounded_vlim
from .._house import CLUSTER_CMAP, MM, TOPO, common_sphere
from .._inputs import check_mne_volts, seconds, uniform_centers
from .._masks import (
    _apply_one_cluster,
    _detect_mne_cluster_tuple,
    ci_caption_text,
    ci_half_width,
    normalize_windows,
    orient_channel_time,
    parse_ci_spec,
    resolve_mask,
)
from .._parts import call_scope, part_looks, shared_colorbar, shared_legend, size_in, tag, trial
from .._slide_helpers import centred, without_bads
from .._style import resolve_style
from ._axes import (
    apply_style,
    house_font,
    set_tick_fonts,
    style_colorbar,
    time_axis,
)
from .spectral import draw_cluster_raster
from .topomap import draw_topomap
from .waveform import plot_erp_waveform

__all__ = ["plot_cluster_columns", "plot_cluster_waves"]

_MARK_FRAC = 0.5
# Beside the looks of their parts: small dots without rings
_WHITE_DOT = dict(color="white", edge_color="black", edge_width=0.3, size=1.9)
_BLACK_DOT = dict(color="black", size=2.2)


# --------------------------------------------------------------------------- shared helpers


def _check_alpha(alpha: Any, caller: str) -> float:
    if not (isinstance(alpha, Real) and not isinstance(alpha, bool) and 0.0 < float(alpha) <= 1.0):
        raise ValueError(f"{caller}(): alpha must be between 0 and 1; got {alpha!r}.")
    return float(alpha)


def _fmt_ms(val_s: float) -> str:
    return f"{val_s * 1000.0:.0f}".replace("-", "−")


def _fmt_ms_range(lo: float, hi: float) -> str:
    return f"{_fmt_ms(lo)} to {_fmt_ms(hi)} ms" if hi < 0.0 else f"{_fmt_ms(lo)}–{_fmt_ms(hi)} ms"


def _format_cluster_p(p_val: float, n_perm: int) -> str:
    if n_perm > 0:
        floor = 1.0 / float(n_perm)
        if p_val <= floor + 1e-12:
            txt = f"{floor:.4f}".rstrip("0").rstrip(".") if floor >= 1e-4 else f"{floor:.2g}"
            return f"p < {txt}"
    return f"p = {p_val:.3f}" if p_val >= 0.001 else f"p = {p_val:.4f}".rstrip("0").rstrip(".")


def _new_mm_figure(w_mm: float, h_mm: float, facecolor: Any) -> Any:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=size_in((w_mm * MM, h_mm * MM)), dpi=300, facecolor=facecolor)
    FigureCanvasAgg(fig)
    return fig


def _mm_rect(x: float, y_top: float, w: float, h: float, W: float, H: float) -> list[float]:
    return [x / W, (H - y_top - h) / H, w / W, h / H]


def _map_cmap(active: Any, cmap: Any, default: Any) -> Any:
    """The colour map of all maps (and rasters) of one figure: ``image_cmap=``, else ``cmap=``, else ``default``."""
    with trial(), call_scope(figure="topomap"):
        image = part_looks("topomap", active)("image", base={"cmap": default}, cmap=cmap)
    return default if image is None else image["cmap"]


def _draw_short_colorbar(
    fig: Any, rect: list[float], im: Any, vlim: tuple[float, float], label: str, size: float, *, share: float
) -> None:
    """Colour bar in ``rect``, which is ``share`` of the height of its panel."""
    look = shared_colorbar()
    if look is not None:
        if look.get("length"):
            x, y, w, h = rect
            tall = h * look["length"] / share
            rect = [x, y + (h - tall) / 2, w, tall]
        bar = fig.colorbar(im, cax=fig.add_axes(rect))
        style_colorbar(bar, vlim=vlim, label=look.get("label") or label, size=look.get("size") or size)


def _centred_topomap_coords(info: Any, sphere: Any) -> np.ndarray:
    """2-D scalp coordinates in the same centred frame that ``draw_topomap`` uses."""
    from mne.channels.layout import _find_topomap_coords

    c_info, c_sphere = centred(info, sphere)
    return _find_topomap_coords(c_info, picks=np.arange(len(c_info["ch_names"])), sphere=c_sphere)


def _draw_cluster_map(
    fig: Any,
    rect: list[float],
    vec: np.ndarray,
    info: Any,
    coords: np.ndarray,
    *,
    white_idx: Sequence[int] = (),
    black_idx: Sequence[int] = (),
    unit: str,
    active: Any,
    style: Any,
    topo_kw: dict[str, Any],
) -> tuple[Any, Any]:
    """Draw one scalp map with fixed-size white/black electrode dots (contours untouched)."""
    with call_scope(figure="topomap"):
        m_ax = fig.add_axes(rect)
        apply_style(m_ax, style, mode="topomap")
        look = part_looks("topomap", active)
        im, _ = draw_topomap(vec, info, axes=m_ax, mask=None, look=look, **topo_kw)
        m_ax._brainplot_cbar_unit = unit
        others = look("significance", base=_WHITE_DOT) if len(white_idx) else None
        if others:
            dot = dict(ls="None", marker=others["marker"], ms=others["size"], mfc=others["color"], zorder=5)
            xy = coords[list(white_idx)]
            line = m_ax.plot(xy[:, 0], xy[:, 1], mec=others["edge_color"], mew=others["edge_width"], **dot)
            tag("significance", *line)
        chosen = look("sensor", base=_BLACK_DOT, show=True) if len(black_idx) else None
        if chosen:
            xy = coords[list(black_idx)]
            dot = dict(ls="None", marker="o", ms=chosen["size"], alpha=chosen["alpha"], mew=0.0, zorder=6)
            tag("sensor", *m_ax.plot(xy[:, 0], xy[:, 1], mfc=chosen["color"], **dot))
    return m_ax, im


def _hemisphere_groups(ch_names: list[str], coords: np.ndarray) -> list[tuple[str, list[int]]]:
    """Group channels Left / Midline / Right (ending in 'z' = Midline, odd = Left, even = Right, else by x) front-to-back."""
    x, y = coords[:, 0], coords[:, 1]
    tol = 0.1 * float(np.abs(x).max()) if x.size else 0.0
    by_hemi: dict[str, list[int]] = {"Left": [], "Midline": [], "Right": []}
    for i, name in enumerate(ch_names):
        last = str(name).strip()[-1:].lower()
        if last == "z":
            g = "Midline"
        elif last.isdigit():
            g = "Left" if int(last) % 2 else "Right"
        else:
            g = "Left" if x[i] < -tol else ("Right" if x[i] > tol else "Midline")
        by_hemi[g].append(i)
    groups = []
    for gname in ("Left", "Midline", "Right"):
        if by_hemi[gname]:
            by_hemi[gname].sort(key=lambda i: (-float(y[i]), ch_names[i]))
            groups.append((gname, by_hemi[gname]))
    return groups


def _make_bin_masks(
    ts: np.ndarray, windows: Sequence[tuple[Any, ...]] | None, caller: str
) -> list[tuple[np.ndarray, str]]:
    if windows is not None:
        out = []
        for w in windows:
            lo, hi = float(w[0]), float(w[1])
            m = (ts >= lo - 1e-9) & (ts <= hi + 1e-9)
            if not np.any(m):
                raise ValueError(
                    f"{caller}(): window ({lo:g}, {hi:g}) s has no samples in times ({ts[0]:g} to {ts[-1]:g} s)."
                )
            out.append((m, str(w[2]) if len(w) == 3 else _fmt_ms_range(lo, hi)))
        return out
    edges = np.linspace(float(ts[0]), float(ts[-1]), 9)
    return [
        (m, _fmt_ms_range(float(edges[k]), float(edges[k + 1])))
        for k in range(8)
        if np.any(
            m := (ts >= edges[k] - 1e-12) & ((ts < edges[k + 1] - 1e-12) if k < 7 else (ts <= edges[k + 1] + 1e-12))
        )
    ]


# --------------------------------------------------------------------------- A1: columns


def _unpack_contrast(
    title: str,
    item: Any,
    *,
    mask_arg: Any,
    n_contrasts: int,
    ts: np.ndarray,
    ch_names: Sequence[str] | None,
    info: Any,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, list[str], bool]:
    caller = "bp.stats.raster_topomap"
    detected = _detect_mne_cluster_tuple(item)
    from_mne = detected is not None
    if from_mne:
        if detected[0] is None:
            raise ValueError(
                f"{caller}(): contrast {title!r} is a 2-tuple without t_obs; pass (t_obs, clusters, p_values, h0)."
            )
        raw, item_mask = np.asarray(detected[0], dtype=float), item
    else:
        raw = np.asarray(item, dtype=float)
        if isinstance(mask_arg, Mapping):
            item_mask = mask_arg.get(title)
        elif mask_arg is not None:
            if n_contrasts > 1:
                raise ValueError(f"{caller}(): with a dict of plain arrays, pass mask={{title: bool_array, ...}}.")
            item_mask = mask_arg
        else:
            item_mask = None

    if raw.ndim != 2 or not all(raw.shape):
        raise ValueError(f"{caller}(): contrast {title!r} must be a 2-D array or MNE 4-tuple; got shape {raw.shape}.")
    arr, resolved_ch, transposed = orient_channel_time(raw, times=ts, ch_names=ch_names, info=info)
    expected = (len(resolved_ch), len(ts))
    if arr.shape != expected:
        raise ValueError(
            f"{caller}(): contrast {title!r} has shape {raw.shape}, expected {expected} or {(expected[1], expected[0])}."
        )
    if not np.isfinite(arr).any() or np.isinf(arr).any():
        raise ValueError(f"{caller}(): contrast {title!r} contains non-finite values.")
    if item_mask is None:
        sig = np.zeros(arr.shape, dtype=bool)
    else:
        sig = np.asarray(
            resolve_mask(
                item_mask, expected_shape=arr.shape, times=ts, alpha=alpha, allow_transpose=True, transposed=transposed
            )[0],
            dtype=bool,
        )
    return arr, sig, list(resolved_ch), from_mne


def _columns_caption(
    parsed: list[dict[str, Any]], *, statistic: str, alpha: float, has_mne: bool, has_mask: bool, custom_windows: bool
) -> str:
    outline = (
        f"; black outlines mark significant clusters (p < {alpha:g})"
        if has_mne
        else ("; black outlines mark the supplied significance mask" if has_mask else "")
    )
    parts = [
        f"Rasters show the {statistic}-statistic per electrode and time (Left, Midline, Right, anterior to posterior){outline}.",
        f"Scalp maps show the mean {statistic} of each {'given time window' if custom_windows else 'time bin'} on a shared scale; "
        "white dots mark electrodes significant in at least half of the bin's samples.",
    ]
    if empty := [e["title"] for e in parsed if not e["has_sig"]]:
        parts.append(f"No significant cluster was found for {', '.join(empty)}.")
    return " ".join(parts)


def _parse_columns_contrasts(
    contrasts: Mapping[str, Any],
    *,
    mask: Any,
    ts: np.ndarray,
    ch_names: Sequence[str] | None,
    info: Any,
    alpha_f: float,
) -> tuple[list[dict[str, Any]], Any, bool]:
    n_contrasts, parsed, use_info, has_mne = len(contrasts), [], info.copy(), False
    has_bads = bool(use_info.get("bads"))
    for title, item in contrasts.items():
        arr, sig, resolved_ch, from_mne = _unpack_contrast(
            str(title), item, mask_arg=mask, n_contrasts=n_contrasts, ts=ts, ch_names=ch_names, info=info, alpha=alpha_f
        )
        has_mne |= from_mne
        if has_bads and arr.shape[0] == len(info["ch_names"]):
            good = [i for i, c in enumerate(info["ch_names"]) if c not in info["bads"]]
            arr_t, use_info = without_bads(arr.T, info)
            arr, sig, resolved_ch = arr_t.T, without_bads(sig.T, info)[0].T.astype(bool), [resolved_ch[i] for i in good]
        parsed.append({"title": str(title), "arr": arr, "sig": sig, "ch": resolved_ch, "has_sig": bool(sig.any())})
    return parsed, use_info, has_mne


def _columns_vlims(
    parsed: list[dict[str, Any]],
    all_vecs: list[np.ndarray],
    use_info: Any,
    *,
    vlim: tuple[float, float] | None,
    statistic: str,
    sphere: Any,
) -> tuple[float, float, float, float]:
    if vlim is not None:
        rvmin = tvmin = float(vlim[0])
        rvmax = tvmax = float(vlim[1])
        return rvmin, rvmax, tvmin, tvmax
    rv = round_symmetric_limit(max(max(float(np.nanmax(np.abs(e["arr"]))) for e in parsed), 1e-6))
    rvmin, rvmax = (0.0, rv) if statistic == "F" else (-rv, rv)
    tv = shared_rounded_vlim(all_vecs, use_info, sphere=sphere)[1]
    tvmin, tvmax = (0.0, tv) if statistic == "F" else (-tv, tv)
    return rvmin, rvmax, tvmin, tvmax


def _columns_geometry(n_contrasts: int, n_maps: int, groups: list[tuple[str, list[int]]]) -> dict[str, Any]:
    W = 180.0 if n_contrasts > 1 or n_maps >= 6 else 155.0
    left_m, right_m, top_m, bottom_m = 25.0, 15.0, 9.0, 5.0
    col_gap = 6.0 if n_contrasts > 1 else 0.0
    cw = (W - left_m - right_m - (n_contrasts - 1) * col_gap) / n_contrasts
    row_h_mm = float(np.clip(54.0 / max(sum(len(idx) for _, idx in groups), 1), 0.78, 1.85))
    hemi_gap = 2.4
    sub_h = [row_h_mm * len(idx) for _, idx in groups]
    raster_block_h = sum(sub_h) + hemi_gap * max(0, len(groups) - 1)
    map_gap = 1.6
    map_mm = min(21.0, (W - left_m - right_m - max(0, n_maps - 1) * map_gap) / max(n_maps, 1))
    topo_row_pitch, mid_gap = map_mm + 8.5, 15.0
    H = top_m + raster_block_h + mid_gap + n_contrasts * topo_row_pitch - 3.0 + bottom_m
    g_tops, y_cur = [], top_m
    for h_i in sub_h:
        g_tops.append(y_cur)
        y_cur += h_i + hemi_gap
    return {
        "W": W,
        "H": H,
        "left_m": left_m,
        "right_m": right_m,
        "top_m": top_m,
        "col_gap": col_gap,
        "cw": cw,
        "row_h_mm": row_h_mm,
        "sub_h": sub_h,
        "g_tops": g_tops,
        "raster_block_h": raster_block_h,
        "map_gap": map_gap,
        "map_mm": map_mm,
        "topo_row_pitch": topo_row_pitch,
        "mid_gap": mid_gap,
        "cbar_x": W - right_m + 3.0,
        "cbar_w": 2.2,
    }


def _draw_columns_rasters(
    fig: Any,
    parsed: list[dict[str, Any]],
    groups: list[tuple[str, list[int]]],
    ch_list: list[str],
    ts: np.ndarray,
    *,
    raster_palette: Any,
    rvmin: float,
    rvmax: float,
    statistic: str,
    active: Any,
    style: Any,
    geom: dict[str, Any],
) -> tuple[Any, Any]:
    W, H, left_m, cw, col_gap = geom["W"], geom["H"], geom["left_m"], geom["cw"], geom["col_gap"]
    sub_h, g_tops, row_h_mm = geom["sub_h"], geom["g_tops"], geom["row_h_mm"]
    raster_im = primary_ax = None
    tick_stride = max(1, int(np.ceil(2.4 / row_h_mm)))
    for c_idx, entry in enumerate(parsed):
        x0 = left_m + c_idx * (cw + col_gap)
        for g_idx, (gname, g_inds) in enumerate(groups):
            ax = fig.add_axes(_mm_rect(x0, g_tops[g_idx], cw, sub_h[g_idx], W, H))
            apply_style(ax, style, mode="cluster")
            raster_im = draw_cluster_raster(
                ax, entry["arr"][g_inds], entry["sig"][g_inds], "full", ts, raster_palette, rvmin, rvmax
            )
            tag("image", raster_im)
            if ts[0] <= 0.0 <= ts[-1]:
                tag("event_line", ax.axvline(0.0, color=active.zero_v_color, lw=active.zero_v_lw, ls="--", zorder=3))
            keep = np.arange(0, len(g_inds), tick_stride)
            ax.set_yticks(keep)
            if c_idx == 0:
                ax.set_yticklabels(
                    [ch_list[g_inds[k]] for k in keep], fontproperties=house_font(5.0), color=active.muted
                )
                ax.tick_params(axis="y", length=1.8, pad=2.0)
                yc = g_tops[g_idx] + sub_h[g_idx] / 2.0
                lbl = {"Left": "L", "Midline": "M", "Right": "R"}[gname] if sub_h[g_idx] < 9.5 else gname
                fig.text(
                    4.0 / W,
                    (H - yc) / H,
                    lbl,
                    rotation=90,
                    ha="center",
                    va="center",
                    fontproperties=house_font(6.0),
                    color=active.ink,
                )
            else:
                ax.set_yticklabels([])
                ax.tick_params(axis="y", length=1.5)
            if g_idx == len(groups) - 1:
                time_axis(ax, ts, "ms", mode="cluster", style=active)
                ax.xaxis.label.set_fontsize(6.5)
                ax.tick_params(axis="x", labelsize=5.5, length=2.0, pad=2.0)
                set_tick_fonts(ax)
                if c_idx == 0:
                    primary_ax = ax
            else:
                ax.tick_params(axis="x", bottom=False, labelbottom=False)
                ax.spines["bottom"].set_visible(False)
            if g_idx == 0:
                ax.set_title(
                    entry["title"], fontproperties=house_font(7.0), fontweight="bold", color=active.ink, pad=4.0
                )

    raster_block_h = geom["raster_block_h"]
    cbar_h = min(raster_block_h, max(20.0, raster_block_h * 0.72))
    _draw_short_colorbar(
        fig,
        _mm_rect(geom["cbar_x"], geom["top_m"] + (raster_block_h - cbar_h) / 2.0, geom["cbar_w"], cbar_h, W, H),
        raster_im,
        (rvmin, rvmax),
        statistic,
        5.5,
        share=cbar_h / raster_block_h,
    )
    return raster_im, primary_ax


def _draw_columns_topomaps(
    fig: Any,
    parsed: list[dict[str, Any]],
    use_info: Any,
    coords: np.ndarray,
    *,
    topo_kw: dict[str, Any],
    tvmin: float,
    tvmax: float,
    statistic: str,
    active: Any,
    style: Any,
    geom: dict[str, Any],
) -> Any:
    W, H, left_m, map_mm, map_gap = geom["W"], geom["H"], geom["left_m"], geom["map_mm"], geom["map_gap"]
    topo_top = geom["top_m"] + geom["raster_block_h"] + geom["mid_gap"]
    row_im = None
    for r_idx, entry in enumerate(parsed):
        y_row = topo_top + r_idx * geom["topo_row_pitch"]
        row_txt = entry["title"] if entry["has_sig"] else f"{entry['title']}\n(no significant cluster)"
        fig.text(
            (left_m - 2.0) / W,
            (H - (y_row + map_mm / 2.0)) / H,
            row_txt,
            ha="right",
            va="center",
            multialignment="right",
            fontproperties=house_font(5.5),
            color=active.ink,
        )
        for m_idx, (vec, white_idx, b_lbl) in enumerate(entry["maps"]):
            mx = left_m + m_idx * (map_mm + map_gap)
            _, row_im = _draw_cluster_map(
                fig,
                _mm_rect(mx, y_row, map_mm, map_mm, W, H),
                vec,
                use_info,
                coords,
                white_idx=white_idx,
                unit=statistic,
                active=active,
                style=style,
                topo_kw=topo_kw,
            )
            fig.text(
                (mx + map_mm / 2.0) / W,
                (H - (y_row - 1.0)) / H,
                b_lbl,
                ha="center",
                va="bottom",
                fontproperties=house_font(5.2),
                color=active.ink,
            )
        rc_h = 0.65 * map_mm
        _draw_short_colorbar(
            fig,
            _mm_rect(geom["cbar_x"], y_row + (map_mm - rc_h) / 2.0, geom["cbar_w"], rc_h, W, H),
            row_im,
            (tvmin, tvmax),
            statistic,
            5.2,
            share=rc_h / map_mm,
        )
    return row_im


def plot_cluster_columns(
    contrasts: Mapping[str, Any],
    *,
    times: Any,
    info: Any,
    ch_names: Sequence[str] | None = None,
    windows: tuple[float, float] | Sequence[tuple[float, float]] | None = None,
    mask: Any = None,
    alpha: float = 0.05,
    vlim: tuple[float, float] | None = None,
    cmap: str | None = None,
    statistic: str = "t",
    style: Any = None,
) -> Display:
    """Multi-contrast cluster-permutation ``columns`` layout (1 to 3 contrasts side by side)."""
    import mne
    from matplotlib import colormaps

    caller = "bp.stats.raster_topomap"
    if not isinstance(contrasts, Mapping) or not (1 <= len(contrasts) <= 3):
        raise ValueError(
            f"{caller}() supports 1 to 3 contrasts side by side; got {len(contrasts) if isinstance(contrasts, Mapping) else 0}."
        )
    if not isinstance(info, mne.Info) or len(info["ch_names"]) < 2:
        raise ValueError(f"{caller}() requires info= (an mne.Info with at least 2 channels).")
    if times is None:
        raise ValueError(f"{caller}() requires times= (1-D array in seconds).")
    if statistic not in ("t", "F"):
        raise ValueError(f"{caller}(): statistic must be 't' or 'F'; got {statistic!r}.")
    alpha_f = _check_alpha(alpha, caller)
    if isinstance(mask, Mapping) and (extra := sorted(set(mask) - set(contrasts))):
        raise ValueError(f"{caller}(): mask has keys not in contrasts: {extra}.")

    ts = seconds(times)
    uniform_centers(ts, name="times")
    active = resolve_style(style)
    parsed, use_info, has_mne = _parse_columns_contrasts(
        contrasts, mask=mask, ts=ts, ch_names=ch_names, info=info, alpha_f=alpha_f
    )

    ch_list = parsed[0]["ch"]
    sphere = common_sphere(use_info)
    coords = _centred_topomap_coords(use_info, sphere)
    groups = _hemisphere_groups(ch_list, coords)
    bin_defs = _make_bin_masks(ts, normalize_windows(windows), caller)

    all_vecs = []
    for entry in parsed:
        entry["maps"] = []
        for b_mask, b_lbl in bin_defs:
            vec = np.nanmean(entry["arr"][:, b_mask], axis=1)
            entry["maps"].append((vec, np.flatnonzero(entry["sig"][:, b_mask].mean(axis=1) >= _MARK_FRAC), b_lbl))
            all_vecs.append(vec)

    rvmin, rvmax, tvmin, tvmax = _columns_vlims(
        parsed, all_vecs, use_info, vlim=vlim, statistic=statistic, sphere=sphere
    )
    use_cmap = _map_cmap(active, cmap, CLUSTER_CMAP["F"] if statistic == "F" else active.cmap)
    raster_palette = (colormaps.get_cmap(use_cmap) if isinstance(use_cmap, str) else use_cmap).with_extremes(
        bad="white"
    )

    geom = _columns_geometry(len(contrasts), len(bin_defs), groups)
    fig = _new_mm_figure(geom["W"], geom["H"], active.facecolor)
    raster_im, primary_ax = _draw_columns_rasters(
        fig,
        parsed,
        groups,
        ch_list,
        ts,
        raster_palette=raster_palette,
        rvmin=rvmin,
        rvmax=rvmax,
        statistic=statistic,
        active=active,
        style=style,
        geom=geom,
    )
    topo_kw = dict(
        vlim=(tvmin, tvmax),
        cmap=use_cmap,
        sensors=False,
        sphere=sphere,
        extrapolate=TOPO["extrapolate"],
        image_interp=TOPO["image_interp"],
    )
    row_im = _draw_columns_topomaps(
        fig,
        parsed,
        use_info,
        coords,
        topo_kw=topo_kw,
        tvmin=tvmin,
        tvmax=tvmax,
        statistic=statistic,
        active=active,
        style=style,
        geom=geom,
    )

    guides = [
        ColorGuide(cmap=im.get_cmap(), norm=im.norm, unit=statistic, quantity=statistic)
        for im in (raster_im, row_im)
        if im is not None
    ]
    disp = Display(fig, primary_ax, kind="cluster_columns", guides=guides)
    disp.caption(
        _columns_caption(
            parsed,
            statistic=statistic,
            alpha=alpha_f,
            has_mne=has_mne,
            has_mask=mask is not None,
            custom_windows=windows is not None,
        )
    )
    return disp


# --------------------------------------------------------------------------- A2: waves


def _load_evoked_condition(obj: Any, cond_name: str, caller: str) -> tuple[np.ndarray, np.ndarray, list[str], Any]:
    import mne
    from ..stats import _as_3d_subject_tensor

    ev_list = (
        [obj]
        if isinstance(obj, mne.Evoked)
        else (list(obj) if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)) else [])
    )
    if not ev_list or not all(isinstance(ev, mne.Evoked) for ev in ev_list):
        raise ValueError(
            f"{caller}(): condition {cond_name!r} must be an mne.Evoked or a non-empty sequence of mne.Evoked objects."
        )
    for ev in ev_list:
        check_mne_volts(ev.data, caller)
    return _as_3d_subject_tensor(ev_list, "topomap_waveform", cond_name)


def _extract_clusters(
    result: Any, *, n_times: int, n_ch: int, alpha: float, caller: str
) -> tuple[np.ndarray, list[tuple[np.ndarray, float]], int]:
    detected = _detect_mne_cluster_tuple(result) if isinstance(result, tuple) and len(result) == 4 else None
    if detected is None or detected[0] is None:
        raise ValueError(
            f"{caller}() requires an MNE cluster test result (t_obs, clusters, p_values, h0), not a union mask — "
            "each cluster needs its own cells and p-value. Use bp.stats.raster_topomap(...) for a union mask."
        )
    t_obs, raw_clusters, pvals, h0 = np.asarray(detected[0], dtype=float), detected[1], detected[2], result[3]
    n_perm = len(h0) if h0 is not None else 0
    if t_obs.ndim != 2:
        raise ValueError(f"{caller}(): t_obs must be 2-D (times x channels); got shape {t_obs.shape}.")

    transposed = False
    if t_obs.shape == (n_times, n_ch):
        t_txc = t_obs
    elif n_times != n_ch and t_obs.shape == (n_ch, n_times):
        t_txc, transposed = t_obs.T, True
    else:
        raise ValueError(
            f"{caller}(): t_obs shape {t_obs.shape} does not match times ({n_times}) x channels ({n_ch}). "
            "If the cluster test ran on part of the epoch, pass times= for the tested samples."
        )

    sig_list = []
    for clu, p in zip(raw_clusters, pvals):
        if np.isfinite(p) and float(p) < alpha:
            cmask = np.zeros(t_obs.shape, dtype=bool)
            _apply_one_cluster(cmask, clu, t_obs.shape)
            cmask = cmask.T if transposed else cmask
            if cmask.any():
                sig_list.append((cmask, float(p)))
    return t_txc, sig_list, n_perm


def _waves_caption(
    selected: list[dict[str, Any]],
    *,
    name_a: str,
    name_b: str,
    ci: Any,
    n_perm: int,
    alpha: float,
    total_clusters: int,
    truncated: bool,
) -> str:
    chosen = "; ".join(f"Cluster {it['id']}: {', '.join(it['picks'])}" for it in selected)
    band = f", and shaded bands show the {ci_txt}" if (ci_txt := ci_caption_text(ci)) else ""
    perm = (
        f"Cluster-level significance used {n_perm} permutations (alpha = {alpha:g})."
        if n_perm > 0
        else f"Clusters are shown at alpha = {alpha:g}."
    )
    extra = f" Showing clusters 1–6 of {total_clusters} significant clusters." if truncated else ""
    return (
        f"Scalp maps show {name_a} minus {name_b} in µV, averaged over ±25 ms around each cluster's peak "
        "(the time of the largest summed |t| in the cluster), clipped to the cluster's time span. "
        f"Black dots: electrodes averaged in the waveforms ({chosen}). "
        f"Waveforms show grand-average condition ERPs across the whole epoch; grey shading marks each cluster's time span{band}. "
        f"{perm}{extra} "
        "The test is about the cluster as a whole; its times and electrodes are descriptive (Sassenhagen & Draschkow, 2019)."
    )


def _select_wave_clusters(
    raw_sig: list[tuple[np.ndarray, float]],
    stat_times: np.ndarray,
    *,
    clusters: Sequence[int] | None,
    caller: str,
) -> tuple[list[dict[str, Any]], int, bool]:
    cluster_items = [
        {
            "cmask": cm,
            "p": p,
            "t_inds": (ti := np.flatnonzero(cm.any(axis=1))),
            "ch_inds": np.flatnonzero(cm.any(axis=0)),
            "t_start": float(stat_times[ti[0]]),
            "t_end": float(stat_times[ti[-1]]),
        }
        for cm, p in raw_sig
    ]
    cluster_items.sort(key=lambda d: (d["p"], d["t_start"]))
    for cid, item in enumerate(cluster_items, start=1):
        item["id"] = cid

    total_clusters = len(cluster_items)
    truncated = clusters is None and total_clusters > 6
    if clusters is None:
        selected = cluster_items[:6]
        if truncated:
            print(
                f"Showing clusters 1–6 of {total_clusters} significant clusters; pass clusters={list(range(7, total_clusters + 1))!r} to draw the others."
            )
        return selected, total_clusters, truncated

    req = [int(c) for c in clusters]
    if not req or len(req) > 6 or any(c < 1 or c > total_clusters for c in req):
        raise ValueError(
            f"{caller}(): clusters= must select 1 to 6 cluster numbers in 1..{total_clusters}; got {req!r}."
        )
    return [cluster_items[c - 1] for c in req], total_clusters, truncated


def _resolve_wave_picks(
    selected: list[dict[str, Any]],
    t_txc: np.ndarray,
    ch_names: list[str],
    *,
    picks: Sequence[str] | str | Mapping[int, Sequence[str] | str] | None,
    total_clusters: int,
    caller: str,
) -> None:
    from .._auto import say

    if isinstance(picks, Mapping) and (
        bad_k := [k for k in picks if not (isinstance(k, int) and 1 <= k <= total_clusters)]
    ):
        raise ValueError(f"{caller}(): picks dict has unknown cluster numbers {bad_k} (valid: 1..{total_clusters}).")

    auto_chosen: dict[int, list[str]] = {}
    for item in selected:
        cid = item["id"]
        if picks is None or (isinstance(picks, Mapping) and cid not in picks):
            ch_score = np.where(item["cmask"], np.abs(t_txc), 0.0).sum(axis=0)
            chosen = [ch_names[i] for i in sorted(item["ch_inds"].tolist(), key=lambda i: (-float(ch_score[i]), i))[:6]]
            auto_chosen[cid] = chosen
        else:
            raw_p = picks[cid] if isinstance(picks, Mapping) else picks
            chosen = [raw_p] if isinstance(raw_p, str) else [str(c) for c in raw_p]
        if not chosen or (unknown := [c for c in chosen if c not in ch_names]):
            raise ValueError(f"{caller}(): unknown or empty picks {unknown if chosen else chosen!r} for Cluster {cid}.")
        item["picks"] = chosen
    if auto_chosen:
        say({"picks": selected[0]["picks"] if len(selected) == 1 else auto_chosen})


def _prepare_wave_cluster_data(
    selected: list[dict[str, Any]],
    tensor_a: np.ndarray,
    tensor_b: np.ndarray,
    t_txc: np.ndarray,
    epoch_times: np.ndarray,
    stat_times: np.ndarray,
    ch_names: list[str],
    *,
    ci: Any,
    ci_kind: str,
    caller: str,
) -> tuple[list[np.ndarray], float, float]:
    diff_uv = (tensor_a.mean(axis=0) - tensor_b.mean(axis=0)) * 1e6
    all_map_vecs, y_min, y_max = [], np.inf, -np.inf
    for item in selected:
        cmask, t_inds = item["cmask"], item["t_inds"]
        peak_idx = int(t_inds[int(np.argmax(np.where(cmask, np.abs(t_txc), 0.0).sum(axis=1)[t_inds]))])
        peak_s = float(stat_times[peak_idx])
        win_lo, win_hi = max(peak_s - 0.025, item["t_start"]), min(peak_s + 0.025, item["t_end"])
        ep_win = (epoch_times >= win_lo - 1e-9) & (epoch_times <= win_hi + 1e-9)
        vec_uv = (
            diff_uv[:, ep_win].mean(axis=1)
            if np.any(ep_win)
            else diff_uv[:, int(np.argmin(np.abs(epoch_times - peak_s)))]
        )
        pick_idx = [ch_names.index(c) for c in item["picks"]]

        roi_a, roi_b = tensor_a[:, pick_idx, :].mean(axis=1) * 1e6, tensor_b[:, pick_idx, :].mean(axis=1) * 1e6
        tr_a, tr_b = roi_a.mean(axis=0), roi_b.mean(axis=0)
        hw_a = (
            ci_half_width(roi_a, ci, what=f"{caller}() needs at least 2 Evokeds per condition")
            if ci_kind != "none"
            else None
        )
        hw_b = (
            ci_half_width(roi_b, ci, what=f"{caller}() needs at least 2 Evokeds per condition")
            if ci_kind != "none"
            else None
        )
        lo_a, hi_a = (tr_a - hw_a, tr_a + hw_a) if hw_a is not None else (tr_a, tr_a)
        lo_b, hi_b = (tr_b - hw_b, tr_b + hw_b) if hw_b is not None else (tr_b, tr_b)
        y_min, y_max = (
            min(y_min, float(np.min(lo_a)), float(np.min(lo_b))),
            max(y_max, float(np.max(hi_a)), float(np.max(hi_b))),
        )
        item.update(
            peak_s=peak_s,
            vec_uv=vec_uv,
            pick_idx=pick_idx,
            tr_a=tr_a,
            tr_b=tr_b,
            hw_a=hw_a,
            hw_b=hw_b,
        )
        all_map_vecs.append(vec_uv)

    span_y = max(y_max - y_min, 1e-6)
    return all_map_vecs, y_min - 0.08 * span_y, y_max + 0.08 * span_y


def _waves_layout_geometry(n_blocks: int) -> dict[str, Any]:
    ncols = 1 if n_blocks == 1 else 2
    nrows = (n_blocks + ncols - 1) // ncols
    if ncols == 1:
        W, top_m, bottom_m, col_w, cols_x, map_mm, cbar_w, cbar_gap, row_gap, title_size = (
            136.0,
            9.0,
            17.0,
            126.0,
            [5.0],
            26.0,
            2.0,
            1.5,
            14.0,
            7.0,
        )
    else:
        W, top_m, bottom_m, col_w, map_mm, cbar_w, cbar_gap, row_gap, title_size = (
            180.0,
            9.0,
            17.0,
            83.0,
            19.0,
            1.8,
            1.2,
            14.5,
            6.2,
        )
        cols_x = [4.0, 4.0 + col_w + 6.0]
    wave_offset, pitch = map_mm + cbar_gap + cbar_w + 15.0, map_mm + row_gap
    H = top_m + nrows * pitch - row_gap + bottom_m
    return {
        "W": W,
        "H": H,
        "ncols": ncols,
        "top_m": top_m,
        "col_w": col_w,
        "cols_x": cols_x,
        "map_mm": map_mm,
        "cbar_w": cbar_w,
        "cbar_gap": cbar_gap,
        "title_size": title_size,
        "wave_offset": wave_offset,
        "pitch": pitch,
    }


def _draw_wave_cluster_block(
    fig: Any,
    item: dict[str, Any],
    idx: int,
    *,
    n_blocks: int,
    geom: dict[str, Any],
    use_info: Any,
    coords: np.ndarray,
    epoch_times: np.ndarray,
    tvmin: float,
    tvmax: float,
    ylo: float,
    yhi: float,
    name_a: str,
    name_b: str,
    n_perm: int,
    ci_label: str | None,
    active: Any,
    style: Any,
    topo_kw: dict[str, Any],
) -> tuple[Any, Any]:
    W, H, ncols, map_mm = geom["W"], geom["H"], geom["ncols"], geom["map_mm"]
    r, cc = divmod(idx, ncols)
    y_top, map_x = geom["top_m"] + r * geom["pitch"], geom["cols_x"][cc]
    wave_x, n_clu_ch = map_x + geom["wave_offset"], len(item["ch_inds"])
    fig.text(
        map_x / W,
        (H - (y_top - 1.6)) / H,
        f"Cluster {item['id']}: {_fmt_ms(item['t_start'])}–{_fmt_ms(item['t_end'])} ms, "
        f"{_format_cluster_p(item['p'], n_perm)}, {n_clu_ch} {'channel' if n_clu_ch == 1 else 'channels'}",
        ha="left",
        va="bottom",
        fontproperties=house_font(geom["title_size"] * active.font_scale),
        fontweight="bold",
        color=active.ink,
    )
    _, last_im = _draw_cluster_map(
        fig,
        _mm_rect(map_x, y_top, map_mm, map_mm, W, H),
        item["vec_uv"],
        use_info,
        coords,
        black_idx=item["pick_idx"],
        unit="µV",
        active=active,
        style=style,
        topo_kw=topo_kw,
    )
    fig.text(
        (map_x + map_mm / 2.0) / W,
        (H - (y_top + map_mm + 1.2)) / H,
        f"peak {_fmt_ms(item['peak_s'])} ms",
        ha="center",
        va="top",
        fontproperties=house_font(5.5 * active.font_scale),
        color=active.ink,
    )
    cb_h = 0.65 * map_mm
    _draw_short_colorbar(
        fig,
        _mm_rect(map_x + map_mm + geom["cbar_gap"], y_top + (map_mm - cb_h) / 2.0, geom["cbar_w"], cb_h, W, H),
        last_im,
        (tvmin, tvmax),
        "µV",
        5.2,
        share=cb_h / map_mm,
    )

    w_ax = fig.add_axes(_mm_rect(wave_x, y_top, geom["cols_x"][cc] + geom["col_w"] - wave_x, map_mm, W, H))
    with call_scope(figure="waveform"):
        plot_erp_waveform(
            np.stack([item["tr_a"], item["tr_b"]]),
            times=epoch_times,
            unit="uV",
            labels=[name_a, name_b],
            ci=None if item["hw_a"] is None else np.stack([item["hw_a"], item["hw_b"]]),
            band_label=None if item["hw_a"] is None else ci_label,
            mask_window=(item["t_start"], item["t_end"]),
            ylim=(ylo, yhi),
            roi_label=False,
            compose=True,
            ax=w_ax,
            style=style,
        )
    w_ax.set_ylabel("µV")
    if idx + ncols < n_blocks:
        w_ax.set_xlabel("")
        w_ax.set_xticklabels([])
    return w_ax, last_im


def _draw_waves_legend(fig: Any, first_ax: Any, *, H: float, active: Any) -> None:
    look = shared_legend(active)
    if look is None:
        return
    handles, labels = first_ax.get_legend_handles_labels()
    leg = fig.legend(
        handles,
        labels,
        ncol=look["ncol"] or 2,
        frameon=False,
        prop=house_font(look["size"]),
        loc="lower center",
        bbox_to_anchor=(0.5, 2.5 / H),
        handlelength=1.8,
        columnspacing=1.4,
        borderaxespad=0.0,
    )
    for txt in leg.get_texts():
        txt.set_color(look["color"] or active.ink)
    tag("legend", leg)


def plot_cluster_waves(
    result: Any,
    conditions: Mapping[str, Any] | None = None,
    *,
    picks: Sequence[str] | str | Mapping[int, Sequence[str] | str] | None = None,
    times: Any = None,
    alpha: float = 0.05,
    ci: Any = None,
    clusters: Sequence[int] | None = None,
    vlim: tuple[float, float] | None = None,
    cmap: str | None = None,
    style: Any = None,
) -> Display:
    """Cluster-permutation ``waves`` layout: one peak µV-difference topomap + condition ERPs per cluster."""
    import mne
    from ..stats import _validate_paired_evokeds

    caller = "bp.stats.topomap_waveform"
    alpha_f = _check_alpha(alpha, caller)
    if not isinstance(conditions, Mapping) or len(conditions) != 2:
        raise ValueError(f"{caller}() requires conditions= with exactly two conditions (e.g. {{'Face': a, 'Car': b}}).")
    ci_kind, _ = parse_ci_spec(ci)

    (name_a, raw_a), (name_b, raw_b) = [(str(k), v) for k, v in conditions.items()]
    tensor_a, ep_times_a, ch_a, info_a = _load_evoked_condition(raw_a, name_a, caller)
    tensor_b, ep_times_b, ch_b, info_b = _load_evoked_condition(raw_b, name_b, caller)
    _validate_paired_evokeds("topomap_waveform", name_a, ch_a, ep_times_a, info_a, name_b, ch_b, ep_times_b, info_b)

    epoch_times, stat_times = ep_times_a, (seconds(times) if times is not None else ep_times_a)
    bads = set(info_a.get("bads") or [])
    good_idx = [i for i, ch in enumerate(ch_a) if ch not in bads]
    use_all_ch = True
    if isinstance(result, tuple) and len(result) == 4 and isinstance(result[0], np.ndarray) and result[0].ndim == 2:
        t_shape = result[0].shape
        use_all_ch = (len(ch_a) in t_shape) and (len(good_idx) not in t_shape or len(ch_a) == len(good_idx))

    t_txc, raw_sig, n_perm = _extract_clusters(
        result, n_times=len(stat_times), n_ch=len(ch_a) if use_all_ch else len(good_idx), alpha=alpha_f, caller=caller
    )
    if bads:
        if use_all_ch:
            t_txc, raw_sig = t_txc[:, good_idx], [(cm[:, good_idx], p) for cm, p in raw_sig if cm[:, good_idx].any()]
        tensor_a, tensor_b = tensor_a[:, good_idx, :], tensor_b[:, good_idx, :]
        ch_names, use_info = [ch_a[i] for i in good_idx], mne.pick_info(info_a, good_idx, copy=True)
    else:
        ch_names, use_info = list(ch_a), info_a.copy()

    if not raw_sig:
        raise ValueError(
            f"{caller}(): no significant clusters at alpha={alpha_f:g}. Use bp.stats.raster_topomap(...) instead."
        )

    selected, total_clusters, truncated = _select_wave_clusters(raw_sig, stat_times, clusters=clusters, caller=caller)
    _resolve_wave_picks(selected, t_txc, ch_names, picks=picks, total_clusters=total_clusters, caller=caller)
    all_map_vecs, ylo, yhi = _prepare_wave_cluster_data(
        selected,
        tensor_a,
        tensor_b,
        t_txc,
        epoch_times,
        stat_times,
        ch_names,
        ci=ci,
        ci_kind=ci_kind,
        caller=caller,
    )

    sphere = common_sphere(use_info)
    coords = _centred_topomap_coords(use_info, sphere)
    active = resolve_style(style)
    tvmin, tvmax = (
        (float(vlim[0]), float(vlim[1]))
        if vlim is not None
        else shared_rounded_vlim(all_map_vecs, use_info, sphere=sphere)
    )
    use_cmap = _map_cmap(active, cmap, active.cmap)

    geom = _waves_layout_geometry(len(selected))
    fig = _new_mm_figure(geom["W"], geom["H"], active.facecolor)
    topo_kw = dict(
        vlim=(tvmin, tvmax),
        cmap=use_cmap,
        sensors=False,
        sphere=sphere,
        extrapolate=TOPO["extrapolate"],
        image_interp=TOPO["image_interp"],
    )

    wf_axes, last_im = [], None
    for idx, item in enumerate(selected):
        w_ax, last_im = _draw_wave_cluster_block(
            fig,
            item,
            idx,
            n_blocks=len(selected),
            geom=geom,
            use_info=use_info,
            coords=coords,
            epoch_times=epoch_times,
            tvmin=tvmin,
            tvmax=tvmax,
            ylo=ylo,
            yhi=yhi,
            name_a=name_a,
            name_b=name_b,
            n_perm=n_perm,
            ci_label=ci_caption_text(ci),
            active=active,
            style=style,
            topo_kw=topo_kw,
        )
        wf_axes.append(w_ax)

    _draw_waves_legend(fig, wf_axes[0], H=geom["H"], active=active)
    guides = (
        [ColorGuide(cmap=last_im.get_cmap(), norm=last_im.norm, unit="µV", quantity="µV")]
        if last_im is not None
        else []
    )
    disp = Display(fig, wf_axes[0], kind="cluster_waves", guides=guides)
    disp.caption(
        _waves_caption(
            selected,
            name_a=name_a,
            name_b=name_b,
            ci=ci,
            n_perm=n_perm,
            alpha=alpha_f,
            total_clusters=total_clusters,
            truncated=truncated,
        )
    )
    return disp
