"""Axes-level renderers for ERP image, behavior, connectivity, distribution,
sequence, stats, grammar, source, and neuroimaging map modalities.

All functions accept ``ax=`` and ``style=``, return ``matplotlib.axes.Axes``,
and never mutate global Matplotlib rcParams or import heavy optional dependencies
(``pyvista``, ``nilearn``, ``nibabel``) at import time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.axes import Axes

from .._adapters import (
    extract_epochs_matrix,
    extract_source_data,
    normalize_2d_array,
    normalize_dataframe,
    validate_times,
)
from .._house import ERP_CMAP, STYLE
from .._slide_helpers import STATE_COLOURS
from ._axes import apply_style, check_time_unit, house_font, new_ax, style_colorbar, time_axis

if TYPE_CHECKING:
    from .._style import Style


def _validate_cax(ax: Axes, cax: Axes | None) -> None:
    if cax is not None and (not isinstance(cax, Axes) or cax is ax or cax.figure is not ax.figure):
        raise ValueError("cax must be a separate Matplotlib Axes in the same Figure as ax.")


def _grouped_arrays(
    data: Any,
    *,
    x: str | None = None,
    y: str | None = None,
    order: Sequence[str] | None = None,
    name: str = "data",
) -> tuple[list[str], list[np.ndarray], str, str]:
    """Normalize DataFrame, dict of arrays, or 1D/2D array into (group_names, arrays, x_label, y_label)."""
    if isinstance(data, Mapping) and not any(hasattr(v, "dtype") and getattr(v, "ndim", 0) > 1 for v in data.values()):
        if not data:
            raise ValueError(f"{name} mapping must not be empty.")
        # Check if this is a columnar DataFrame dict with explicit x/y
        if x is not None and y is not None and x in data and y in data:
            df = normalize_dataframe(data, required_cols=[x, y], name=name)
            groups = list(order) if order is not None else list(dict.fromkeys(df[x].astype(str)))
            arrays = [np.asarray(df.loc[df[x].astype(str) == g, y], dtype=float) for g in groups]
            return groups, arrays, str(x), str(y)
        groups = list(order) if order is not None else [str(k) for k in data.keys()]
        arrays = []
        for g in groups:
            if g not in data:
                raise ValueError(f"Group {g!r} not found in {name}.")
            arr = np.asarray(data[g], dtype=float).ravel()
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                raise ValueError(f"Group {g!r} has no finite observations.")
            arrays.append(arr)
        return groups, arrays, x or "Group", y or "Value"

    mod = (type(data).__module__ or "").split(".", 1)[0]
    if mod == "pandas":
        import pandas as pd

        if isinstance(data, pd.DataFrame):
            if data.empty:
                raise ValueError(f"{name} DataFrame must not be empty.")
            num_cols = list(data.select_dtypes(include=[np.number]).columns)
            if y is None:
                if not num_cols:
                    raise ValueError(f"{name} DataFrame has no numeric columns.")
                y = str(num_cols[0])
            elif y not in data.columns:
                raise ValueError(f"Column {y!r} not found in {name}; available: {list(data.columns)}.")
            if x is None:
                non_num = [c for c in data.columns if c != y]
                if non_num and not np.issubdtype(data[non_num[0]].dtype, np.number):
                    x = str(non_num[0])
            if x is not None:
                if x not in data.columns:
                    raise ValueError(f"Column {x!r} not found in {name}; available: {list(data.columns)}.")
                groups = list(order) if order is not None else list(dict.fromkeys(data[x].astype(str)))
                arrays = []
                for g in groups:
                    vals = np.asarray(data.loc[data[x].astype(str) == str(g), y], dtype=float)
                    vals = vals[np.isfinite(vals)]
                    if vals.size == 0:
                        raise ValueError(f"Group {g!r} has no finite values in column {y!r}.")
                    arrays.append(vals)
                return groups, arrays, str(x), str(y)
            vals = np.asarray(data[y], dtype=float)
            vals = vals[np.isfinite(vals)]
            return [str(y)], [vals], "", str(y)

    arr = normalize_2d_array(data, name=name, allow_1d=True, finite=True)
    if arr.ndim == 1:
        return [y or "Series 1"], [arr], x or "", y or "Value"
    groups = list(order) if order is not None else [f"Group {i + 1}" for i in range(arr.shape[0])]
    if len(groups) != arr.shape[0]:
        raise ValueError(f"order length ({len(groups)}) must match number of rows ({arr.shape[0]}).")
    return groups, [arr[i] for i in range(arr.shape[0])], x or "Group", y or "Value"


def plot_erp_image(
    data: Any,
    *,
    times: Any = None,
    picks: Any = None,
    unit: str | None = None,
    sort_by: Sequence[float] | np.ndarray | None = None,
    overlay_times: Sequence[float] | np.ndarray | None = None,
    show_sort_curve: bool | None = None,
    sigma: float = 0.0,
    vlim: tuple[float, float] | None = None,
    cmap: str | Any | None = None,
    time_unit: str = "ms",
    ax: Axes | None = None,
    cax: Axes | None = None,
    style: str | Style | None = None,
) -> Axes:
    """Draw a single-trial ERP image (trials × time) on one Axes.

    Parameters
    ----------
    data : mne.BaseEpochs | array-like
        Epoched MNE object or 2-D array of shape ``(n_trials, n_times)``.
    times : array-like of float | None, optional
        Strictly increasing sample times in seconds (required for arrays).
    picks : str | sequence | None, optional
        Channel selection for MNE ``Epochs`` (defaults to all EEG channels).
    unit : {'V', 'mV', 'uV', 'µV'} | None, optional
        Amplitude unit for array input; MNE ``Epochs`` default to volts.
    sort_by : array-like of float | None, optional
        Optional 1-D vector of length ``n_trials`` used to sort trials in ascending order.
    overlay_times : array-like of float | None, optional
        Optional 1-D vector of per-trial event/RT latencies (in seconds) to overlay across
        trial rows. Reordered by ``sort_by`` when ``sort_by`` is provided.
    show_sort_curve : bool | None, optional
        Whether to draw the overlaid event/RT curve. Defaults to ``True`` when
        ``overlay_times`` is supplied or when ``sort_by`` values fall within the epoch time
        window (i.e. represent latencies in seconds).
    sigma : float, default 0.0
        Optional Gaussian smoothing kernel standard deviation along the trial axis.
    vlim : tuple[float, float] | None, optional
        Explicit symmetric or custom color limits ``(vmin, vmax)`` in µV.
    cmap : str | Colormap | None, optional
        Colormap override (defaults to ``'RdBu_r'``).
    time_unit : {'ms', 's'}, default 'ms'
        Display unit for time ticks (input ``times`` is always in seconds).
    ax, cax : matplotlib.axes.Axes | None, optional
        Target plotting Axes and optional colorbar Axes in the same Figure.
    style : str | Style | None, optional
        Per-call brainplot style preset override.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes containing the ERP image.

    Examples
    --------
    >>> import numpy as np
    >>> import brainplot as bp
    >>> t = np.linspace(-0.2, 0.6, 81)
    >>> trials = np.sin(2 * np.pi * 2 * t)[None, :] + np.zeros((20, 1))
    >>> ax = bp.plot_erp_image(trials, times=t, unit="uV")
    """
    check_time_unit(time_unit)
    mat, t_sec = extract_epochs_matrix(data, times=times, picks=picks, unit=unit)
    n_trials = mat.shape[0]
    sort_idx = None
    sorted_sort_vals = None
    if sort_by is not None:
        order_vals = np.asarray(sort_by, dtype=float).ravel()
        if order_vals.shape != (n_trials,) or not np.isfinite(order_vals).all():
            raise ValueError(f"sort_by must be a finite 1-D array of length {n_trials}.")
        sort_idx = np.argsort(order_vals)
        sorted_sort_vals = order_vals[sort_idx]
        mat = mat[sort_idx]

    overlay_curve = None
    if overlay_times is not None:
        ov_vals = np.asarray(overlay_times, dtype=float).ravel()
        if ov_vals.shape != (n_trials,) or not np.isfinite(ov_vals).all():
            raise ValueError(f"overlay_times must be a finite 1-D array of length {n_trials}.")
        ov_ordered = ov_vals[sort_idx] if sort_idx is not None else ov_vals
        if show_sort_curve is not False:
            overlay_curve = ov_ordered
    elif sorted_sort_vals is not None:
        t_span = max(float(t_sec[-1] - t_sec[0]), 1e-6)
        in_time_range = bool(
            np.min(sorted_sort_vals) >= float(t_sec[0]) - 0.15 * t_span
            and np.max(sorted_sort_vals) <= float(t_sec[-1]) + 0.15 * t_span
        )
        if show_sort_curve is True or (show_sort_curve is None and in_time_range):
            overlay_curve = sorted_sort_vals

    if sigma < 0 or not np.isfinite(sigma):
        raise ValueError("sigma must be a finite non-negative float.")
    if sigma > 0 and n_trials > 1:
        from scipy.ndimage import gaussian_filter1d

        mat = gaussian_filter1d(mat, sigma=float(sigma), axis=0, mode="nearest")

    if vlim is None:
        peak = float(np.ceil(np.max(np.abs(mat)) * 10.0) / 10.0) or 1.0
        lo, hi = -peak, peak
    else:
        lo, hi = map(float, vlim)
        if not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError("vlim must be a pair of finite increasing limits (vmin, vmax).")

    ax = new_ax(ax, mode="tfr", style=style)
    _validate_cax(ax, cax)
    active = apply_style(ax, style, mode="tfr")
    is_legacy = active.name == "legacy"

    dt = float(t_sec[1] - t_sec[0]) if len(t_sec) > 1 else 0.01
    extent = [t_sec[0] - dt / 2, t_sec[-1] + dt / 2, 0.5, n_trials + 0.5]
    im = ax.imshow(
        mat,
        aspect="auto",
        origin="lower",
        extent=extent,
        interpolation="nearest",
        cmap=ERP_CMAP if cmap is None else cmap,
        vmin=lo,
        vmax=hi,
        rasterized=True,
    )
    if t_sec[0] <= 0.0 <= t_sec[-1]:
        ax.axvline(0.0, color="0.45", lw=0.6, ls="--", zorder=3)
    if overlay_curve is not None:
        row_y = np.arange(1.0, n_trials + 1.0, dtype=float)
        # Draw a subtle light halo beneath the dark ink curve for crisp readability on any colormap
        ax.plot(overlay_curve, row_y, color="white", lw=2.0, alpha=0.75, zorder=4, clip_on=True)
        ax.plot(overlay_curve, row_y, color=active.ink, lw=1.05, zorder=5, clip_on=True, label="_sort_curve")
    time_axis(ax, t_sec, time_unit, mode="tfr", legacy=is_legacy, style=active)
    ax.set_ylabel("Trials" + (" (sorted)" if sort_by is not None else ""), fontproperties=house_font(legacy=is_legacy))
    if cax is not None:
        bar = ax.figure.colorbar(im, cax=cax)
        cbar_label = "a.u." if unit in ("a.u.", "au") else "µV"
        style_colorbar(bar, vlim=(lo, hi), label=cbar_label)
    return ax


def plot_behavior(
    data: Any,
    *,
    x: str | None = None,
    y: str | None = None,
    kind: str = "raincloud",
    order: Sequence[str] | None = None,
    ax: Axes | None = None,
    style: str | Style | None = None,
) -> Axes:
    """Draw a behavioral summary plot (raincloud, box, bar, line, violin, scatter) on one Axes.

    Parameters
    ----------
    data : pandas.DataFrame | Mapping[str, array-like] | array-like
        Tabular behavioral measurements, dict of group arrays, or 1-D/2-D numeric array.
    x : str | None, optional
        Grouping column name (for DataFrame) or x-axis label.
    y : str | None, optional
        Value column name (for DataFrame) or y-axis label.
    kind : {'raincloud', 'box', 'bar', 'line', 'violin', 'scatter'}, default 'raincloud'
        Plot geometry.
    order : sequence of str | None, optional
        Explicit group display order.
    ax : matplotlib.axes.Axes | None, optional
        Target Axes; created automatically if None.
    style : str | Style | None, optional
        Per-call brainplot style override.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes containing the behavioral plot.
    """
    valid_kinds = ("raincloud", "box", "bar", "line", "violin", "scatter")
    if kind not in valid_kinds:
        raise ValueError(f"kind must be one of {valid_kinds}; got {kind!r}.")

    groups, arrays, x_lbl, y_lbl = _grouped_arrays(data, x=x, y=y, order=order, name="behavior data")
    ax = new_ax(ax, mode="erp", style=style)
    active = apply_style(ax, style, n_series=len(groups))
    is_legacy = active.name == "legacy"
    pos = np.arange(len(groups), dtype=float)
    rng = np.random.default_rng(0)

    if kind == "raincloud":
        for i, vals in enumerate(arrays):
            col = active.colors[i % len(active.colors)]
            jitter = rng.uniform(-0.12, 0.12, size=vals.size)
            ax.scatter(np.full(vals.size, pos[i] - 0.16) + jitter, vals, s=10, color=col, alpha=0.55, lw=0, zorder=3)
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            ax.plot([pos[i] + 0.10, pos[i] + 0.10], [q25, q75], color=col, lw=3.0, solid_capstyle="round", zorder=4)
            ax.scatter([pos[i] + 0.10], [med], s=18, color="white", edgecolor=col, lw=1.0, zorder=5)
    elif kind == "box":
        bp_art = ax.boxplot(arrays, positions=pos, widths=0.45, patch_artist=True, showfliers=False)
        for i, patch in enumerate(bp_art["boxes"]):
            col = active.colors[i % len(active.colors)]
            patch.set_facecolor(col)
            patch.set_alpha(0.35)
            patch.set_edgecolor(col)
            patch.set_linewidth(0.9)
        for med in bp_art["medians"]:
            med.set_color(active.ink)
            med.set_linewidth(1.1)
    elif kind == "bar":
        means = [float(np.mean(v)) for v in arrays]
        sems = [float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0 for v in arrays]
        cols = [active.colors[i % len(active.colors)] for i in range(len(groups))]
        ax.bar(pos, means, yerr=sems, width=0.55, color=cols, alpha=0.82, capsize=2.5, edgecolor=active.ink, lw=0.6)
    elif kind == "line":
        means = [float(np.mean(v)) for v in arrays]
        sems = [float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0 for v in arrays]
        ax.errorbar(pos, means, yerr=sems, color=active.colors[0], marker="o", ms=4, lw=1.2, capsize=2.5)
    elif kind == "violin":
        parts = ax.violinplot(arrays, positions=pos, widths=0.55, showmedians=True, showextrema=False)
        for i, body in enumerate(parts["bodies"]):
            col = active.colors[i % len(active.colors)]
            body.set_facecolor(col)
            body.set_alpha(0.45)
            body.set_edgecolor(col)
    else:  # scatter
        for i, vals in enumerate(arrays):
            col = active.colors[i % len(active.colors)]
            jitter = rng.uniform(-0.15, 0.15, size=vals.size)
            ax.scatter(np.full(vals.size, pos[i]) + jitter, vals, s=14, color=col, alpha=0.75, lw=0, zorder=3)

    ax.set_xticks(pos, groups)
    ax.set_xlabel(x_lbl, fontproperties=house_font(legacy=is_legacy))
    ax.set_ylabel(y_lbl, fontproperties=house_font(legacy=is_legacy))
    return ax


def circular_layout(
    labels: Sequence[str],
    *,
    node_groups: Mapping[str, Sequence[int | str]] | Sequence[Any] | None = None,
    start_pos: float = 90.0,
    group_sep: float = 10.0,
) -> tuple[np.ndarray, list[Any] | None]:
    """Compute node angles (in radians) around a unit circle with optional group angular gaps.

    Parameters
    ----------
    labels : sequence of str
        Node names of length ``n_nodes``.
    node_groups : Mapping[str, sequence of int | str] | sequence | None, optional
        Either a mapping ``{group_name: [node_indices_or_labels]}`` or a per-node sequence
        of group labels of length ``n_nodes``.
    start_pos : float, default 90.0
        Starting angle in degrees (90.0 places the first node at the top).
    group_sep : float, default 10.0
        Angular gap in degrees inserted between adjacent groups when ``node_groups`` is provided.

    Returns
    -------
    tuple[np.ndarray, list | None]
        ``(angles_rad, per_node_group_ids)`` aligned to the input ``labels`` order.
    """
    n = len(labels)
    if n < 2:
        raise ValueError(f"circular_layout requires at least 2 nodes; got {n}.")
    start_rad = np.deg2rad(float(start_pos))
    if node_groups is None:
        angles = start_rad + np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        return angles, None

    if isinstance(node_groups, Mapping):
        if not node_groups:
            raise ValueError("node_groups mapping must not be empty.")
        label_to_idx = {str(lbl): i for i, lbl in enumerate(labels)}
        ordered_groups: list[tuple[Any, list[int]]] = []
        seen: set[int] = set()
        for g_key, members in node_groups.items():
            idx_list: list[int] = []
            for m in members:
                if isinstance(m, (int, np.integer)) and not isinstance(m, (bool, np.bool_)):
                    mi = int(m)
                    if not (0 <= mi < n):
                        raise ValueError(f"node_groups index {mi} out of range [0, {n}).")
                elif str(m) in label_to_idx:
                    mi = label_to_idx[str(m)]
                else:
                    raise ValueError(f"Unknown node {m!r} in node_groups[{g_key!r}].")
                if mi in seen:
                    raise ValueError(f"Duplicate node {m!r} across node_groups.")
                seen.add(mi)
                idx_list.append(mi)
            if idx_list:
                ordered_groups.append((g_key, idx_list))
        if len(seen) != n:
            missing = [labels[i] for i in range(n) if i not in seen]
            raise ValueError(f"node_groups must assign every node; missing {missing!r}.")
    else:
        g_seq = list(node_groups)
        if len(g_seq) != n:
            raise ValueError(f"node_groups length ({len(g_seq)}) must match number of nodes ({n}).")
        group_map: dict[Any, list[int]] = {}
        for idx, g_id in enumerate(g_seq):
            group_map.setdefault(g_id, []).append(idx)
        ordered_groups = list(group_map.items())

    n_groups = len(ordered_groups)
    sep_deg = float(group_sep) if n_groups > 1 else 0.0
    total_sep = sep_deg * n_groups
    if total_sep >= 360.0:
        raise ValueError(f"Total group separation ({total_sep} deg) must be less than 360 deg.")
    avail_deg = 360.0 - total_sep
    step_deg = avail_deg / float(n)

    angles_deg = np.zeros(n, dtype=float)
    per_node_groups: list[Any] = [None] * n
    cursor = float(start_pos)
    for g_key, members in ordered_groups:
        for mi in members:
            angles_deg[mi] = cursor
            per_node_groups[mi] = g_key
            cursor += step_deg
        cursor += sep_deg
    return np.deg2rad(angles_deg), per_node_groups


def _draw_conn_circle(
    ax: Axes,
    mat: np.ndarray,
    node_labels: list[str],
    *,
    lo: float,
    hi: float,
    use_cmap: Any,
    threshold: float | None,
    top_k: int | None,
    n_lines: int | None,
    bundling: float,
    node_groups: Mapping[str, Sequence[int | str]] | Sequence[Any] | None,
    node_colors: Sequence[Any] | Mapping[Any, Any] | None,
    node_angles: Sequence[float] | np.ndarray | None,
    symmetrize: bool,
    cax: Axes | None,
    active: Any,
    is_legacy: bool,
) -> Axes:
    """Shared circular connectogram renderer with quadratic Bezier bundling, grouping, radial labels, and colorbar."""
    from matplotlib import colormaps
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import PathCollection
    from matplotlib.colors import Normalize
    from matplotlib.path import Path

    n = mat.shape[0]
    if not np.allclose(mat, mat.T, equal_nan=True):
        if symmetrize:
            mat = 0.5 * (mat + mat.T)
        else:
            raise ValueError(
                "Connectivity matrix for kind='circle' must be symmetric (np.allclose(mat, mat.T)); "
                "pass symmetrize=True to average mat and mat.T."
            )

    if top_k is not None and n_lines is not None and int(top_k) != int(n_lines):
        raise ValueError(
            f"Conflicting edge caps: top_k={top_k!r} and n_lines={n_lines!r} must match if both are given."
        )
    edge_cap = top_k if top_k is not None else n_lines
    if edge_cap is not None:
        edge_cap = int(edge_cap)
        if edge_cap < 0:
            raise ValueError(f"top_k / n_lines must be non-negative; got {edge_cap}.")

    bundling_f = float(bundling)
    if not np.isfinite(bundling_f) or not (0.0 <= bundling_f <= 1.0):
        raise ValueError(f"bundling must be a finite float in [0, 1]; got {bundling!r}.")

    if node_angles is not None:
        angles = np.asarray(node_angles, dtype=float).ravel()
        if angles.shape != (n,) or not np.isfinite(angles).all():
            raise ValueError(f"node_angles must be a finite 1-D array of length {n}.")
        per_node_groups = None
        if node_groups is not None:
            _, per_node_groups = circular_layout(node_labels, node_groups=node_groups)
    else:
        angles, per_node_groups = circular_layout(node_labels, node_groups=node_groups)

    xs, ys = np.cos(angles), np.sin(angles)
    cm = colormaps.get_cmap(use_cmap)
    norm = Normalize(vmin=lo, vmax=hi)
    thresh = 0.0 if threshold is None else float(threshold)

    tri_i, tri_j = np.triu_indices(n, k=1)
    tri_vals = mat[tri_i, tri_j].astype(float, copy=False)
    keep = np.isfinite(tri_vals) & (np.abs(tri_vals) >= thresh)
    ei = tri_i[keep]
    ej = tri_j[keep]
    evals = tri_vals[keep]

    if edge_cap is not None:
        if edge_cap == 0:
            ei = ei[:0]
            ej = ej[:0]
            evals = evals[:0]
        elif evals.size > edge_cap:
            top_idx = np.argpartition(np.abs(evals), -edge_cap)[-edge_cap:]
            ei = ei[top_idx]
            ej = ej[top_idx]
            evals = evals[top_idx]

    if evals.size > 0:
        # Sort ascending by magnitude so strongest connections are drawn last
        order = np.argsort(np.abs(evals), kind="mergesort")
        ei = ei[order]
        ej = ej[order]
        evals = evals[order]

        denom = max(abs(lo), abs(hi), 1e-9)
        strength = np.minimum(1.0, np.abs(evals) / denom)
        rgba = np.asarray(cm(norm(evals)), dtype=float)
        rgba[:, 3] = 0.35 + 0.55 * strength
        linewidths = 0.6 + 2.2 * strength

        p0x, p0y = xs[ei], ys[ei]
        p2x, p2y = xs[ej], ys[ej]
        scale_mid = 0.5 * (1.0 - bundling_f)
        p1x = scale_mid * (p0x + p2x)
        p1y = scale_mid * (p0y + p2y)

        verts = np.empty((evals.size, 3, 2), dtype=float)
        verts[:, 0, 0] = p0x
        verts[:, 0, 1] = p0y
        verts[:, 1, 0] = p1x
        verts[:, 1, 1] = p1y
        verts[:, 2, 0] = p2x
        verts[:, 2, 1] = p2y

        codes = (Path.MOVETO, Path.CURVE3, Path.CURVE3)
        paths = [Path(v, codes) for v in verts]
        coll = PathCollection(
            paths,
            facecolors="none",
            edgecolors=rgba,
            linewidths=linewidths,
            zorder=2.5,
        )
        ax.add_collection(coll, autolim=False)

    # Resolve node colors
    if node_colors is not None:
        if isinstance(node_colors, Mapping):
            if per_node_groups is None:
                resolved_colors = [node_colors.get(lbl, active.colors[0]) for lbl in node_labels]
            else:
                resolved_colors = [node_colors.get(g, active.colors[0]) for g in per_node_groups]
        else:
            col_list = list(node_colors)
            if len(col_list) != n:
                raise ValueError(f"node_colors length ({len(col_list)}) must match matrix size ({n}).")
            resolved_colors = col_list
    elif per_node_groups is not None:
        uniq_groups = list(dict.fromkeys(per_node_groups))
        g_color = {g: active.colors[gi % len(active.colors)] for gi, g in enumerate(uniq_groups)}
        resolved_colors = [g_color[g] for g in per_node_groups]
    else:
        resolved_colors = [active.colors[0]] * n

    ax.scatter(xs, ys, s=30 if n <= 24 else 18, c=resolved_colors, edgecolor="white", lw=0.6, zorder=4)

    # Radial upright node labels outside the circle
    lbl_size = 5.5 if n <= 20 else (4.6 if n <= 36 else 3.8)
    r_lbl = 1.09 if n <= 20 else 1.11
    for ang, x0, y0, lbl in zip(angles, xs, ys, node_labels):
        deg = float(np.degrees(ang) % 360.0)
        if 90.0 < deg < 270.0:
            rot = deg - 180.0
            ha = "right"
        else:
            rot = deg
            ha = "left"
        ax.text(
            r_lbl * x0,
            r_lbl * y0,
            lbl,
            ha=ha,
            va="center",
            rotation=rot,
            rotation_mode="anchor",
            fontsize=lbl_size,
            color=active.ink,
            fontproperties=house_font(lbl_size, legacy=is_legacy),
            zorder=5,
        )

    ax.set_xlim(-1.48, 1.48)
    ax.set_ylim(-1.48, 1.48)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    sm = ScalarMappable(norm=norm, cmap=cm)
    sm.set_array([])
    ax._brainplot_conn_mappable = sm
    if cax is not None:
        bar = ax.figure.colorbar(sm, cax=cax)
        style_colorbar(bar, vlim=(lo, hi), label="Connectivity")
    return ax


def plot_conn(
    matrix: Any,
    *,
    labels: Sequence[str] | None = None,
    kind: str = "matrix",
    vlim: tuple[float, float] | None = None,
    cmap: str | Any | None = None,
    threshold: float | None = None,
    top_k: int | None = None,
    n_lines: int | None = None,
    bundling: float = 0.7,
    node_groups: Mapping[str, Sequence[int | str]] | Sequence[Any] | None = None,
    node_colors: Sequence[Any] | Mapping[Any, Any] | None = None,
    node_angles: Sequence[float] | np.ndarray | None = None,
    symmetrize: bool = False,
    ax: Axes | None = None,
    cax: Axes | None = None,
    style: str | Style | None = None,
) -> Axes:
    """Draw a functional connectivity matrix or circular connectogram on one Axes.

    Parameters
    ----------
    matrix : array-like | pandas.DataFrame
        Square ``(n_nodes, n_nodes)`` connectivity matrix.
    labels : sequence of str | None, optional
        Node labels (inferred from DataFrame columns/index when available).
    kind : {'matrix', 'circle'}, default 'matrix'
        Heatmap matrix or circular node-and-edge layout.
    vlim : tuple[float, float] | None, optional
        Explicit color limits ``(vmin, vmax)``.
    cmap : str | Colormap | None, optional
        Colormap override (default ``'RdBu_r'`` for signed or ``'viridis'`` for non-negative).
    threshold : float | None, optional
        Optional absolute threshold below which connections are masked/hidden.
    top_k : int | None, optional
        Maximum number of strongest edges to draw in ``kind='circle'``.
    n_lines : int | None, optional
        MNE-Connectivity alias for ``top_k``. Raises ``ValueError`` if both are given with different values.
    bundling : float, default 0.7
        Quadratic Bezier pull toward the circle center in ``[0, 1]`` for ``kind='circle'``.
    node_groups : Mapping | sequence | None, optional
        Group assignment for ``kind='circle'`` to insert angular gaps and color nodes by group.
    node_colors : sequence | Mapping | None, optional
        Explicit per-node or per-group colors for ``kind='circle'``.
    node_angles : array-like of float | None, optional
        Explicit node angles in radians for ``kind='circle'``.
    symmetrize : bool, default False
        If True, symmetrize asymmetric matrices as ``0.5 * (mat + mat.T)`` in ``kind='circle'``;
        otherwise asymmetric matrices raise ``ValueError``.
    ax, cax : matplotlib.axes.Axes | None, optional
        Target plotting Axes and optional colorbar Axes in the same Figure.
    style : str | Style | None, optional
        Per-call brainplot style override.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes containing the connectivity plot.
    """
    if kind not in ("matrix", "circle"):
        raise ValueError("kind must be 'matrix' or 'circle'.")
    mod = (type(matrix).__module__ or "").split(".", 1)[0]
    if mod == "pandas" and hasattr(matrix, "to_numpy"):
        if labels is None:
            labels = [str(c) for c in matrix.columns]
        mat = normalize_2d_array(matrix.to_numpy(), name="matrix", allow_1d=False, finite=True)
    else:
        mat = normalize_2d_array(matrix, name="matrix", allow_1d=False, finite=True)
    if mat.shape[0] != mat.shape[1] or mat.shape[0] < 2:
        raise ValueError(f"Connectivity matrix must be square (n >= 2); got shape {mat.shape}.")
    n = mat.shape[0]
    node_labels = [f"N{i + 1}" for i in range(n)] if labels is None else [str(s) for s in labels]
    if len(node_labels) != n:
        raise ValueError(f"labels length ({len(node_labels)}) must match matrix size ({n}).")

    if vlim is None:
        if np.min(mat) >= 0:
            lo, hi = 0.0, float(np.max(mat)) or 1.0
            default_cmap = "viridis"
        else:
            peak = float(np.max(np.abs(mat))) or 1.0
            lo, hi = -peak, peak
            default_cmap = ERP_CMAP
    else:
        lo, hi = map(float, vlim)
        if not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError("vlim must be a pair of finite increasing limits.")
        default_cmap = ERP_CMAP if lo < 0 < hi else "viridis"
    use_cmap = default_cmap if cmap is None else cmap

    if kind == "circle" and ax is None:
        h_in = 3.8 if n <= 16 else (4.8 if n <= 24 else min(7.2, 5.6 + max(0, n - 32) * 0.06))
        w_in = h_in + 1.0
        ax = new_ax(ax, figsize=(w_in, h_in), mode="tfr", style=style)
    else:
        ax = new_ax(ax, mode="tfr", style=style)
    _validate_cax(ax, cax)
    active = apply_style(ax, style)
    is_legacy = active.name == "legacy"

    if kind == "matrix":
        shown = np.ma.masked_where(np.abs(mat) < float(threshold), mat) if threshold is not None else mat
        im = ax.imshow(shown, cmap=use_cmap, vmin=lo, vmax=hi, aspect="equal", interpolation="nearest")
        ax.set_xticks(np.arange(n), node_labels, rotation=45, ha="right", fontsize=5.5)
        ax.set_yticks(np.arange(n), node_labels, fontsize=5.5)
        if cax is not None:
            bar = ax.figure.colorbar(im, cax=cax)
            style_colorbar(bar, vlim=(lo, hi), label="Connectivity")
        return ax

    return _draw_conn_circle(
        ax,
        mat,
        node_labels,
        lo=lo,
        hi=hi,
        use_cmap=use_cmap,
        threshold=threshold,
        top_k=top_k,
        n_lines=n_lines,
        bundling=bundling,
        node_groups=node_groups,
        node_colors=node_colors,
        node_angles=node_angles,
        symmetrize=symmetrize,
        cax=cax,
        active=active,
        is_legacy=is_legacy,
    )


def plot_distribution(
    data: Any,
    *,
    value: str | None = None,
    group: str | None = None,
    kind: str = "ecdf",
    ax: Axes | None = None,
    style: str | Style | None = None,
) -> Axes:
    """Draw a distribution diagnostic plot (ECDF, histogram, QQ, or paired) on one Axes.

    Parameters
    ----------
    data : pandas.DataFrame | Mapping[str, array-like] | array-like
        Observations as a DataFrame, mapping of group -> values, or 1-D/2-D numeric array.
    value : str | None, optional
        Numeric value column (for DataFrame input).
    group : str | None, optional
        Optional grouping column (for DataFrame input).
    kind : {'ecdf', 'hist', 'qq', 'paired'}, default 'ecdf'
        Distribution plot type.
    ax : matplotlib.axes.Axes | None, optional
        Target Axes; created automatically if None.
    style : str | Style | None, optional
        Per-call brainplot style override.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes containing the distribution plot.
    """
    valid_kinds = ("ecdf", "hist", "qq", "paired")
    if kind not in valid_kinds:
        raise ValueError(f"kind must be one of {valid_kinds}; got {kind!r}.")

    groups, arrays, _, val_lbl = _grouped_arrays(data, x=group, y=value, name="distribution data")
    ax = new_ax(ax, mode="erp", style=style)
    active = apply_style(ax, style, n_series=len(groups))
    is_legacy = active.name == "legacy"

    if kind == "ecdf":
        for i, (g, vals) in enumerate(zip(groups, arrays)):
            s = np.sort(vals)
            p = np.arange(1, s.size + 1, dtype=float) / s.size
            col = active.colors[i % len(active.colors)]
            ax.step(s, p, where="post", color=col, lw=1.2, label=g if len(groups) > 1 else None)
        ax.set_xlabel(val_lbl, fontproperties=house_font(legacy=is_legacy))
        ax.set_ylabel("Cumulative probability", fontproperties=house_font(legacy=is_legacy))
        ax.set_ylim(0.0, 1.02)
    elif kind == "hist":
        for i, (g, vals) in enumerate(zip(groups, arrays)):
            col = active.colors[i % len(active.colors)]
            ax.hist(
                vals, bins="auto", color=col, alpha=0.45, edgecolor=col, lw=0.7, label=g if len(groups) > 1 else None
            )
        ax.set_xlabel(val_lbl, fontproperties=house_font(legacy=is_legacy))
        ax.set_ylabel("Count", fontproperties=house_font(legacy=is_legacy))
    elif kind == "qq":
        from scipy.stats import norm

        vals = np.sort(arrays[0])
        probs = (np.arange(1, vals.size + 1) - 0.5) / vals.size
        theo = norm.ppf(probs)
        ax.scatter(theo, vals, s=12, color=active.colors[0], alpha=0.8, lw=0)
        slope, intercept = np.polyfit(theo, vals, 1) if vals.size >= 2 else (1.0, 0.0)
        ax.plot(theo, slope * theo + intercept, color=active.ink, lw=0.8, ls="--")
        ax.set_xlabel("Theoretical quantiles", fontproperties=house_font(legacy=is_legacy))
        ax.set_ylabel(f"Sample quantiles ({val_lbl})", fontproperties=house_font(legacy=is_legacy))
    else:  # paired
        if len(arrays) < 2 or arrays[0].size != arrays[1].size:
            raise ValueError("kind='paired' requires two equal-length groups.")
        a, b = arrays[0], arrays[1]
        for x0, x1 in zip(a, b):
            ax.plot([0, 1], [x0, x1], color="0.72", lw=0.7, zorder=1)
        ax.scatter(np.zeros(a.size), a, s=16, color=active.colors[0], zorder=3)
        ax.scatter(np.ones(b.size), b, s=16, color=active.colors[1 % len(active.colors)], zorder=3)
        ax.set_xticks([0, 1], groups[:2])
        ax.set_xlim(-0.35, 1.35)
        ax.set_ylabel(val_lbl, fontproperties=house_font(legacy=is_legacy))

    if len(groups) > 1 and kind in ("ecdf", "hist"):
        ax.legend(frameon=False, fontsize=STYLE["legend.fontsize"], loc="best")
    return ax


def plot_sequence(
    states: Any,
    *,
    times: Any = None,
    state_order: Sequence[Any] | None = None,
    kind: str = "occupancy",
    accessible: bool | None = None,
    grayscale: bool = False,
    hatch: bool | None = None,
    ax: Axes | None = None,
    style: str | Style | None = None,
) -> Axes:
    """Draw a state sequence summary (occupancy, transitions, or ribbon) on one Axes.

    Parameters
    ----------
    states : array-like | pandas.Series
        1-D sequence of discrete state labels.
    times : array-like of float | None, optional
        Optional 1-D time vector in seconds (used when ``kind='ribbon'``).
    state_order : sequence | None, optional
        Explicit ordered list of states.
    kind : {'occupancy', 'transitions', 'ribbon'}, default 'occupancy'
        Sequence visualization type.
    accessible, grayscale, hatch : bool, optional
        Overlay hatch patterns on state blocks only when accessibility / grayscale /
        hatch mode is explicitly enabled (Option 8B; default is clean solid color blocks).
    ax : matplotlib.axes.Axes | None, optional
        Target Axes; created automatically if None.
    style : str | Style | None, optional
        Per-call brainplot style override.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes containing the sequence plot.
    """
    from .._tokens import MICROSTATE_HATCHES

    if kind not in ("occupancy", "transitions", "ribbon"):
        raise ValueError("kind must be 'occupancy', 'transitions', or 'ribbon'.")
    seq = np.asarray(states, dtype=object).ravel()
    if seq.size == 0:
        raise ValueError("states sequence must be non-empty.")
    order = list(state_order) if state_order is not None else list(dict.fromkeys(s for s in seq if s is not None))
    if not order:
        raise ValueError("states sequence contains no non-null state labels.")

    ax = new_ax(ax, mode="erp", style=style)
    active = apply_style(ax, style, n_series=len(order))
    is_legacy = active.name == "legacy"
    palette = STATE_COLOURS if active.name in ("brain-paper", "nature", "cell", "legacy") else active.colors
    use_hatch = (
        bool(hatch)
        if hatch is not None
        else (bool(accessible) if accessible is not None else (bool(grayscale) or active.accessible))
    )

    if kind == "occupancy":
        counts = np.array([np.sum(seq == s) for s in order], dtype=float)
        fracs = 100.0 * counts / max(counts.sum(), 1.0)
        cols = [palette[i % len(palette)] for i in range(len(order))]
        pos = np.arange(len(order))
        bars = ax.bar(pos, fracs, color=cols, width=0.6, edgecolor=active.ink, lw=0.6)
        if use_hatch:
            for i, bar in enumerate(bars):
                bar.set_hatch(MICROSTATE_HATCHES[i % len(MICROSTATE_HATCHES)])
        ax.set_xticks(pos, [str(s) for s in order])
        ax.set_ylabel("Occupancy (%)", fontproperties=house_font(active.font_size, legacy=is_legacy))
        ax.set_xlabel("State", fontproperties=house_font(active.font_size, legacy=is_legacy))
    elif kind == "transitions":
        idx_map = {s: i for i, s in enumerate(order)}
        k = len(order)
        mat = np.zeros((k, k), dtype=float)
        for a, b in zip(seq[:-1], seq[1:]):
            if a in idx_map and b in idx_map:
                mat[idx_map[a], idx_map[b]] += 1.0
        row_sums = mat.sum(axis=1, keepdims=True)
        probs = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums > 0)
        vmax = max(float(probs.max()), 1e-6)
        im = ax.imshow(probs, cmap="Blues", vmin=0.0, vmax=vmax, aspect="equal")
        ax.set_xticks(np.arange(k), [str(s) for s in order])
        ax.set_yticks(np.arange(k), [str(s) for s in order])
        ax.set_xlabel("To state", fontproperties=house_font(active.font_size, legacy=is_legacy))
        ax.set_ylabel("From state", fontproperties=house_font(active.font_size, legacy=is_legacy))
        if not is_legacy:
            cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            style_colorbar(cb, vlim=(0.0, vmax), label="Probability")
    else:  # ribbon
        from matplotlib.patches import Rectangle

        t = validate_times(times, size=seq.size) if times is not None else np.arange(seq.size, dtype=float)
        dt = float(t[1] - t[0]) if t.size > 1 else 1.0
        idx_map = {s: i for i, s in enumerate(order)}
        start = 0
        while start < seq.size:
            s = seq[start]
            end = start + 1
            while end < seq.size and seq[end] == s:
                end += 1
            if s in idx_map:
                idx = idx_map[s]
                col = palette[idx % len(palette)]
                x0 = float(t[start] - 0.5 * dt)
                x1 = float(t[end - 1] + 0.5 * dt)
                span_kw: dict[str, Any] = {"facecolor": col, "edgecolor": "none", "lw": 0}
                if use_hatch:
                    span_kw["hatch"] = MICROSTATE_HATCHES[idx % len(MICROSTATE_HATCHES)]
                    span_kw["edgecolor"] = "#FFFFFF"
                ax.add_patch(Rectangle((x0, 0.0), x1 - x0, 1.0, **span_kw))
            start = end
        ax.set_xlim(t[0] - 0.5 * dt, t[-1] + 0.5 * dt)
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks([])
        ax.set_xlabel(
            "Time (s)" if times is not None else "Sample",
            fontproperties=house_font(active.font_size, legacy=is_legacy),
        )
    return ax


def plot_stats(
    data: Any,
    *,
    x: str | None = None,
    y: str | None = None,
    kind: str = "paired",
    ci: Sequence[float] | np.ndarray | None = None,
    labels: Sequence[str] | None = None,
    ax: Axes | None = None,
    style: str | Style | None = None,
) -> Axes:
    """Draw a statistical summary figure (paired, scatter, or forest) on one Axes.

    Parameters
    ----------
    data : pandas.DataFrame | Mapping[str, array-like] | array-like
        Statistical observations or effect sizes.
    x, y : str | None, optional
        Column names for DataFrame input.
    kind : {'paired', 'scatter', 'forest'}, default 'paired'
        Statistical plot layout.
    ci : array-like | None, optional
        Optional symmetric half-width confidence intervals for ``kind='forest'``.
    labels : sequence of str | None, optional
        Optional row/effect labels for ``kind='forest'``.
    ax : matplotlib.axes.Axes | None, optional
        Target Axes; created automatically if None.
    style : str | Style | None, optional
        Per-call brainplot style override.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes containing the statistical plot.
    """
    valid_kinds = ("paired", "scatter", "forest")
    if kind not in valid_kinds:
        raise ValueError(f"kind must be one of {valid_kinds}; got {kind!r}.")

    if kind == "paired":
        return plot_distribution(data, value=y, group=x, kind="paired", ax=ax, style=style)

    ax = new_ax(ax, mode="erp", style=style)
    active = apply_style(ax, style)
    is_legacy = active.name == "legacy"

    if kind == "scatter":
        df = normalize_dataframe(data, required_cols=[x, y] if (x and y) else None, name="stats data")
        num_cols = list(df.select_dtypes(include=[np.number]).columns)
        xc = x or (num_cols[0] if len(num_cols) >= 2 else None)
        yc = y or (num_cols[1] if len(num_cols) >= 2 else None)
        if xc is None or yc is None:
            raise ValueError("kind='scatter' requires at least two numeric columns (x and y).")
        xv = np.asarray(df[xc], dtype=float)
        yv = np.asarray(df[yc], dtype=float)
        ok = np.isfinite(xv) & np.isfinite(yv)
        xv, yv = xv[ok], yv[ok]
        ax.scatter(xv, yv, s=16, color=active.colors[0], alpha=0.8, lw=0)
        if xv.size >= 2:
            slope, intercept = np.polyfit(xv, yv, 1)
            xs = np.linspace(xv.min(), xv.max(), 50)
            ax.plot(xs, slope * xs + intercept, color=active.ink, lw=1.0, ls="--")
        ax.set_xlabel(str(xc), fontproperties=house_font(legacy=is_legacy))
        ax.set_ylabel(str(yc), fontproperties=house_font(legacy=is_legacy))
        return ax

    # forest
    if hasattr(data, "columns"):
        if "effect" not in data.columns:
            raise ValueError(f"forest plot DataFrame must contain an 'effect' column; available: {list(data.columns)}.")
        eff = np.asarray(data["effect"], dtype=float).ravel()
        if ci is None:
            err = np.asarray(data["ci"], dtype=float).ravel() if "ci" in data.columns else np.zeros_like(eff)
        else:
            err = np.asarray(ci, dtype=float).ravel()
        if labels is None:
            lbls = list(data["label"]) if "label" in data.columns else [f"Effect {i + 1}" for i in range(eff.size)]
        else:
            lbls = list(labels)
    elif isinstance(data, Mapping):
        if "effect" not in data:
            raise ValueError(f"forest plot mapping must contain an 'effect' key; available: {list(data.keys())}.")
        eff = np.asarray(data["effect"], dtype=float).ravel()
        err = (
            np.asarray(data.get("ci", np.zeros_like(eff)), dtype=float).ravel()
            if ci is None
            else np.asarray(ci, dtype=float).ravel()
        )
        lbls = list(data.get("label", [f"Effect {i + 1}" for i in range(eff.size)])) if labels is None else list(labels)
    else:
        raw = np.asarray(data, dtype=float)
        if raw.ndim != 1:
            raise ValueError(
                f"forest plot array data must be 1-D; got shape {raw.shape}. "
                "For tabular data, pass a DataFrame or dict with an 'effect' column."
            )
        eff = raw
        err = np.zeros_like(eff) if ci is None else np.asarray(ci, dtype=float).ravel()
        lbls = [f"Effect {i + 1}" for i in range(eff.size)] if labels is None else list(labels)
    if eff.size == 0 or not np.isfinite(eff).all():
        raise ValueError("forest plot requires non-empty finite effect sizes.")
    if err.shape != eff.shape or not np.isfinite(err).all():
        raise ValueError("ci must be finite and match effect size length.")
    if len(lbls) != eff.size:
        raise ValueError("labels must match effect size length.")
    y_pos = np.arange(eff.size, dtype=float)
    ax.axvline(0.0, color="0.6", lw=0.7, ls="--", zorder=1)
    ax.errorbar(eff, y_pos, xerr=err, fmt="o", color=active.colors[0], ms=4, lw=1.1, capsize=2.5, zorder=3)
    ax.set_yticks(y_pos, [str(s) for s in lbls])
    ax.set_xlabel("Effect size", fontproperties=house_font(legacy=is_legacy))
    return ax


def plot_grammar(
    data: Any,
    *,
    x: str | None = None,
    y: str | None = None,
    hue: str | None = None,
    geom: str = "point",
    ax: Axes | None = None,
    style: str | Style | None = None,
) -> Axes:
    """Draw a lightweight grammar-of-graphics layer (point, line, bar, box) on one Axes.

    Parameters
    ----------
    data : pandas.DataFrame | Mapping[str, array-like]
        Tabular dataset.
    x, y : str | None, optional
        Column names mapped to x and y aesthetics.
    hue : str | None, optional
        Optional grouping column mapped to color.
    geom : {'point', 'line', 'bar', 'box'}, default 'point'
        Geometric layer to draw.
    ax : matplotlib.axes.Axes | None, optional
        Target Axes; created automatically if None.
    style : str | Style | None, optional
        Per-call brainplot style override.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes containing the grammar layer.
    """
    valid_geoms = ("point", "line", "bar", "box")
    if geom not in valid_geoms:
        raise ValueError(f"geom must be one of {valid_geoms}; got {geom!r}.")
    df = normalize_dataframe(data, name="grammar data")
    cols = list(df.columns)
    xc = x or cols[0]
    yc = y or (cols[1] if len(cols) > 1 else cols[0])
    for col in (xc, yc, *([hue] if hue else [])):
        if col not in df.columns:
            raise ValueError(f"Column {col!r} not found in grammar data; available: {cols}.")

    if geom in ("bar", "box") and hue is None:
        return plot_behavior(df, x=xc, y=yc, kind=geom, ax=ax, style=style)

    ax = new_ax(ax, mode="erp", style=style)
    groups = list(dict.fromkeys(df[hue])) if hue else [None]
    active = apply_style(ax, style, n_series=len(groups))
    is_legacy = active.name == "legacy"

    legend_handles = None
    if geom in ("bar", "box"):
        x_cats = list(dict.fromkeys(df[xc]))
        x_base = np.arange(len(x_cats), dtype=float)
        n_h = max(len(groups), 1)
        slot_w = 0.72 / n_h
        if geom == "bar":
            for i, g in enumerate(groups):
                col = active.colors[i % len(active.colors)]
                offset = (i - (n_h - 1) / 2.0) * slot_w
                positions: list[float] = []
                means: list[float] = []
                sems: list[float] = []
                for j, cat in enumerate(x_cats):
                    vals = np.asarray(df.loc[(df[hue] == g) & (df[xc] == cat), yc], dtype=float)
                    vals = vals[np.isfinite(vals)]
                    if vals.size == 0:
                        continue
                    positions.append(float(x_base[j] + offset))
                    means.append(float(np.mean(vals)))
                    sems.append(float(np.std(vals, ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0)
                if positions:
                    ax.bar(
                        positions,
                        means,
                        yerr=sems,
                        width=slot_w * 0.88,
                        color=col,
                        alpha=0.82,
                        capsize=2.5,
                        edgecolor=active.ink,
                        lw=0.6,
                        label=str(g),
                    )
        else:  # box
            from matplotlib.patches import Patch

            legend_handles = []
            for i, g in enumerate(groups):
                col = active.colors[i % len(active.colors)]
                offset = (i - (n_h - 1) / 2.0) * slot_w
                box_arrays: list[np.ndarray] = []
                box_positions: list[float] = []
                for j, cat in enumerate(x_cats):
                    vals = np.asarray(df.loc[(df[hue] == g) & (df[xc] == cat), yc], dtype=float)
                    vals = vals[np.isfinite(vals)]
                    if vals.size == 0:
                        continue
                    box_arrays.append(vals)
                    box_positions.append(float(x_base[j] + offset))
                if box_arrays:
                    bp_art = ax.boxplot(
                        box_arrays,
                        positions=box_positions,
                        widths=slot_w * 0.78,
                        patch_artist=True,
                        showfliers=False,
                    )
                    for patch in bp_art["boxes"]:
                        patch.set_facecolor(col)
                        patch.set_alpha(0.35)
                        patch.set_edgecolor(col)
                        patch.set_linewidth(0.9)
                    for med in bp_art["medians"]:
                        med.set_color(active.ink)
                        med.set_linewidth(1.1)
                    legend_handles.append(Patch(facecolor=col, edgecolor=col, alpha=0.35, lw=0.9, label=str(g)))
        ax.set_xticks(x_base, [str(c) for c in x_cats])
    else:
        for i, g in enumerate(groups):
            sub = df if g is None else df.loc[df[hue] == g]
            col = active.colors[i % len(active.colors)]
            lbl = str(g) if g is not None else None
            if geom == "point":
                ax.scatter(sub[xc], sub[yc], s=16, color=col, alpha=0.8, lw=0, label=lbl)
            else:  # line
                ax.plot(sub[xc], sub[yc], color=col, lw=1.2, marker="o", ms=3, label=lbl)

    ax.set_xlabel(str(xc), fontproperties=house_font(legacy=is_legacy))
    ax.set_ylabel(str(yc), fontproperties=house_font(legacy=is_legacy))
    if hue is not None:
        if legend_handles is not None:
            ax.legend(handles=legend_handles, frameon=False, fontsize=STYLE["legend.fontsize"], loc="best")
        else:
            ax.legend(frameon=False, fontsize=STYLE["legend.fontsize"], loc="best")
    return ax


def plot_source(
    data: Any,
    *,
    times: Any = None,
    labels: Sequence[str] | None = None,
    kind: str = "timecourse",
    time_unit: str = "ms",
    ax: Axes | None = None,
    style: str | Style | None = None,
) -> Axes:
    """Draw a 2-D source-space activation time course or envelope on one Axes.

    Accepts ``mne.SourceEstimate`` or 1-D/2-D arrays without requiring ``pyvista``.
    If ``kind='3d'`` is requested, ``pyvista`` is imported lazily.

    Parameters
    ----------
    data : mne.SourceEstimate | array-like
        Source estimate or array of shape ``(n_times,)`` or ``(n_sources, n_times)``.
    times : array-like of float | None, optional
        Strictly increasing sample times in seconds (required for arrays).
    labels : sequence of str | None, optional
        Optional labels when plotting individual ROI traces.
    kind : {'timecourse', 'envelope', '3d'}, default 'timecourse'
        ``'timecourse'`` draws up to 6 ROI traces (or mean ± SD when many vertices);
        ``'envelope'`` draws the mean and min/max envelope across vertices.
    time_unit : {'ms', 's'}, default 'ms'
        Display unit for time ticks.
    ax : matplotlib.axes.Axes | None, optional
        Target Axes; created automatically if None.
    style : str | Style | None, optional
        Per-call brainplot style override.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes containing the source time course.
    """
    if kind in ("3d", "cortical"):
        from .source_3d import plot_source_3d

        return plot_source_3d(data, ax=ax, style=style)
    if kind not in ("timecourse", "envelope"):
        raise ValueError("kind must be 'timecourse', 'envelope', '3d', or 'cortical'.")

    check_time_unit(time_unit)
    mat, t_sec = extract_source_data(data, times=times)
    ax = new_ax(ax, mode="erp", style=style)
    n_series = min(mat.shape[0], 6) if kind == "timecourse" and mat.shape[0] <= 6 else 1
    active = apply_style(ax, style, n_series=n_series)
    is_legacy = active.name == "legacy"

    if kind == "envelope" or mat.shape[0] > 6:
        mean = mat.mean(axis=0)
        lo, hi = mat.min(axis=0), mat.max(axis=0)
        col = active.colors[0]
        ax.fill_between(t_sec, lo, hi, color=col, alpha=0.18, lw=0, label="Min–Max")
        ax.plot(t_sec, mean, color=col, lw=1.2, label="Mean")
        ax.legend(frameon=False, fontsize=STYLE["legend.fontsize"], loc="upper right")
    else:
        for i in range(mat.shape[0]):
            col = active.colors[i % len(active.colors)]
            lbl = (
                labels[i] if labels is not None and i < len(labels) else (f"ROI {i + 1}" if mat.shape[0] > 1 else None)
            )
            ax.plot(t_sec, mat[i], color=col, lw=1.1, label=lbl)
        if mat.shape[0] > 1 or labels is not None:
            ax.legend(frameon=False, fontsize=STYLE["legend.fontsize"], loc="upper right")

    if t_sec[0] <= 0.0 <= t_sec[-1]:
        ax.axvline(0.0, color="0.65", lw=0.6, ls="--", zorder=1)
    time_axis(ax, t_sec, time_unit, mode="waveform", legacy=is_legacy)
    ax.set_ylabel("Source amplitude", fontproperties=house_font(legacy=is_legacy))
    return ax


def plot_neuro_map(
    data: Any,
    *,
    axis: int = 2,
    slice_index: int | None = None,
    threshold: float | None = None,
    cmap: str | Any | None = None,
    vlim: tuple[float, float] | None = None,
    ax: Axes | None = None,
    cax: Axes | None = None,
    style: str | Style | None = None,
) -> Axes:
    """Draw a 2-D neuroimaging slice from a 2-D/3-D NumPy array or NIfTI image on one Axes.

    Parameters
    ----------
    data : array-like | nibabel.Nifti1Image
        2-D slice ``(H, W)``, 3-D volume ``(X, Y, Z)``, or NIfTI image with ``get_fdata()``.
    axis : {0, 1, 2}, default 2
        Slice axis when *data* is a 3-D volume (0=sagittal, 1=coronal, 2=axial).
    slice_index : int | None, optional
        Slice index along *axis* (defaults to the mid-slice).
    threshold : float | None, optional
        Optional absolute threshold masking sub-threshold voxels.
    cmap : str | Colormap | None, optional
        Colormap override.
    vlim : tuple[float, float] | None, optional
        Explicit color limits ``(vmin, vmax)``.
    ax, cax : matplotlib.axes.Axes | None, optional
        Target plotting Axes and optional colorbar Axes in the same Figure.
    style : str | Style | None, optional
        Per-call brainplot style override.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes containing the slice map.
    """
    raw = data.get_fdata() if hasattr(data, "get_fdata") else data
    arr = np.asarray(raw, dtype=float)
    if arr.ndim == 3:
        if axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1, or 2 for 3-D volume input.")
        idx = arr.shape[axis] // 2 if slice_index is None else int(slice_index)
        if not 0 <= idx < arr.shape[axis]:
            raise ValueError(f"slice_index {idx} is out of bounds for axis {axis} with size {arr.shape[axis]}.")
        slc = np.take(arr, idx, axis=axis)
    elif arr.ndim == 2:
        slc = arr
    else:
        raise ValueError(f"neuro_map data must be 2-D or 3-D; got shape {arr.shape}.")
    if not np.isfinite(slc).any():
        raise ValueError("neuro_map slice contains no finite values.")

    if vlim is None:
        finite = slc[np.isfinite(slc)]
        if finite.min() >= 0:
            lo, hi = 0.0, float(finite.max()) or 1.0
            default_cmap = "magma"
        else:
            peak = float(np.max(np.abs(finite))) or 1.0
            lo, hi = -peak, peak
            default_cmap = ERP_CMAP
    else:
        lo, hi = map(float, vlim)
        if not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError("vlim must be a pair of finite increasing limits.")
        default_cmap = ERP_CMAP if lo < 0 < hi else "magma"

    shown = np.ma.masked_where(np.abs(slc) < float(threshold), slc) if threshold is not None else slc
    ax = new_ax(ax, mode="tfr", style=style)
    _validate_cax(ax, cax)
    apply_style(ax, style)
    im = ax.imshow(
        shown.T, origin="lower", cmap=default_cmap if cmap is None else cmap, vmin=lo, vmax=hi, aspect="equal"
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    if cax is not None:
        bar = ax.figure.colorbar(im, cax=cax)
        style_colorbar(bar, vlim=(lo, hi), label="Intensity")
    return ax


def _ensure_nifti_image(data: Any, *, affine: Any = None) -> Any:
    """Wrap a 3-D array or return an existing nibabel NIfTI image."""
    if hasattr(data, "get_fdata") and hasattr(data, "affine"):
        return data
    try:
        import nibabel as nib
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Volumetric ortho/glass-brain plotting requires nibabel and nilearn "
            "(install with `pip install brainplot[neuro]`)."
        ) from exc
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3-D volume or nibabel NIfTI image; got shape {arr.shape}.")
    aff = np.eye(4, dtype=float) if affine is None else np.asarray(affine, dtype=float)
    if aff.shape != (4, 4):
        raise ValueError(f"affine must have shape (4, 4); got {aff.shape}.")
    return nib.Nifti1Image(arr, aff)


def _import_nilearn_plotting() -> Any:
    try:
        from nilearn import plotting as nl_plotting
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Volumetric ortho and glass-brain plots require nilearn (install with `pip install brainplot[neuro]`)."
        ) from exc
    return nl_plotting


def _prepare_nilearn_target(ax: Any, subfig: Any, *, figsize: tuple[float, float], style: Any) -> tuple[Any, Any]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure, SubFigure

    from .._style import resolve_style

    if ax is not None and subfig is not None:
        raise ValueError("Cannot specify both 'ax' and 'subfig'.")
    active = resolve_style(style)
    if ax is not None:
        return ax.figure, ax
    if subfig is not None:
        if not isinstance(subfig, SubFigure):
            raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
        host_ax = subfig.add_subplot(111)
        host_ax.set_axis_off()
        return subfig.figure, host_ax
    fig = Figure(figsize=figsize, dpi=150, facecolor=active.facecolor)
    FigureCanvasAgg(fig)
    return fig, None


def _pick_nilearn_primary_ax(slicer: Any, fig: Any) -> Any:
    axes_dict = getattr(slicer, "axes", None)
    if isinstance(axes_dict, dict) and axes_dict:
        first_view = next(iter(axes_dict.values()))
        if hasattr(first_view, "ax"):
            return first_view.ax
    if fig.axes:
        return fig.axes[0]
    raise RuntimeError("Nilearn renderer did not produce any Matplotlib Axes.")


def _clean_nilearn_colorbar(slicer: Any) -> None:
    """Prevent overlapping colorbar ticks (e.g. 0 and tiny auto-threshold) on Nilearn slicers."""
    cbar = getattr(slicer, "_cbar", None)
    if cbar is None:
        return
    try:
        ticks = np.asarray(cbar.get_ticks(), dtype=float)
        if ticks.size <= 2:
            return
        span = float(ticks[-1] - ticks[0])
        if span <= 0.0:
            return
        min_gap = 0.12 * span
        kept: list[float] = [float(ticks[0])]
        for val in ticks[1:-1]:
            if abs(float(val) - kept[-1]) >= min_gap and abs(float(ticks[-1]) - float(val)) >= min_gap:
                kept.append(float(val))
        kept.append(float(ticks[-1]))
        if len(kept) != ticks.size:
            cbar.set_ticks(kept)
    except Exception:
        pass


def plot_ortho_map(
    data: Any,
    *,
    cut_coords: Any = None,
    bg_img: Any = "MNI152",
    display_mode: str = "ortho",
    threshold: float | str | None = 1e-6,
    cmap: Any = None,
    vlim: tuple[float, float] | None = None,
    annotate: bool = True,
    draw_cross: bool = True,
    colorbar: bool = True,
    black_bg: bool = False,
    title: str | None = None,
    affine: Any = None,
    ax: Axes | None = None,
    subfig: Any = None,
    style: str | Style | None = None,
    **kwargs: Any,
) -> Axes:
    """Render an affine-aware 3-plane orthogonal stat map via ``nilearn.plotting.plot_stat_map``."""
    nl_plotting = _import_nilearn_plotting()
    img = _ensure_nifti_image(data, affine=affine)

    from .._house import MM

    fig, target_ax = _prepare_nilearn_target(ax, subfig, figsize=(150.0 * MM, 62.0 * MM), style=style)
    nl_kwargs: dict[str, Any] = {
        "cut_coords": cut_coords,
        "display_mode": display_mode,
        "threshold": threshold,
        "annotate": annotate,
        "draw_cross": draw_cross,
        "colorbar": colorbar,
        "black_bg": black_bg,
        "cmap": ERP_CMAP if cmap is None else cmap,
        "title": title,
    }
    if bg_img != "MNI152":
        nl_kwargs["bg_img"] = bg_img
    if vlim is not None:
        lo, hi = map(float, vlim)
        if not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError("vlim must be a pair of finite increasing limits.")
        nl_kwargs["vmin"] = lo
        nl_kwargs["vmax"] = hi
    if target_ax is not None:
        nl_kwargs["axes"] = target_ax
    else:
        nl_kwargs["figure"] = fig
    nl_kwargs.update(kwargs)

    slicer = nl_plotting.plot_stat_map(img, **nl_kwargs)
    _clean_nilearn_colorbar(slicer)
    primary_ax = _pick_nilearn_primary_ax(slicer, fig)
    fig._brainplot_nilearn_slicer = slicer
    return primary_ax


def plot_glass_brain_map(
    data: Any,
    *,
    display_mode: str = "ortho",
    cut_coords: Any = None,
    threshold: float | str | None = "auto",
    cmap: Any = None,
    vlim: tuple[float, float] | None = None,
    plot_abs: bool = True,
    annotate: bool = True,
    colorbar: bool = True,
    black_bg: bool = False,
    title: str | None = None,
    affine: Any = None,
    ax: Axes | None = None,
    subfig: Any = None,
    style: str | Style | None = None,
    **kwargs: Any,
) -> Axes:
    """Render a glass-brain projection via ``nilearn.plotting.plot_glass_brain``."""
    nl_plotting = _import_nilearn_plotting()
    img = _ensure_nifti_image(data, affine=affine)

    from .._house import MM

    w_mm = 170.0 if display_mode in ("lyrz", "lzry") else 145.0
    fig, target_ax = _prepare_nilearn_target(ax, subfig, figsize=(w_mm * MM, 60.0 * MM), style=style)
    nl_kwargs: dict[str, Any] = {
        "display_mode": display_mode,
        "cut_coords": cut_coords,
        "threshold": threshold,
        "plot_abs": plot_abs,
        "annotate": annotate,
        "colorbar": colorbar,
        "black_bg": black_bg,
        "title": title,
    }
    if cmap is not None:
        nl_kwargs["cmap"] = cmap
    if vlim is not None:
        lo, hi = map(float, vlim)
        if not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError("vlim must be a pair of finite increasing limits.")
        nl_kwargs["vmin"] = lo
        nl_kwargs["vmax"] = hi
    if target_ax is not None:
        nl_kwargs["axes"] = target_ax
    else:
        nl_kwargs["figure"] = fig
    nl_kwargs.update(kwargs)

    slicer = nl_plotting.plot_glass_brain(img, **nl_kwargs)
    _clean_nilearn_colorbar(slicer)
    primary_ax = _pick_nilearn_primary_ax(slicer, fig)
    fig._brainplot_nilearn_slicer = slicer
    return primary_ax
