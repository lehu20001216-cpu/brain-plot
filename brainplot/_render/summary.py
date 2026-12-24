"""Group-summary panels: per-subject state rasters, state share, curves over K, labelled heatmaps."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .._design import design_colors, design_dashes, shown
from .._house import ERP_CMAP
from .._slide_helpers import STATE_COLOURS
from .._tokens import MAGNITUDE_CMAP
from .._parts import tag
from ._axes import apply_style, house_font, legend_above, new_ax, time_axis

__all__ = ["plot_state_raster", "plot_state_share", "plot_curve", "plot_heatmap"]


def _state_index(labels: Any, times: Any, state_order: Sequence[Any] | None):
    lab = np.asarray(labels)
    if lab.ndim != 2 or 0 in lab.shape:
        raise ValueError(f"labels must be a non-empty (n_subjects, n_times) array; got shape {lab.shape}.")
    t = np.asarray(times, dtype=float)
    if t.shape != (lab.shape[1],) or t.size < 2 or not (np.diff(t) > 0).all():
        raise ValueError(f"times must hold {lab.shape[1]} strictly increasing values (seconds).")
    order = list(state_order) if state_order is not None else sorted(set(lab.ravel().tolist()))
    idx = np.full(lab.shape, -1)
    for i, s in enumerate(order):
        idx[lab == s] = i
    if (idx < 0).any():
        raise ValueError(f"labels contain states missing from state_order={order}.")
    return idx, t, order


def state_key(ax, labels, state_order, state_colors, active) -> None:
    """One swatch per state above a stand-alone raster or share panel."""
    from matplotlib.patches import Patch

    order = list(state_order) if state_order is not None else sorted(set(np.asarray(labels).ravel().tolist()))
    colors = (
        state_colors if state_colors is not None else [STATE_COLOURS[i % len(STATE_COLOURS)] for i in range(len(order))]
    )
    key = ax.legend(
        handles=[Patch(fc=c, lw=0, label=str(s)) for s, c in zip(order, colors)],
        loc="lower left",
        bbox_to_anchor=(0, 1.01),
        ncol=len(order),
        frameon=False,
        prop=house_font(active.legend_size),
        handlelength=0.9,
        handleheight=0.9,
        handletextpad=0.4,
        columnspacing=1.2,
        borderaxespad=0.0,
        borderpad=0.2,
    )
    tag("legend", key)


def plot_state_raster(
    labels: Any,
    *,
    times: Any,
    state_order: Sequence[Any] | None = None,
    state_colors: Sequence[str] | None = None,
    groups: Sequence[Any] | None = None,
    time_unit: str = "ms",
    ax: Any = None,
    style: Any = None,
) -> Any:
    """Draw one thin row per subject, coloured by microstate. ``groups`` (one name per row) blocks the rows."""
    from matplotlib.colors import ListedColormap

    idx, t, order = _state_index(labels, times, state_order)
    colors = (
        list(state_colors)
        if state_colors is not None
        else [STATE_COLOURS[i % len(STATE_COLOURS)] for i in range(len(order))]
    )
    names, sizes = None, []
    if groups is not None:
        g = [str(v) for v in groups]
        if len(g) != len(idx):
            raise ValueError(f"groups must name each of the {len(idx)} rows; got {len(g)}.")
        names = list(dict.fromkeys(g))
        idx = idx[np.argsort([names.index(v) for v in g], kind="stable")]
        sizes = [g.count(n) for n in names]
    ax = new_ax(ax, mode="erp", style=style)
    active = apply_style(ax, style)
    half = 0.5 * float(np.median(np.diff(t)))
    ax.imshow(
        idx,
        aspect="auto",
        interpolation="nearest",
        origin="upper",
        rasterized=True,
        cmap=ListedColormap(colors[: len(order)]),
        vmin=-0.5,
        vmax=len(order) - 0.5,
        extent=(t[0] - half, t[-1] + half, len(idx), 0),
    )
    time_axis(ax, t, time_unit, mode="erp", style=active)
    ax.set_xlim(t[0] - half, t[-1] + half)
    ax._brainplot_colorbar_optional = True  # colours are states, named in the key
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    if names is None:
        ax.set_yticks([])
        ax.set_ylabel(f"{len(idx)} subjects", fontproperties=house_font(active.font_size))
    else:
        edges = np.r_[0, np.cumsum(sizes)]
        for e in edges[1:-1]:
            tag("divider", ax.axhline(e, color="white", lw=1.6))
        ax.set_yticks((edges[:-1] + edges[1:]) / 2, [f"{n}\nn = {k}" for n, k in zip(names, sizes)])
    return ax


def plot_state_share(
    labels: Any,
    *,
    times: Any,
    state_order: Sequence[Any] | None = None,
    state_colors: Sequence[str] | None = None,
    time_unit: str = "ms",
    ax: Any = None,
    style: Any = None,
) -> Any:
    """Draw the share of subjects in each microstate over time as stacked areas."""
    idx, t, order = _state_index(labels, times, state_order)
    colors = (
        list(state_colors)
        if state_colors is not None
        else [STATE_COLOURS[i % len(STATE_COLOURS)] for i in range(len(order))]
    )
    share = np.stack([(idx == i).mean(axis=0) for i in range(len(order))]) * 100.0
    ax = new_ax(ax, mode="erp", style=style)
    active = apply_style(ax, style)
    for i, area in enumerate(ax.stackplot(t, share, colors=colors[: len(order)], lw=0, labels=[str(s) for s in order])):
        tag("state", area, item=i)
    time_axis(ax, t, time_unit, mode="erp", style=active)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("Subjects (%)", fontproperties=house_font(active.font_size))
    legend_above(ax, active)
    return ax


def plot_curve(
    data: Mapping[str, Any] | Any,
    *,
    x: Any,
    ci: Any = None,
    threshold: float | None = None,
    mark: float | Mapping[str, float] | None = None,
    xlabel: str = "K",
    ylabel: str = "Score",
    ax: Any = None,
    style: Any = None,
) -> Any:
    """Draw score curves over an ordered setting such as K.

    ``data`` maps a series name to a 1-D curve or an ``(n_repeats, n_x)`` array (mean drawn). ``ci="sd"``,
    ``"iqr"``, ``"se"``, ``True`` / float in ``(0, 1)`` shades the spread over repeats, or pass ``{name: (lower, upper)}``.
    ``mark`` rings the chosen x.
    """
    from .._masks import ci_half_width, parse_ci_spec

    series = dict(data) if isinstance(data, Mapping) else {"": data}
    xv = np.asarray(x, dtype=float)
    ci_kind, _ = parse_ci_spec(ci, allow_spread=True)
    ax = new_ax(ax, mode="erp", style=style)
    active = apply_style(ax, style, n_series=len(series))
    if threshold is not None:
        tag("reference", ax.axhline(threshold, color="0.6", lw=0.6, ls="--", zorder=1))
    colors, dash = design_colors(series, active.colors), design_dashes(series, active.colors)
    names = shown(series)
    for i, (name, values) in enumerate(series.items()):
        v = np.asarray(values, dtype=float)
        if v.shape[-1] != xv.size or v.ndim > 2:
            raise ValueError(f"series {name!r} must have {xv.size} values along its last axis; got shape {v.shape}.")
        y = v.mean(axis=0) if v.ndim == 2 else v
        col = colors[i]
        lim = None
        if isinstance(ci, Mapping):
            lim = ci.get(name)
        elif ci_kind != "none":
            if v.ndim != 2 or ci_kind == "precomputed":
                raise ValueError(
                    "ci must be 'sd', 'iqr', 'se', True/float with (n_repeats, n_x) data, or a {name: (lower, upper)} mapping."
                )
            if ci_kind == "iqr":
                lim = np.percentile(v, [25, 75], axis=0)
            elif ci_kind == "sd":
                lim = (y - v.std(axis=0, ddof=1), y + v.std(axis=0, ddof=1))
            else:
                half = ci_half_width(v, ci)
                lim = (y - half, y + half)
        if lim is not None:
            tag("band", ax.fill_between(xv, lim[0], lim[1], color=col, alpha=0.16, lw=0, zorder=2), item=i)
        look = {"color": col, "lw": 1.2, "ls": dash[i], "marker": "o", "ms": 3.0, "mew": 0}
        tag("line", *ax.plot(xv, y, label=names[i] or None, zorder=3, **look), item=i)
        m = mark.get(name) if isinstance(mark, Mapping) else mark
        if m is not None:
            at = y[int(np.flatnonzero(xv == m)[0])]
            tag(
                "mark",
                *ax.plot([m], [at], ls="none", color=col, marker="o", ms=7.5, mfc="none", mec=col, mew=1.0, zorder=4),
                item=i,
            )
    if xv.size <= 12:
        ax.set_xticks(xv, [f"{v:g}" for v in xv])
    ax.set_xlabel(xlabel, fontproperties=house_font(active.font_size))
    ax.set_ylabel(ylabel, fontproperties=house_font(active.font_size))
    if len(series) > 1:
        legend_above(ax, active)
    return ax


def plot_heatmap(
    data: Any,
    *,
    row_labels: Sequence[str] | None = None,
    col_labels: Sequence[str] | None = None,
    mask: Any = None,
    alpha: float = 0.05,
    annotate: bool = True,
    fmt: str = ".2f",
    vlim: tuple[float, float] | None = None,
    cmap: Any = None,
    square: bool = False,
    ax: Any = None,
    style: Any = None,
) -> Any:
    """Draw a rectangular table of effects as coloured cells. Cells in ``mask`` get a dark frame."""
    from matplotlib.patches import Rectangle
    from .._masks import resolve_mask
    from .._parts import note

    if hasattr(data, "columns"):
        row_labels = row_labels if row_labels is not None else [str(v) for v in data.index]
        col_labels = col_labels if col_labels is not None else [str(v) for v in data.columns]
        data = data.to_numpy()
    m = np.asarray(data, dtype=float)
    if m.ndim != 2 or 0 in m.shape:
        raise ValueError(f"data must be a non-empty 2-D table; got shape {m.shape}.")
    signed = bool(np.nanmin(m) < 0)
    if vlim is None:
        peak = float(np.nanmax(np.abs(m))) or 1.0
        vlim = (-peak, peak) if signed else (0.0, peak)
    ax = new_ax(ax, mode="tfr", style=style)
    active = apply_style(ax, style)
    im = ax.imshow(
        m,
        cmap=cmap or (ERP_CMAP if signed else MAGNITUDE_CMAP),
        vmin=vlim[0],
        vmax=vlim[1],
        aspect="equal" if square else "auto",
        interpolation="nearest",
    )
    tag("image", im)
    n_r, n_c = m.shape
    for e in range(1, n_c):
        tag("divider", ax.axvline(e - 0.5, color="white", lw=1.0))
    for e in range(1, n_r):
        tag("divider", ax.axhline(e - 0.5, color="white", lw=1.0))
    ax._brainplot_colorbar_optional = annotate  # the numbers are the key
    if annotate:
        for (r, c), v in np.ndenumerate(m):
            if np.isfinite(v):
                lum = float(np.dot(im.to_rgba(v)[:3], (0.299, 0.587, 0.114)))
                text = ax.text(
                    c,
                    r,
                    format(v, fmt).replace("-", "−"),
                    ha="center",
                    va="center",
                    color="white" if lum < 0.55 else active.ink,
                    fontproperties=house_font(active.tick_size),
                )
                tag("value", text)
    if mask is not None:
        sig, mask_note = resolve_mask(mask, expected_shape=m.shape, alpha=alpha)
        for r, c in np.argwhere(sig):
            box = Rectangle((c - 0.45, r - 0.45), 0.9, 0.9, fill=False, ec=active.ink, lw=1.1, zorder=4)
            tag("significance", ax.add_patch(box))
        if mask_note is not None:
            note(mask_note)
    c_labs = list(col_labels) if col_labels is not None else [str(i + 1) for i in range(n_c)]
    r_labs = list(row_labels) if row_labels is not None else [str(i + 1) for i in range(n_r)]
    ax.set_xticks(range(n_c), c_labs)
    from ._axes import measure_on

    ax.apply_aspect()
    renderer = measure_on(ax)
    cell_w = ax.get_window_extent(renderer).width / max(n_c, 1)
    if any(t.get_window_extent(renderer).width > 0.92 * cell_w for t in ax.get_xticklabels()):
        wrapped = []
        for s in c_labs:
            if " " in s and "\n" not in s:
                gaps = [i for i, ch in enumerate(s) if ch == " "]
                at = min(gaps, key=lambda i: abs(i - len(s) / 2))
                wrapped.append(s[:at] + "\n" + s[at + 1 :])
            else:
                wrapped.append(s)
        ax.set_xticks(range(n_c), wrapped)
    ax.set_yticks(range(n_r), r_labs)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return ax
