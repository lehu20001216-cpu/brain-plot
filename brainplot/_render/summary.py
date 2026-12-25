"""Group-summary panels: per-subject state rasters, state share, curves over K, labelled heatmaps."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .._design import shown
from .._house import ERP_CMAP
from .._inputs import seconds
from .._slide_helpers import _has_state, default_state_order, labelled, state_palette
from .._tokens import MAGNITUDE_CMAP
from .._parts import note, tag, with_colors_and_dashes
from ._axes import apply_style, house_font, legend_above, new_ax, time_axis

__all__ = ["plot_state_raster", "plot_state_share", "plot_curve", "plot_heatmap"]


def note_unlabelled(labels: Any, order: Sequence[Any]) -> None:
    """Say in the caption how many samples belong to no state, unless the caller lists that label as a state."""
    lab, none = np.asarray(labels, dtype=object), ~_has_state(labels)
    if none.any() and not any(v in order for v in lab[none]):
        note(f"{100 * none.mean():.2g}% of the samples belong to no microstate and are not drawn.")


def _order(labels: Any, state_order: Sequence[Any] | None) -> list[Any]:
    if state_order is not None:
        return list(state_order)
    there = set(labelled(labels).tolist())
    return [s for s in default_state_order(labels) if s in there]


def _check_labels_orientation(lab: np.ndarray) -> None:
    from .._parts import remind

    if lab.ndim == 2 and lab.shape[0] > lab.shape[1] and lab.shape[1] > 0:
        remind(
            f"labels has more rows than columns ({lab.shape[0]} x {lab.shape[1]}); "
            "expected (people, times). If axes are swapped, pass labels.T."
        )


def _state_index(labels: Any, times: Any, state_order: Sequence[Any] | None):
    lab = np.asarray(labels)
    if lab.ndim != 2 or 0 in lab.shape:
        raise ValueError(f"labels must be a non-empty (n_subjects, n_times) array; got shape {lab.shape}.")
    _check_labels_orientation(lab)
    t = seconds(times, size=lab.shape[1])
    if t.size < 2:
        raise ValueError(f"times must hold {lab.shape[1]} strictly increasing values (seconds).")
    order = _order(lab, state_order)
    idx = np.full(lab.shape, -1)
    for i, s in enumerate(order):
        idx[lab == s] = i
    if not order or ((idx < 0) & _has_state(lab)).any():
        raise ValueError(f"labels contain states missing from state_order={order}.")
    note_unlabelled(lab, order)
    return idx, t, order


def state_key(ax, labels, state_order, colors, active) -> None:
    """One swatch per state above a stand-alone raster or share panel."""
    from matplotlib.patches import Patch

    order = _order(labels, state_order)
    colors = state_palette(order, colors, active)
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
    colors: Sequence[Any] | Mapping[Any, Any] | None = None,
    groups: Sequence[Any] | None = None,
    time_unit: str = "ms",
    ax: Any = None,
    style: Any = None,
) -> Any:
    """Draw one thin row per subject, coloured by microstate. ``groups`` (one name per row) blocks the rows.

    ``colors`` gives one colour per state, in order or by name.
    """
    from matplotlib.colors import ListedColormap

    idx, t, order = _state_index(labels, times, state_order)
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
    colors = state_palette(order, colors, active)
    half = 0.5 * float(np.median(np.diff(t)))
    ax.imshow(
        np.ma.masked_less(idx, 0),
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
        ax.set_ylabel("Subjects", fontproperties=house_font(active.font_size))
    else:
        edges = np.r_[0, np.cumsum(sizes)]
        for e in edges[1:-1]:
            tag("divider", ax.axhline(e, color="white", lw=1.6))
        ax.set_yticks((edges[:-1] + edges[1:]) / 2, names)
    return ax


def plot_state_share(
    labels: Any,
    *,
    times: Any,
    state_order: Sequence[Any] | None = None,
    colors: Sequence[Any] | Mapping[Any, Any] | None = None,
    time_unit: str = "ms",
    ax: Any = None,
    style: Any = None,
) -> Any:
    """Draw the share of subjects in each microstate over time as stacked areas.

    The share is of all subjects: where some have no state (``-1``), the areas end below 100%.
    ``colors`` gives one colour per state, in order or by name.
    """
    idx, t, order = _state_index(labels, times, state_order)
    share = np.stack([(idx == i).mean(axis=0) for i in range(len(order))]) * 100.0
    ax = new_ax(ax, mode="erp", style=style)
    active = apply_style(ax, style)
    colors = state_palette(order, colors, active)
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
    x: Any = None,
    y: str | None = None,
    hue: str | bool | None = None,
    order: Sequence[str] | None = None,
    hue_order: Sequence[str] | None = None,
    raw: Any = None,
    raw_y: str | None = None,
    p_values: Any = None,
    stars: bool = False,
    ci: Any = None,
    threshold: float | None = None,
    mark: float | Mapping[str, float] | None = None,
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Any = None,
    style: Any = None,
) -> Any:
    """Draw score curves over an ordered setting such as K, or user-supplied model predictions.

    For arrays or mappings, ``data`` maps a series name to a 1-D curve or an ``(n_repeats, n_x)`` array (mean drawn)
    over ``x``. ``ci="sd"``, ``"iqr"``, ``"se"``, ``True`` / float in ``(0, 1)`` shades the spread over repeats, or pass
    ``{name: (lower, upper)}``. ``mark`` rings the chosen x.

    For a DataFrame of model predictions (e.g. from ``ggeffects``, ``emmeans``, ``predict``, or ``statsmodels``),
    accepts ``predicted`` / ``emmean`` / ``fit`` / ``estimate`` / ``prob`` and asymmetric interval columns
    (``conf.low``/``conf.high``, ``lower.CL``/``upper.CL``, ``asymp.LCL``/``asymp.UCL``, ``lwr``/``upr``,
    ``ci_low``/``ci_high``). Continuous ``x`` draws a line and band; categorical ``x`` draws dots and error bars.
    Pass ``raw=df`` (and optional ``raw_y=``) to show the raw observations as pale dots underneath.
    ``colors`` gives one colour per series, in order or by name.
    """
    from .predictions import is_prediction_table, plot_model_predictions

    if is_prediction_table(data):
        return plot_model_predictions(
            data,
            x=x,
            y=y,
            hue=hue,
            order=order,
            hue_order=hue_order,
            raw=raw,
            raw_y=raw_y,
            p_values=p_values,
            stars=stars,
            threshold=threshold,
            colors=colors,
            xlabel=xlabel,
            ylabel=ylabel,
            ax=ax,
            style=style,
        )
    if x is None:
        raise ValueError("bp.stats.sweep(): x= is required for array or mapping data.")
    xlabel = "K" if xlabel is None else xlabel
    ylabel = "Score" if ylabel is None else ylabel
    from .._masks import ci_half_width, parse_ci_spec

    series = dict(data) if isinstance(data, Mapping) else {"": data}
    xv = np.asarray(x, dtype=float)
    ci_kind, _ = parse_ci_spec(ci, allow_spread=True)
    ax = new_ax(ax, mode="erp", style=style)
    active = apply_style(ax, style, n_series=len(series))
    if threshold is not None:
        tag("reference", ax.axhline(threshold, color="0.6", lw=0.6, ls="--", zorder=1))
    active, dash = with_colors_and_dashes(active, colors, list(series))
    names = shown(series)
    for i, (name, values) in enumerate(series.items()):
        v = np.asarray(values, dtype=float)
        if v.shape[-1] != xv.size or v.ndim > 2:
            raise ValueError(f"series {name!r} must have {xv.size} values along its last axis; got shape {v.shape}.")
        y = v.mean(axis=0) if v.ndim == 2 else v
        col = active.colors[i % len(active.colors)]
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


def _thin_numbers(axis: Any, n: int, given: Any, cell_px: float) -> None:
    """Number every tenth row or column of a large table without names."""
    if given is None and cell_px < 14:
        axis.set_ticks(range(9, n, 10), [str(i + 1) for i in range(9, n, 10)])


def plot_heatmap(
    data: Any,
    *,
    row_labels: Sequence[str] | None = None,
    col_labels: Sequence[str] | None = None,
    mask: Any = None,
    alpha: float = 0.05,
    annotate: bool | None = None,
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
    peak = float(np.nanmax(np.abs(m))) if np.isfinite(m).any() else 0.0
    signed = bool(np.nanmin(m) < -1e-9 * peak) if peak > 0 else bool(np.nanmin(m) < 0)
    if not signed:
        m = np.where((m < 0) & (m >= -1e-9 * max(peak, 1.0)), 0.0, m)
    if vlim is None:
        use_peak = peak or 1.0
        vlim = (-use_peak, use_peak) if signed else (0.0, use_peak)
    ax = new_ax(ax, mode="matrix", style=style)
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
    gap = min(1.0, 20 / max(n_r, n_c))
    for e in range(1, n_c):
        tag("divider", ax.axvline(e - 0.5, color="white", lw=gap))
    for e in range(1, n_r):
        tag("divider", ax.axhline(e - 0.5, color="white", lw=gap))
    from ._axes import measure_on

    ax.apply_aspect()
    renderer = measure_on(ax)
    box = ax.get_window_extent(renderer)
    cell_w = box.width / max(n_c, 1)
    cell_h = box.height / max(n_r, 1)
    if annotate is None:
        finite = m[np.isfinite(m)]
        sample = format(float(finite[np.argmax(np.abs(finite))]), fmt).replace("-", "−") if finite.size else "0.00"
        probe = ax.text(0, 0, sample, fontproperties=house_font(active.tick_size), alpha=0.0)
        tb = probe.get_window_extent(renderer)
        probe.remove()
        do_annotate = bool(tb.width < 0.90 * cell_w and tb.height < 0.90 * cell_h)
    else:
        do_annotate = bool(annotate)
    ax._brainplot_colorbar_optional = do_annotate  # the numbers are the key
    if do_annotate:
        from matplotlib.colors import to_hex

        from .._style import contrast_ratio

        for (r, c), v in np.ndenumerate(m):
            if np.isfinite(v):
                rgba = im.to_rgba(v)[:3]
                lum = float(np.dot(rgba, (0.299, 0.587, 0.114)))
                fg = "white" if lum < 0.55 else active.ink
                if contrast_ratio(fg, to_hex(rgba)) < 3.0:
                    fg = active.ink if fg == "white" else "white"
                text = ax.text(
                    c,
                    r,
                    format(v, fmt).replace("-", "−"),
                    ha="center",
                    va="center",
                    color=fg,
                    fontproperties=house_font(active.tick_size),
                )
                text._brainplot_cell_box = (c - 0.4, r - 0.4, c + 0.4, r + 0.4)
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
    if col_labels is not None:
        from .modalities import fit_category_xticks

        fit_category_xticks(ax, [str(s) for s in c_labs], cell_w, wrap_at=0.92)
    ax.set_yticks(range(n_r), r_labs)
    _thin_numbers(ax.xaxis, n_c, col_labels, cell_w)
    _thin_numbers(ax.yaxis, n_r, row_labels, cell_h)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return ax
