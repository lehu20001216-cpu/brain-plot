"""Statistical visualization domain namespace (``brainplot.stats`` / ``bp.stats``).

Covers cluster-permutation rasters, paired/scatter/forest statistical summaries,
distribution diagnostics, and connectivity matrices::

    import brainplot as bp

    disp = bp.stats.raster(tvals, times=times, ch_names=ch_names, mask=mask)
    disp = bp.stats.scatter(df, x="rt", y="acc")
    disp = bp.stats.connectivity(corr_mat, labels=roi_names)
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ._display import Display
from ._inputs import measurement_mask
from ._namespace import figure_getattr, validate_kind
from ._parts import AS_DRAWN, size_in, tag
from ._pipeline import (
    apply_post_plot_options,
    collect_post_plot_options,
    draw_combined,
    extract_style_overrides,
    prepare_axes_and_cax,
    root_figure,
    scoped_style,
)
from .compute import p_text

__all__ = ["plot"]

_STATS_KINDS = (
    "paired",
    "scatter",
    "forest",
    "sweep",
    "timecourse",
    "null",
    "heatmap",
    "raster",
    "topomap",
    "connectivity",
    "network",
    "connectogram",
    "ecdf",
    "histogram",
    "qq",
)


def _unpack_paired_input(data: Any) -> tuple[str, Any, str, Any] | None:
    """Return ``(name_a, raw_a, name_b, raw_b)`` for a 2-key mapping or 2-tuple."""
    from collections.abc import Mapping

    if isinstance(data, Mapping) and len(data) == 2:
        (na, a), (nb, b) = list(data.items())
        return str(na), a, str(nb), b
    if isinstance(data, tuple) and len(data) == 2:
        return "Condition A", data[0], "Condition B", data[1]
    return None


def _as_3d_subject_tensor(obj: Any, kind: str, cond_name: str = "data") -> tuple[Any, Any, Any, Any]:
    """Validate and stack a list of MNE Evoked objects into a 3-D subject tensor."""
    import numpy as np

    if (
        isinstance(obj, list)
        and obj
        and (type(obj[0]).__module__ or "").startswith("mne")
        and "Evoked" in type(obj[0]).__name__
    ):
        first = obj[0]
        first_chs = list(first.ch_names)
        first_times = np.asarray(first.times, dtype=float)
        first_bads = set(first.info.get("bads") or [])
        for i, ev in enumerate(obj[1:], start=1):
            ev_chs = list(ev.ch_names)
            if ev_chs != first_chs:
                if set(ev_chs) == set(first_chs):
                    raise ValueError(
                        f"bp.stats.{kind}(): {cond_name!r} subject {i} channel order differs from "
                        f"subject 0; reorder with ev.reorder_channels({first_chs!r})."
                    )
                only_0 = sorted(set(first_chs) - set(ev_chs))
                only_i = sorted(set(ev_chs) - set(first_chs))
                raise ValueError(
                    f"bp.stats.{kind}(): {cond_name!r} subject {i} channels differ from subject 0 "
                    f"(only in subject 0: {only_0}, only in subject {i}: {only_i})."
                )
            ev_times = np.asarray(ev.times, dtype=float)
            if ev_times.shape != first_times.shape or not np.allclose(ev_times, first_times, rtol=0, atol=1e-9):
                raise ValueError(
                    f"bp.stats.{kind}(): {cond_name!r} subject {i} time grid "
                    f"({ev_times[0]:g}..{ev_times[-1]:g} s, {ev_times.size} samples) differs from "
                    f"subject 0 ({first_times[0]:g}..{first_times[-1]:g} s, {first_times.size} samples)."
                )
            ev_bads = set(ev.info.get("bads") or [])
            if ev_bads != first_bads:
                diff_bads = sorted(ev_bads ^ first_bads)
                raise ValueError(
                    f"bp.stats.{kind}(): {cond_name!r} subject {i} bad channels differ from subject 0 "
                    f"(differing: {diff_bads}). Interpolate or align info['bads'] across subjects."
                )
        tensor = np.stack([np.asarray(ev.data, dtype=float) for ev in obj], axis=0)
        return tensor, first_times, first_chs, first.info.copy()
    return np.asarray(obj, dtype=float), None, None, None


def _validate_paired_evokeds(
    kind: str,
    name_a: str,
    ch_a: Any,
    t_a: Any,
    info_a: Any,
    name_b: str,
    ch_b: Any,
    t_b: Any,
    info_b: Any,
) -> None:
    """Reject paired conditions with mismatched channel order, time grid, or bad channels."""
    import numpy as np

    if ch_a is not None and ch_b is not None and ch_a != ch_b:
        if set(ch_a) == set(ch_b):
            raise ValueError(
                f"bp.stats.{kind}(): channel order of {name_a!r} and {name_b!r} does not match; "
                f"reorder with ev.reorder_channels({ch_a!r})."
            )
        only_a = sorted(set(ch_a) - set(ch_b))
        only_b = sorted(set(ch_b) - set(ch_a))
        raise ValueError(
            f"bp.stats.{kind}(): channels of {name_a!r} and {name_b!r} do not match "
            f"(only in {name_a!r}: {only_a}, only in {name_b!r}: {only_b})."
        )
    if t_a is not None and t_b is not None and (t_a.shape != t_b.shape or not np.allclose(t_a, t_b, rtol=0, atol=1e-9)):
        raise ValueError(
            f"bp.stats.{kind}(): time grids of {name_a!r} and {name_b!r} do not match "
            f"({name_a!r}: {t_a[0]:g}..{t_a[-1]:g} s, {t_a.size} samples; "
            f"{name_b!r}: {t_b[0]:g}..{t_b[-1]:g} s, {t_b.size} samples)."
        )
    if info_a is not None and info_b is not None:
        bads_a = set(info_a.get("bads") or [])
        bads_b = set(info_b.get("bads") or [])
        if bads_a != bads_b:
            diff_bads = sorted(bads_a ^ bads_b)
            raise ValueError(
                f"bp.stats.{kind}(): bad channels of {name_a!r} and {name_b!r} do not match "
                f"({name_a!r}: {sorted(bads_a)}, {name_b!r}: {sorted(bads_b)}; differing: {diff_bads}). "
                "Interpolate bad channels or align info['bads'] in both conditions."
            )


def _stats_of_good(a: Any, b: Any, names: Any, info: Any, kwargs: Mapping[str, Any], method: str, alpha: float) -> Any:
    """The test of people x channels x times (or times x channels); a bad channel is neither tested nor counted."""
    import numpy as np

    from ._masks import orient_channel_time
    from .compute import compute_paired_or_onesample_stats

    info = info if info is not None else kwargs.get("info")
    names = names if names is not None else kwargs.get("ch_names")
    _, names, turned = orient_channel_time(a[0], times=kwargs.get("times"), ch_names=names, info=info)
    axis = 1 if turned else 0
    bads = set() if info is None else set(info["bads"])
    good = np.array([n not in bads for n in names or ()], dtype=bool)
    if good.all() or not good.any() or good.size != a.shape[axis + 1]:
        return compute_paired_or_onesample_stats(a, b, method=method, alpha=alpha)
    tested = [None if x is None else np.compress(good, x, axis=axis + 1) for x in (a, b)]
    found = compute_paired_or_onesample_stats(*tested, method=method, alpha=alpha)
    where = (slice(None), good) if turned else good
    out = {}
    for key, empty in (("tvals", np.nan), ("pvals", 1.0), ("pvals_corr", 1.0), ("sig_mask", False)):
        out[key] = np.full(a.shape[1:], empty)
        out[key][where] = found[key]
    return out


def _resolve_cluster_input(
    data: Any, kind: str, kwargs: dict[str, Any], stat_method: str, alpha: float
) -> tuple[Any, Any, Any, Any]:
    """Unpack paired Evoked lists, MNE cluster 4-tuples, or 3-D subject tensors for ``stats.raster/topomap``."""
    import numpy as np

    from ._masks import _detect_mne_cluster_tuple

    paired = _unpack_paired_input(data)
    if paired is not None:
        name_a, raw_a, name_b, raw_b = paired
        a_arr, t_a, ch_a, info_a = _as_3d_subject_tensor(raw_a, kind, name_a)
        b_arr, t_b, ch_b, info_b = _as_3d_subject_tensor(raw_b, kind, name_b)
        _validate_paired_evokeds(kind, name_a, ch_a, t_a, info_a, name_b, ch_b, t_b, info_b)
        extracted_info = info_a if info_a is not None else info_b
        if kind == "raster" and extracted_info is not None:
            kwargs.setdefault("info", extracted_info)  # names the bad channels, which it leaves out
        if a_arr.ndim == 3 and b_arr.ndim == 3:
            stat_res = _stats_of_good(a_arr, b_arr, ch_a, extracted_info, kwargs, stat_method, alpha)
            kwargs.setdefault("mask", stat_res["sig_mask"])
            if t_a is not None and "times" not in kwargs:
                kwargs["times"] = t_a
            if ch_a is not None and "ch_names" not in kwargs:
                kwargs["ch_names"] = ch_a
            return (
                stat_res["tvals"],
                stat_res,
                {name_a: np.mean(a_arr, axis=0), name_b: np.mean(b_arr, axis=0)},
                extracted_info,
            )
        return data, None, None, extracted_info

    detected = _detect_mne_cluster_tuple(data)
    if detected is not None:
        t_obs, _clusters, _pvals = detected
        if t_obs is not None:
            kwargs.setdefault("mask", data)
            return t_obs, None, None, None

    arr_3d, t_a, ch_a, info_a = _as_3d_subject_tensor(data, kind)
    if kind == "raster" and info_a is not None:
        kwargs.setdefault("info", info_a)
    if arr_3d.ndim == 3:
        stat_res = _stats_of_good(arr_3d, None, ch_a, info_a, kwargs, stat_method, alpha)
        kwargs.setdefault("mask", stat_res["sig_mask"])
        if t_a is not None and "times" not in kwargs:
            kwargs["times"] = t_a
        if ch_a is not None and "ch_names" not in kwargs:
            kwargs["ch_names"] = ch_a
        return stat_res["tvals"], stat_res, {"Grand mean": np.mean(arr_3d, axis=0)}, info_a
    return data, None, None, info_a


def _draw_cluster_maps_on_ax(
    host_ax: Any,
    win_maps: Any,
    *,
    info: Any,
    stat_unit: str,
    use_vlim: tuple[float, float],
    win_labels: list[str],
    win_masks: Any,
    has_sig: bool,
    use_mask_params: dict[str, Any],
    use_cmap: Any,
    sensors: Any,
    style: Any,
    cax: Any,
    plot_topomap_row: Any,
) -> tuple[Any, Any]:
    """Draw one or more cluster topomaps directly inside a caller-supplied host ``Axes``."""
    import math

    n_win = len(win_maps)
    common = dict(
        info=info,
        unit=stat_unit,
        vlim=use_vlim,
        labels=win_labels,
        mask=win_masks if has_sig else None,
        mask_params=use_mask_params,
        cmap=use_cmap,
        sensors=sensors,
        style=style,
    )
    if n_win == 1:
        fig = plot_topomap_row(win_maps, ax=host_ax, cax=cax, **common)
        return fig, host_ax
    ncols = min(n_win, 4)
    nrows = int(math.ceil(n_win / ncols))
    w_slot = 0.94 / ncols
    h_slot = 0.88 / nrows
    sub_axes = []
    for i in range(n_win):
        r, c = divmod(i, ncols)
        x0 = 0.03 + c * w_slot
        y0 = 0.06 + (nrows - 1 - r) * h_slot
        sub_axes.append(host_ax.inset_axes([x0, y0, w_slot * 0.94, h_slot * 0.88]))
    host_ax.set_axis_off()
    fig = plot_topomap_row(win_maps, ax=sub_axes, cax=cax, **common)
    return fig, sub_axes[0]


def _heatmap_bar(ax: Any, cax: Any, own_fig: bool, label: str) -> None:
    """The colour key of a heatmap, unless the numbers in the cells are the key."""
    from ._render._axes import style_colorbar

    if cax is None and (not own_fig or ax._brainplot_colorbar_optional):
        return
    where = {"cax": cax} if cax is not None else {"ax": ax, "fraction": 0.046, "pad": 0.04}
    bar = root_figure(ax).colorbar(ax.images[0], **where)
    style_colorbar(bar, vlim=ax.images[0].get_clim(), label=label)


def plot(
    data: Any,
    *,
    kind: str = "paired",
    ax: Any = None,
    subfig: Any = None,
    cax: Any = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Plot statistical summaries, cluster-permutation rasters, connectivity, or distributions.

    Parameters
    ----------
    data : pandas.DataFrame | Mapping | array-like
        Input statistical table, statistic matrix, or connectivity matrix.
    kind : str, default 'paired'
        ``'raster'`` (channel × time statistic), ``'topomap'`` (statistic maps over time with the significant channels),
        ``'null'``, ``'timecourse'``, ``'heatmap'``, ``'forest'``, ``'scatter'``, ``'sweep'`` (result against a parameter),
        ``'connectivity'`` (matrix), ``'network'`` (links on the head, needs ``info``), ``'connectogram'`` (circle), or the
        distributions ``'paired'``, ``'histogram'``, ``'ecdf'``, ``'qq'``.
    ax, subfig, cax : matplotlib Axes / SubFigure, optional
        Optional target containers for composition inside ``bp.mosaic``.
    style : str | Style | None, optional
        Optional style preset override.
    **kwargs
        Forwarded to the underlying renderer plus post-plot options
        (``title``, ``xlabel``, ``ylabel``, ``xlim``, ``ylim``, ``caption``, ``save``).

    Returns
    -------
    Display
        :class:`brainplot.Display` handle wrapping the rendered figure.
    """
    kind = validate_kind(kind, _STATS_KINDS, "stats", kwargs)

    if ax is not None:
        kwargs["ax"] = ax
    if subfig is not None:
        kwargs["subfig"] = subfig
    if cax is not None:
        kwargs["cax"] = cax
    if style is not None:
        kwargs["style"] = style

    if kind == "network":
        return _draw_network(data, kwargs.pop("info"), **kwargs)

    kwargs.pop("compose", None)  # with ax= no colorbar is drawn anyway; accepted so every panel is called alike
    post_opts = collect_post_plot_options(kwargs)
    style_ov = extract_style_overrides(kwargs, keep=frozenset({"cmap"}), figure=kind if kind in AS_DRAWN else None)

    with scoped_style(style_ov) as active:
        if kind in ("raster", "topomap"):
            stat_method = kwargs.pop("stat_method", "fdr")
            alpha = float(kwargs.pop("alpha", 0.05))
            plot_vals, stat_res, cond_traces, extracted_info = _resolve_cluster_input(
                data, kind, kwargs, stat_method, alpha
            )

            if kind == "topomap":
                if extracted_info is not None and "info" not in kwargs:
                    kwargs["info"] = extracted_info
                if cond_traces is not None and "conditions" not in kwargs:
                    kwargs["conditions"] = cond_traces
                disp = _plot_cluster_topomap_impl(
                    plot_vals,
                    stat_res=stat_res,
                    stat_method=stat_method,
                    alpha=alpha,
                    active=active,
                    post_opts=post_opts,
                    **kwargs,
                )
                return disp

            from ._render._axes import style_colorbar
            from ._render.spectral import plot_cluster_raster

            windows_arg = kwargs.pop("mask_window", None)
            quantity = kwargs.pop("quantity", None)  # colour-bar name when the cells are not a statistic, e.g. "µV"
            external_cax, own_fig = prepare_axes_and_cax(kwargs, with_cax=True)
            ax_out = plot_cluster_raster(plot_vals, alpha=alpha, **kwargs)
            for win in _filled_windows(windows_arg, kwargs.get("times")):
                ax_out.axvspan(float(win[0]), float(win[1]), color="none", ec=active.ink, lw=0.6, ls="--", zorder=5)
            stat_lbl = quantity or str(kwargs.get("statistic", "t"))
            if external_cax is not None and ax_out.images:
                cb = root_figure(ax_out).colorbar(ax_out.images[0], cax=external_cax)
                style_colorbar(cb, vlim=ax_out.images[0].get_clim(), label=stat_lbl)
            elif own_fig and ax_out.images:
                cb = ax_out.figure.colorbar(ax_out.images[0], ax=ax_out, fraction=0.055, pad=0.04)
                style_colorbar(cb, vlim=ax_out.images[0].get_clim(), label=stat_lbl)

            if stat_res is not None:
                ax_out._brainplot_stats = stat_res
                root_figure(ax_out)._brainplot_provenance = {
                    "steps": [
                        {
                            "step": "cluster_stat_test",
                            "status": "applied",
                            "params": {"method": stat_method, "alpha": alpha},
                        }
                    ]
                }
            from ._guides import mappable_guides

            disp = Display(root_figure(ax_out), ax_out, kind="cluster", guides=mappable_guides(ax_out.images, stat_lbl))
            from ._caption import note_stats_figure

            note_stats_figure(
                "raster",
                data,
                info=kwargs.get("info", extracted_info),
                statistic=stat_lbl,
                stat_method=stat_method,
                alpha=alpha,
                computed=stat_res is not None,
            )
            return apply_post_plot_options(disp, post_opts, active=active)

        if kind in ("sweep", "heatmap"):
            from ._guides import mappable_guides
            from ._render import summary

            unit = str(kwargs.pop("quantity", "Effect")) if kind == "heatmap" else ""
            external_cax, own_fig = prepare_axes_and_cax(kwargs, with_cax=kind == "heatmap")
            ax_out = summary.plot_curve(data, **kwargs) if kind == "sweep" else summary.plot_heatmap(data, **kwargs)
            if kind == "heatmap":
                _heatmap_bar(ax_out, external_cax, own_fig, unit)
            disp = Display(root_figure(ax_out), ax_out, kind="stats", guides=mappable_guides(ax_out.images, unit))
            return apply_post_plot_options(disp, post_opts, active=active)

        if kind in ("timecourse", "null"):
            from ._render import group_panels

            prepare_axes_and_cax(kwargs, with_cax=False)
            ax_out = (group_panels.plot_timecourse if kind == "timecourse" else group_panels.plot_null)(data, **kwargs)
            return apply_post_plot_options(Display(root_figure(ax_out), ax_out, kind="stats"), post_opts, active=active)

        if kind in ("connectivity", "connectogram"):
            from ._render._axes import style_colorbar
            from ._render.modalities import plot_conn
            from ._guides import mappable_guides

            if kwargs.pop("compute", None) is not None:
                raise ValueError(
                    "brainplot does not estimate connectivity from raw time-series; "
                    "pass a precomputed (n_nodes, n_nodes) connectivity matrix."
                )
            conn_kind = "matrix" if kind == "connectivity" else "circle"
            external_cax, own_fig = prepare_axes_and_cax(kwargs, with_cax=True)
            ax_out = plot_conn(data, kind=conn_kind, **kwargs)
            mappable = ax_out.images[0] if ax_out.images else getattr(ax_out, "_brainplot_conn_mappable", None)
            if mappable is not None:
                if external_cax is not None:
                    cb = root_figure(ax_out).colorbar(mappable, cax=external_cax)
                    style_colorbar(cb, vlim=mappable.get_clim(), label="Connectivity")
                elif own_fig:
                    if conn_kind == "circle":
                        cb = ax_out.figure.colorbar(
                            mappable, ax=ax_out, shrink=0.72, aspect=33, fraction=0.042, pad=0.04
                        )
                    else:
                        ax_out.figure.set_layout_engine("constrained")
                        cb = ax_out.figure.colorbar(mappable, ax=ax_out, fraction=0.046, pad=0.04)
                    style_colorbar(cb, vlim=mappable.get_clim(), label="Connectivity")
            guides = mappable_guides([] if mappable is None else [mappable], "Connectivity")
            disp = Display(root_figure(ax_out), ax_out, kind="conn", guides=guides)
            from ._caption import note_stats_figure

            note_stats_figure(kind, data)
            return apply_post_plot_options(disp, post_opts, active=active)

        if kind in ("ecdf", "histogram", "qq"):
            from ._render.modalities import plot_distribution, refuse_distribution_y

            refuse_distribution_y(kind, kwargs)
            prepare_axes_and_cax(kwargs, with_cax=False)
            dist_kind = "hist" if kind == "histogram" else kind
            ax_out = plot_distribution(data, kind=dist_kind, **kwargs)
            disp = Display(root_figure(ax_out), ax_out, kind="distribution")
            return apply_post_plot_options(disp, post_opts, active=active)

        from ._render.modalities import plot_behavior, plot_stats

        prepare_axes_and_cax(kwargs, with_cax=False)
        annotate_stats = bool(kwargs.pop("annotate_stats", False))
        nonparametric = bool(kwargs.pop("nonparametric", False))
        subject = None
        if kind == "paired":
            subject = kwargs.pop("subject", None)
            ax_out = plot_behavior(data, kind="paired_points", subject=subject, **kwargs)
        else:
            ax_out = plot_stats(data, kind=kind, **kwargs)

        if annotate_stats and kind in ("paired", "scatter"):
            from collections.abc import Mapping

            import numpy as np

            from ._render._axes import house_font
            from .compute import compute_summary_stats

            xv = yv = None
            if kind == "scatter":
                x_col = kwargs.get("x")
                y_col = kwargs.get("y")
                if hasattr(data, "columns"):
                    num_cols = list(data.select_dtypes(include=[np.number]).columns)
                    xc = x_col or (num_cols[0] if len(num_cols) >= 2 else None)
                    yc = y_col or (num_cols[1] if len(num_cols) >= 2 else None)
                    if xc is not None and yc is not None:
                        xv = np.asarray(data[xc], dtype=float)
                        yv = np.asarray(data[yc], dtype=float)
                elif isinstance(data, Mapping):
                    keys = list(data.keys())
                    xc = x_col or (keys[0] if len(keys) >= 2 else None)
                    yc = y_col or (keys[1] if len(keys) >= 2 else None)
                    if xc is not None and yc is not None:
                        xv = np.asarray(data[xc], dtype=float)
                        yv = np.asarray(data[yc], dtype=float)
            else:  # paired
                xv, yv = _paired_values(data, kwargs, subject)

            if xv is not None and yv is not None and xv.size == yv.size and xv.size >= 2:
                stat_res = compute_summary_stats(xv, yv, kind=kind, nonparametric=nonparametric)
                text = ax_out.text(
                    0.04,
                    0.96,
                    stat_res["label"],
                    transform=ax_out.transAxes,
                    ha="left",
                    va="top",
                    fontproperties=house_font(6.5),
                    color=active.ink,
                )
                tag("stat_text", text)
                ax_out._brainplot_stats = stat_res
                root_figure(ax_out)._brainplot_provenance = {
                    "steps": [
                        {
                            "step": "compute_summary_stats",
                            "status": "applied",
                            "params": {"kind": kind, "test": stat_res["test"], "nonparametric": nonparametric},
                        }
                    ]
                }

        disp = Display(root_figure(ax_out), ax_out, kind="stats")
        return apply_post_plot_options(disp, post_opts, active=active)


def _paired_values(data: Any, kwargs: Any, subject: Any) -> Any:
    """The values of the two conditions a paired figure draws, a row per person."""
    from collections.abc import Mapping

    import numpy as np

    from ._render.modalities import subject_column

    names = kwargs.get("order")
    if isinstance(data, Mapping):
        pair = [np.asarray(data[k], dtype=float) for k in (names or data)]
        _only_two(pair)
        return pair
    if not hasattr(data, "columns"):
        pair = np.asarray(data, dtype=float)
        _only_two(pair)
        return pair
    group, value, person = kwargs.get("x"), kwargs.get("y"), subject_column(data, subject)
    if not (group and value):
        return None, None
    groups = list(names or dict.fromkeys(data[group]))
    _only_two(groups)
    if person is not None:  # match people by name, not by row
        return data.pivot_table(index=person, columns=group, values=value)[groups].dropna().to_numpy(float).T
    return [data.loc[data[group] == g, value].to_numpy(float) for g in groups]


def _only_two(conditions: Any) -> None:
    """Refuse the paired test of three or more conditions: it would compare two of them without naming which."""
    if len(conditions) > 2:
        raise ValueError(
            f"annotate_stats=True tests two conditions, but {len(conditions)} are drawn. Pass only the two you "
            "compare, or give the tests you ran as p_values={('A', 'B'): 0.01}."
        )


def _samples_in(window: Any, times_s: Any) -> Any:
    """Indices of the measurement samples in a window."""
    import numpy as np

    return np.flatnonzero(measurement_mask(times_s, *window[:2]))


def _filled_windows(windows: Any, times: Any) -> list[tuple[Any, ...]]:
    """``windows`` as a list, each with a sample in it when ``times`` are given."""
    from ._inputs import seconds
    from ._masks import normalize_windows

    out = normalize_windows(windows) or []
    for win in out if times is not None else ():
        _samples_in(win, seconds(times))
    return out


def _select_cluster_windows(
    times_s: Any,
    sig_mask: Any,
    *,
    windows: Any = None,
    n_maps: int = 4,
) -> tuple[list[tuple[int, int]], bool]:
    """Return list of (start_idx, end_idx_inclusive) time windows and whether significant cells exist."""
    import numpy as np

    n_t = int(times_s.size)
    if windows is not None:
        out: list[tuple[int, int]] = []
        for win in windows:
            idx = _samples_in(win, times_s)
            out.append((int(idx[0]), int(idx[-1])))
        has_sig = bool(sig_mask is not None and np.any(sig_mask))
        return out, has_sig

    has_sig = bool(sig_mask is not None and np.any(sig_mask))
    k = max(1, min(int(n_maps), n_t))
    if has_sig:
        any_t = np.any(np.asarray(sig_mask, dtype=bool), axis=0)
        sig_idx = np.flatnonzero(any_t)
        # Find contiguous segments
        breaks = np.flatnonzero(np.diff(sig_idx) > 1) + 1
        segs = np.split(sig_idx, breaks)
        if len(segs) == 1 and segs[0].size >= k * 2:
            # Split long significant cluster into k windows
            chunks = np.array_split(segs[0], k)
            return [(int(c[0]), int(c[-1])) for c in chunks if c.size > 0], True
        # Take up to k largest segments in chronological order
        if len(segs) > k:
            top = sorted(segs, key=lambda s: s.size, reverse=True)[:k]
            segs = sorted(top, key=lambda s: int(s[0]))
        return [(int(s[0]), int(s[-1])) for s in segs if s.size > 0], True

    # No significant cells: evenly spaced windows across time
    edges = np.linspace(0, n_t, k + 1, dtype=int)
    out = []
    for i in range(k):
        i0 = int(edges[i])
        i1 = max(i0, int(edges[i + 1]) - 1)
        out.append((i0, min(i1, n_t - 1)))
    return out, False


def _window_cluster_pvalue(
    i0: int,
    i1: int,
    *,
    prob: Any = None,
    cluster_ids: Any = None,
    p_of: dict[int, float],
    sig_mask: Any = None,
) -> float | None:
    """The smallest p value of the clusters in the samples ``i0`` to ``i1``; None where no cluster can be told."""
    import numpy as np

    if cluster_ids is not None and p_of:
        return min((p_of[int(v)] for v in np.unique(cluster_ids[:, i0 : i1 + 1]) if int(v) in p_of), default=None)

    if prob is not None:
        p_arr = np.asarray(prob, dtype=float)
        if p_arr.ndim == 2 and p_arr.shape[1] > i1:
            sub = p_arr[:, i0 : i1 + 1]
            if sig_mask is not None:
                m_sub = np.asarray(sig_mask, dtype=bool)[:, i0 : i1 + 1]
                if np.any(m_sub):
                    vals = sub[m_sub]
                    vals = vals[np.isfinite(vals)]
                    if vals.size:
                        return float(np.min(vals))
            vals = sub[np.isfinite(sub)]
            if vals.size:
                return float(np.min(vals))

    # Without cluster_ids, marked cells belong to a known cluster only when there is just one
    if len(p_of) == 1 and sig_mask is not None and np.any(np.asarray(sig_mask, dtype=bool)[:, i0 : i1 + 1]):
        return next(iter(p_of.values()))
    return None


def _picked(rows: list[int], *arrays: Any) -> list[Any]:
    return [a if a is None else a[rows] for a in arrays]


def _condition_rows(conditions: Any, shape: tuple[int, int], rows: list[int]) -> dict[str, Any]:
    import numpy as np

    arrays = {name: np.asarray(v, dtype=float) for name, v in (conditions or {}).items()}
    if wrong := {name: v.shape for name, v in arrays.items() if v.shape != shape}:
        raise ValueError(f"conditions= have the shapes {wrong}; expected {shape} to match the statistic.")
    return {name: v[rows] for name, v in arrays.items()}


def _like_values(cells: Any, name: str, shape: tuple[int, int], transposed: bool) -> Any:
    """A channel x time array given beside the statistic, turned as this one was."""
    import numpy as np

    if cells is None:
        return None
    arr = np.asarray(cells)
    if transposed and arr.shape == shape[::-1]:
        arr = arr.T
    if arr.shape != shape:
        raise ValueError(f"{name}= has shape {arr.shape}; the statistic has {shape} (channels x times).")
    return arr


def _cluster_p(posclusters: Any, negclusters: Any) -> dict[int, float]:
    """The p value of each cluster by its number in ``cluster_ids``: 1, 2, … and -1, -2, …"""
    return {
        sign * i: float(cl["prob"])
        for sign, found in ((1, posclusters), (-1, negclusters))
        for i, cl in enumerate(found or [], start=1)
        if isinstance(cl, dict) and "prob" in cl
    }


def _resolve_cluster_mask(
    mask: Any,
    shape: tuple[int, int],
    alpha: float,
    transposed: bool,
    *,
    p_of: Any = None,
    ids: Any = None,
    prob: Any = None,
) -> Any:
    """The significant cells: ``mask``, or else those of the clusters or p values below ``alpha``."""
    import numpy as np

    from ._masks import resolve_mask
    from ._parts import note

    if mask is None and ids is not None and p_of:
        return np.isin(ids, [i for i, p in p_of.items() if p < alpha])
    if mask is None and prob is not None:
        return np.asarray(prob, dtype=float) < alpha
    if mask is None:
        return None
    mask_arr, mask_note = resolve_mask(
        mask, expected_shape=shape, alpha=alpha, allow_transpose=True, transposed=transposed
    )
    if mask_note:
        note(mask_note)
    return mask_arr


def _cluster_topomap_vlim(win_maps: Any, vlim: Any, stat_unit: str) -> tuple[float, float]:
    import numpy as np

    if vlim is not None:
        return (float(vlim[0]), float(vlim[1]))
    finite = win_maps[np.isfinite(win_maps)]
    if stat_unit == "F":
        return (0.0, max(float(np.max(finite)) if finite.size else 1.0, 1e-6))
    peak = max(float(np.max(np.abs(finite))) if finite.size else 1.0, 1e-6)
    return (-peak, peak)


def _cluster_topomap_guides(ax: Any, primary_ax: Any, stat_unit: str) -> list[Any] | None:
    if ax is None or not getattr(primary_ax, "images", None):
        return None
    from ._guides import ColorGuide

    im = primary_ax.images[0]
    return [ColorGuide(cmap=im.get_cmap(), norm=im.norm, unit=stat_unit, quantity=stat_unit)]


def _say_nothing_found(fig: Any, has_sig: bool, *, tested: tuple[Any, ...]) -> None:
    """A line under the maps when a test was given and found nothing; without a test there is nothing to say."""
    from ._render._axes import house_font

    if has_sig or all(t is None for t in tested):
        return
    fig.text(
        0.5,
        0.01,
        "No significant clusters detected (unmasked time windows shown)",
        ha="center",
        va="bottom",
        color="#666666",
        fontproperties=house_font(6.5),
        fontstyle="italic",
    )


def _plot_cluster_topomap_impl(
    values: Any,
    *,
    stat_res: Any = None,
    stat_method: str = "fdr",
    alpha: float = 0.05,
    active: Any = None,
    post_opts: dict[str, Any] | None = None,
    info: Any = None,
    times: Any = None,
    ch_names: Any = None,
    mask: Any = None,
    statistic: str = "t",
    windows: Any = None,
    n_maps: int = 4,
    vlim: tuple[float, float] | None = None,
    cmap: Any = None,
    sensors: Any = None,
    mask_params: dict[str, Any] | None = None,
    show_waveform: bool = False,
    conditions: dict[str, Any] | None = None,
    prob: Any = None,
    cluster_ids: Any = None,
    posclusters: Any = None,
    negclusters: Any = None,
    clusters: Any = None,
    subfig: Any = None,
    ax: Any = None,
    cax: Any = None,
    style: Any = None,
) -> Display:
    """Render cluster-permutation scalp topomap sequence with optional cluster-averaged waveform.

    Accepts both ``(n_channels, n_times)`` and MNE-style ``(n_times, n_channels)`` arrays when
    ``n_times != n_channels``; square matrices are interpreted as ``(n_channels, n_times)``.

    Parameters
    ----------
    values : array-like | mne.Evoked | Mapping | tuple
        Statistic matrix ``(n_channels, n_times)``, 3-D subject array, paired Evoked lists, or MNE cluster tuple.
    stat_method : str, default 'fdr'
        Multiple-comparison method when computing statistics from 3-D subject data.
    alpha : float, default 0.05
        Significance threshold.
    info : mne.Info | None, optional
        Sensor metadata with head-frame montage positions.
    times : array-like | None, optional
        1-D time vector in seconds.
    ch_names : sequence of str | None, optional
        Channel names matching the channel axis of *values*.
    mask : array-like | tuple | None, optional
        Boolean significance mask or MNE cluster result.
    statistic : str, default 't'
        Statistic label (``'t'`` or ``'F'``).
    windows : tuple | sequence of tuple | None, optional
        Explicit ``(tmin, tmax)`` averaging windows in seconds.
    n_maps : int, default 4
        Number of topomap windows when *windows* is omitted.
    vlim : tuple of float | None, optional
        Explicit color limits ``(vmin, vmax)``.
    cmap : str | Colormap | None, optional
        Colormap override.
    sensors : bool | str | None, optional
        Whether to show sensor markers.
    mask_params : dict | None, optional
        Style parameters for significant-sensor markers.
    show_waveform : bool, default False
        Add a cluster-averaged waveform panel beneath the topomap row.
    conditions : dict | None, optional
        Optional ``{name: array}`` condition traces for the waveform panel.
    prob : array-like | None, optional
        Optional per-cell p-value array.
    cluster_ids : array-like | None, optional
        Optional integer cluster id array matching *values*.
    posclusters, negclusters : sequence of dict | None, optional
        Optional FieldTrip-style positive/negative cluster summaries with ``'prob'``.
    clusters : sequence | None, optional
        Optional cluster definitions.
    subfig : SubFigure | None, optional
        Target Matplotlib SubFigure for composition.
    ax, cax : Axes | None, optional
        Target Axes and optional colorbar Axes.
    style : str | Style | None, optional
        Per-call style override.
    """
    import mne
    import numpy as np

    from ._house import MM
    from ._inputs import seconds
    from ._masks import normalize_windows, orient_channel_time, rows_of
    from ._render._axes import apply_style, house_font, set_tick_fonts, time_axis
    from ._render.topomap import plot_topomap_row

    if info is None or not isinstance(info, mne.Info):
        raise ValueError(
            "bp.stats.topomap() requires info= (an mne.Info with sensor coordinates). "
            "Pass info=info or supply lists of mne.Evoked objects."
        )
    if len(info["ch_names"]) < 2:
        raise ValueError(
            f"bp.stats.topomap() requires at least 2 channels with sensor coordinates; got {len(info['ch_names'])}."
        )
    if times is None:
        raise ValueError("bp.stats.topomap() requires times= (1-D array in seconds).")
    times_s = seconds(times)
    mat, names, transposed = orient_channel_time(values, times=times_s, ch_names=ch_names, info=info)
    if mat.shape[0] != len(info["ch_names"]):
        raise ValueError(
            f"Statistic channel count ({mat.shape[0]}) does not match info channel count ({len(info['ch_names'])})."
        )

    cluster_ids = _like_values(cluster_ids, "cluster_ids", mat.shape, transposed)
    prob = _like_values(prob, "prob", mat.shape, transposed)
    p_of = _cluster_p(posclusters, negclusters)
    mask_arr = _resolve_cluster_mask(mask, mat.shape, alpha, transposed, p_of=p_of, ids=cluster_ids, prob=prob)
    rows, info = rows_of(info, [str(c) for c in names])
    conditions = _condition_rows(conditions, mat.shape, rows)
    mat, mask_arr, cluster_ids, prob = _picked(rows, mat, mask_arr, cluster_ids, prob)
    norm_windows = [(float(w[0]), float(w[1])) for w in normalize_windows(windows) or ()] or None

    stat_name = str(statistic or "t").strip()
    stat_unit = "F" if stat_name.upper() == "F" else "t"

    win_bounds, has_sig = _select_cluster_windows(times_s, mask_arr, windows=norm_windows, n_maps=n_maps)
    n_win = len(win_bounds)
    win_maps = np.zeros((n_win, mat.shape[0]), dtype=float)
    win_masks = np.zeros((n_win, mat.shape[0]), dtype=bool)
    win_labels: list[str] = []

    for w_i, (i0, i1) in enumerate(win_bounds):
        win_maps[w_i] = np.nanmean(mat[:, i0 : i1 + 1], axis=1)
        if mask_arr is not None:
            win_masks[w_i] = np.any(mask_arr[:, i0 : i1 + 1], axis=1)
        t0_ms = times_s[i0] * 1000.0
        t1_ms = times_s[i1] * 1000.0
        lbl = f"{t0_ms:.0f} ms" if i0 == i1 else f"{t0_ms:.0f}–{t1_ms:.0f} ms"
        pval = _window_cluster_pvalue(
            i0,
            i1,
            prob=prob,
            cluster_ids=cluster_ids,
            p_of=p_of,
            sig_mask=mask_arr,
        )
        if pval is not None and np.isfinite(pval):
            lbl = f"{lbl}\n{p_text(pval)}"
        win_labels.append(lbl)

    use_vlim = _cluster_topomap_vlim(win_maps, vlim, stat_unit)

    use_cmap = ("magma" if stat_unit == "F" else active.cmap) if cmap is None else cmap
    from ._render.topomap import _MASK_MARK

    use_mask_params = dict(_MASK_MARK)
    if mask_params:
        use_mask_params.update(mask_params)

    post = dict(post_opts or {})
    title_opt = post.pop("title", None)

    if show_waveform:
        if ax is not None:
            raise ValueError("show_waveform=True requires a full Figure or subfig=, not a single ax=.")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure, SubFigure

        if subfig is not None:
            if not isinstance(subfig, SubFigure):
                raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
            container = subfig
            fig = root_figure(subfig)
        else:
            fig_w_mm = max(125.0, n_win * 36.0 + 22.0)
            fig_h_mm = 104.0
            fig = Figure(
                figsize=size_in((fig_w_mm * MM, fig_h_mm * MM)),
                dpi=150,
                facecolor=active.facecolor,
                layout="constrained",
            )
            FigureCanvasAgg(fig)
            container = fig

        top_sf, bot_sf = container.subfigures(2, 1, height_ratios=[1.05, 1.0], hspace=0.14)
        plot_topomap_row(
            win_maps,
            info=info,
            unit=stat_unit,
            vlim=use_vlim,
            labels=win_labels,
            mask=win_masks if has_sig else None,
            mask_params=use_mask_params,
            cmap=use_cmap,
            sensors=sensors,
            subfig=top_sf,
            style=style,
        )

        wf_ax = bot_sf.add_subplot(111)
        apply_style(wf_ax, style, mode="erp")
        if has_sig and mask_arr is not None:
            cluster_chs = np.flatnonzero(np.any(mask_arr, axis=1))
        else:
            cluster_chs = np.arange(mat.shape[0])

        wf_ylabel = "Amplitude"
        if conditions:
            cond_traces: list[tuple[str, np.ndarray]] = []
            for c_name, c_mat in conditions.items():
                cond_traces.append((str(c_name), np.mean(c_mat[cluster_chs], axis=0)))

            # Decide V -> uV scaling consistently across all condition traces combined
            peak_amp = max((float(np.max(np.abs(tr))) for _, tr in cond_traces), default=0.0)
            if 0.0 < peak_amp < 1e-2:
                scale = 1e6
                wf_ylabel = "Amplitude (µV)"
            else:
                scale = 1.0
                wf_ylabel = "Amplitude"

            for c_idx, (c_name, trace) in enumerate(cond_traces):
                wf_ax.plot(
                    times_s,
                    trace * scale,
                    color=active.colors[c_idx % len(active.colors)],
                    lw=1.3,
                    label=c_name,
                )
            wf_ax.legend(frameon=False, fontsize=active.legend_size, loc="upper right")
        else:
            trace = np.mean(mat[cluster_chs], axis=0)
            wf_ax.plot(times_s, trace, color=active.colors[0], lw=1.3, label=f"Mean {stat_unit}")
            wf_ylabel = f"Cluster mean ({stat_unit})"

        if has_sig:
            for i0, i1 in win_bounds:
                wf_ax.axvspan(times_s[i0], times_s[i1], color=active.colors[0], alpha=0.14, lw=0)
        if times_s[0] <= 0.0 <= times_s[-1]:
            wf_ax.axvline(0.0, color="0.65", lw=0.6, ls="--", zorder=1)
        time_axis(wf_ax, times_s, "ms", mode="waveform")
        wf_ax.set_ylabel(wf_ylabel, fontproperties=house_font())
        set_tick_fonts(wf_ax)
        primary_ax = wf_ax
    elif ax is not None:
        fig, primary_ax = _draw_cluster_maps_on_ax(
            ax,
            win_maps,
            info=info,
            stat_unit=stat_unit,
            use_vlim=use_vlim,
            win_labels=win_labels,
            win_masks=win_masks,
            has_sig=has_sig,
            use_mask_params=use_mask_params,
            use_cmap=use_cmap,
            sensors=sensors,
            style=style,
            cax=cax,
            plot_topomap_row=plot_topomap_row,
        )
    else:
        fig = plot_topomap_row(
            win_maps,
            info=info,
            unit=stat_unit,
            vlim=use_vlim,
            labels=win_labels,
            mask=win_masks if has_sig else None,
            mask_params=use_mask_params,
            cmap=use_cmap,
            sensors=sensors,
            subfig=subfig,
            style=style,
        )
        primary_ax = fig.axes[0]

    found = has_sig or min(p_of.values(), default=1.0) < alpha  # perhaps nothing tells where
    _say_nothing_found(fig, found, tested=(mask, stat_res, prob, posclusters, negclusters, clusters))

    if title_opt is not None:
        fig.suptitle(
            str(title_opt),
            color=active.ink,
            fontproperties=house_font(8.5),
            fontweight="bold",
        )

    if stat_res is not None:
        primary_ax._brainplot_stats = stat_res
    fig._brainplot_provenance = {
        "steps": [
            {
                "step": "cluster_topomap",
                "status": "applied",
                "params": {
                    "statistic": stat_unit,
                    "n_windows": n_win,
                    "has_significant": has_sig,
                    "show_waveform": bool(show_waveform),
                    "method": stat_method if stat_res is not None else "precomputed",
                    "alpha": alpha if stat_res is not None else None,
                },
            }
        ]
    }
    guides = _cluster_topomap_guides(ax, primary_ax, stat_unit)
    disp = Display(fig, primary_ax, kind="cluster_topomap", guides=guides)
    from ._caption import note_stats_figure

    note_stats_figure(
        "cluster_topomap",
        (conditions, values),
        info=info,
        statistic=stat_unit,
        stat_method=stat_method,
        alpha=alpha,
        computed=stat_res is not None,
        windows=times_s[np.array(win_bounds)].tolist(),
    )
    return apply_post_plot_options(disp, post, active=active)


def _draw_network(matrix: Any, info: Any, *, quantity: str = "Connectivity", **kwargs: Any) -> Display:
    """Draw the strongest links of a channel × channel matrix on the head."""
    from ._guides import ColorGuide
    from ._house import MM
    from ._render._axes import style_colorbar
    from ._render.group_panels import plot_network

    kwargs.pop("compose", None)
    post_opts = collect_post_plot_options(kwargs)
    with scoped_style(extract_style_overrides(kwargs, keep=frozenset({"cmap"}), figure="network")) as active:
        external_cax, own_fig = prepare_axes_and_cax(kwargs, with_cax=True)
        ax = plot_network(matrix, info, **kwargs)
        m = ax._brainplot_conn_mappable
        if external_cax is not None or own_fig:
            where = (
                {"cax": external_cax}
                if external_cax is not None
                else {"ax": ax, "shrink": 0.6, "fraction": 0.05, "pad": 0.03}
            )
            style_colorbar(root_figure(ax).colorbar(m, **where), vlim=m.get_clim(), label=quantity)
        if own_fig:
            fig = root_figure(ax)
            fig.set_size_inches(*size_in((62 * MM, 46 * MM)))
            fig.set_layout_engine(None)
            fig.subplots_adjust(left=0.01, right=0.80, bottom=0.02, top=0.98)
        from ._caption import note_stats_figure

        note_stats_figure("network", info=info)
        guide = ColorGuide(cmap=m.get_cmap(), norm=m.norm, unit=quantity, quantity=quantity)
        return apply_post_plot_options(
            Display(root_figure(ax), ax, kind="conn", guides=[guide]), post_opts, active=active
        )


def _draw_raster_topomap(stat_data: Any, **kwargs: Any) -> Display:
    from ._render.presets import plot_cluster_summary

    return draw_combined("raster_topomap", plot_cluster_summary, stat_data, **kwargs)


def _draw_topomap_waveform(result: Any, *args: Any, **kwargs: Any) -> Display:
    from ._render.cluster_layouts import plot_cluster_waves

    return draw_combined("topomap_waveform", plot_cluster_waves, result, *args, **kwargs)


__getattr__ = figure_getattr(__name__)
