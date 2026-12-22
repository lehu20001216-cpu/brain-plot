"""Decoding & MVPA domain namespace (``brainplot.decoding`` / ``bp.decoding``).

Covers time-resolved classification/regression accuracy curves and temporal
generalization matrices (train-time × test-time). Connectivity matrices route
to :mod:`brainplot.stats`::

    import brainplot as bp

    disp = bp.decoding.plot(times, scores, kind="timecourse", chance=0.5)
    disp = bp.decoding.plot(times, gen_matrix, kind="generalization", chance=0.5)
"""

from __future__ import annotations

from typing import Any

from ._display import Display
from ._namespace import validate_kind
from ._pipeline import (
    apply_post_plot_options,
    collect_post_plot_options,
    extract_style_overrides,
    prepare_axes_and_cax,
    root_figure,
    scoped_style,
)
from ._tokens import MAGNITUDE_CMAP

__all__ = ["plot", "timecourse", "generalization"]

_DECODING_KINDS = ("auto", "timecourse", "generalization", "conn", "connectivity", "circle", "network", "confusion")


def _network(matrix: Any, info: Any, *, quantity: str = "Connectivity", **kwargs: Any) -> Display:
    from ._compose import ColorGuide
    from ._house import MM
    from ._render._axes import style_colorbar
    from ._render.group_panels import plot_network

    kwargs.pop("compose", None)
    post_opts = collect_post_plot_options(kwargs)
    with scoped_style(extract_style_overrides(kwargs, keep=frozenset({"cmap"}))) as active:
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
            fig.set_size_inches(58 * MM, 46 * MM)
            fig.subplots_adjust(left=0.01, right=0.86, bottom=0.02, top=0.98)
        guide = ColorGuide(cmap=m.get_cmap(), norm=m.norm, unit=quantity, quantity=quantity)
        return apply_post_plot_options(
            Display(root_figure(ax), ax, kind="conn", guides=[guide]), post_opts, active=active
        )


def plot(
    data: Any,
    scores: Any = None,
    *,
    kind: str = "auto",
    ax: Any = None,
    subfig: Any = None,
    cax: Any = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Plot time-resolved MVPA decoding, temporal generalization, or connectivity.

    Parameters
    ----------
    data : array-like
        - ``times`` array (in seconds) when ``scores`` is passed as the second positional argument.
        - ``scores`` array when ``times=...`` is passed as a keyword argument.
        - Square connectivity matrix for ``kind='conn'`` / ``'connectivity'``.
    scores : array-like | None, optional
        Decoding scores array when ``data`` is ``times``.
    kind : {'auto', 'timecourse', 'generalization', 'conn', 'connectivity', 'circle', 'network', 'confusion'}, default 'auto'
        Decoding plot variant. ``'auto'`` chooses ``'generalization'`` when ``scores`` is
        a square 2-D ``(n_times, n_times)`` matrix (or 3-D subject stack), otherwise ``'timecourse'``.
    ax, subfig, cax : matplotlib Axes / SubFigure, optional
        Optional target containers for composition inside ``bp.mosaic``.
    style : str | Style | None, optional
        Optional style preset override.
    **kwargs
        Forwarded to the underlying renderer (e.g. ``sem``, ``chance``, ``sig_mask``,
        ``metric``, ``vlim``, ``cmap``, ``stat_test``, ``auto_sem``, ``alpha``)
        plus post-plot options (``title``, ``xlabel``, ``ylabel``, ``xlim``, ``ylim``,
        ``caption``, ``save``).

    Returns
    -------
    Display
        :class:`brainplot.Display` handle wrapping the rendered figure.
    """
    validate_kind(kind, _DECODING_KINDS, "decoding")

    if ax is not None:
        kwargs["ax"] = ax
    if subfig is not None:
        kwargs["subfig"] = subfig
    if cax is not None:
        kwargs["cax"] = cax
    if style is not None:
        kwargs["style"] = style

    if kind in ("conn", "connectivity", "circle"):
        from . import stats

        return stats.plot(data, kind="circle" if kind == "circle" else "conn", **kwargs)

    if kind == "confusion":  # rows true class, columns predicted class, cells as shares of each row
        from . import stats

        cells = {
            "cmap": MAGNITUDE_CMAP,
            "fmt": ".0%",
            "vlim": (0.0, 1.0),
            "quantity": "Share",
            "xlabel": "Predicted",
            "ylabel": "True",
        }
        labels = kwargs.pop("labels", None)
        return stats.plot(data, kind="heatmap", **{**cells, "row_labels": labels, "col_labels": labels, **kwargs})
    if kind == "network":
        return _network(data, scores if scores is not None else kwargs.pop("info"), **kwargs)

    if scores is not None and not isinstance(scores, bool):
        times_arg, scores_arg = data, scores
    elif "times" in kwargs:
        times_arg, scores_arg = kwargs.pop("times"), data
    else:
        raise ValueError("bp.decoding.plot() requires (times, scores) or (scores, times=times).")

    import numpy as np

    from .compute import compute_paired_or_onesample_stats

    post_opts = collect_post_plot_options(kwargs)
    style_ov = extract_style_overrides(kwargs, keep=frozenset({"cmap"}))
    stat_test = kwargs.pop("stat_test", None)
    auto_sem = bool(kwargs.pop("auto_sem", False))
    alpha = float(kwargs.pop("alpha", 0.05))
    kwargs.pop("compose", None)  # accepted so every panel is called alike

    arr = np.asarray(scores_arg, dtype=float)
    t_arr = np.asarray(times_arg, dtype=float)
    is_subj_gen = arr.ndim == 3 and arr.shape[1:] == (t_arr.size, t_arr.size)
    is_gen = kind == "generalization" or (
        kind == "auto" and (is_subj_gen or (arr.ndim == 2 and arr.shape == (t_arr.size, t_arr.size)))
    )

    with scoped_style(style_ov) as active:
        if is_gen:
            from ._render._axes import style_colorbar
            from ._render.decoding import plot_mvpa_generalization

            external_cax, own_fig = prepare_axes_and_cax(kwargs, with_cax=True)
            plot_scores = arr
            stat_res = None
            if is_subj_gen:
                plot_scores = arr.mean(axis=0)
                if stat_test is not None and kwargs.get("sig_mask") is None:
                    method_key = "fdr" if str(stat_test).strip().lower() == "fdr" else "none"
                    stat_res = compute_paired_or_onesample_stats(
                        arr,
                        chance=float(kwargs.get("chance", 0.5)),
                        method=method_key,
                        alpha=alpha,
                    )
                    kwargs["sig_mask"] = stat_res["sig_mask"]

            ax_out = plot_mvpa_generalization(times_arg, plot_scores, **kwargs)
            metric_lbl = str(kwargs.get("metric", "AUC"))
            mappable = ax_out.images[0] if ax_out.images else (ax_out.collections[0] if ax_out.collections else None)
            if external_cax is not None and mappable is not None:
                cb = root_figure(ax_out).colorbar(mappable, cax=external_cax)
                style_colorbar(cb, vlim=mappable.get_clim(), label=metric_lbl)
            elif own_fig and mappable is not None:
                cb = ax_out.figure.colorbar(mappable, ax=ax_out, fraction=0.055, pad=0.04)
                style_colorbar(cb, vlim=mappable.get_clim(), label=metric_lbl)

            if is_subj_gen:
                prov_steps = [
                    {
                        "step": "decoding_group_mean",
                        "status": "applied",
                        "params": {"n_subjects": int(arr.shape[0]), "kind": "generalization"},
                    }
                ]
                if stat_res is not None:
                    ax_out._brainplot_stats = stat_res
                    prov_steps.append(
                        {
                            "step": "decoding_stat_test",
                            "status": "applied",
                            "params": {
                                "method": str(stat_test),
                                "chance": float(kwargs.get("chance", 0.5)),
                                "alpha": alpha,
                            },
                        }
                    )
                root_figure(ax_out)._brainplot_provenance = {"steps": prov_steps}
            from ._compose import mappable_guides

            disp = Display(
                root_figure(ax_out),
                ax_out,
                kind="mvpa",
                guides=mappable_guides([mappable] if mappable is not None else [], metric_lbl),
            )
            return apply_post_plot_options(disp, post_opts, active=active)

        from ._render.decoding import plot_mvpa_timecourse

        prepare_axes_and_cax(kwargs, with_cax=False)
        plot_scores = arr
        stat_res = None
        prov_steps_tc: list[dict[str, Any]] = []
        if arr.ndim == 2 and arr.shape[1] == t_arr.size and (stat_test is not None or auto_sem):
            plot_scores = arr.mean(axis=0)
            prov_steps_tc.append(
                {
                    "step": "decoding_group_mean",
                    "status": "applied",
                    "params": {"n_subjects": int(arr.shape[0]), "kind": "timecourse"},
                }
            )
            if kwargs.get("sem") is None and arr.shape[0] >= 2:
                kwargs["sem"] = arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0])
            if stat_test is not None and kwargs.get("sig_mask") is None:
                method_key = "fdr" if str(stat_test).strip().lower() == "fdr" else "none"
                stat_res = compute_paired_or_onesample_stats(
                    arr,
                    chance=float(kwargs.get("chance", 0.5)),
                    method=method_key,
                    alpha=alpha,
                )
                kwargs["sig_mask"] = stat_res["sig_mask"]
                prov_steps_tc.append(
                    {
                        "step": "decoding_stat_test",
                        "status": "applied",
                        "params": {"method": method_key, "chance": float(kwargs.get("chance", 0.5)), "alpha": alpha},
                    }
                )

        ax_out = plot_mvpa_timecourse(times_arg, plot_scores, **kwargs)
        if stat_res is not None:
            ax_out._brainplot_stats = stat_res
        if prov_steps_tc:
            root_figure(ax_out)._brainplot_provenance = {"steps": prov_steps_tc}
        disp = Display(root_figure(ax_out), ax_out, kind="mvpa")
        return apply_post_plot_options(disp, post_opts, active=active)


def timecourse(times: Any, scores: Any = None, **kwargs: Any) -> Display:
    """Convenience alias for ``bp.decoding.plot(..., kind='timecourse')``."""
    return plot(times, scores, kind="timecourse", **kwargs)


def generalization(times: Any, scores: Any = None, **kwargs: Any) -> Display:
    """Convenience alias for ``bp.decoding.plot(..., kind='generalization')``."""
    return plot(times, scores, kind="generalization", **kwargs)
