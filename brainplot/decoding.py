"""Decoding & MVPA domain namespace (``brainplot.decoding`` / ``bp.decoding``).

Covers time-resolved classification/regression accuracy curves and temporal
generalization matrices (train-time × test-time), and confusion matrices::

    import brainplot as bp

    disp = bp.decoding.decoding(times, scores, chance=0.5)
    disp = bp.decoding.generalization(times, gen_matrix, chance=0.5)
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ._display import Display
from ._namespace import FIGURES, figure_getattr, validate_kind
from ._pipeline import (
    apply_post_plot_options,
    collect_post_plot_options,
    extract_style_overrides,
    prepare_axes_and_cax,
    root_figure,
    scoped_style,
)
from ._tokens import MAGNITUDE_CMAP

__all__ = ["plot"]

_DECODING_KINDS = ("auto", *FIGURES["decoding"])


def _prepare_decoding_group(
    arr: Any, t_arr: Any, kwargs: dict[str, Any], stat_test: Any, alpha: float
) -> tuple[Any, Any, list[dict[str, Any]]]:
    """Collapse a 2-D ``(n_subjects, n_times)`` score stack when ``ci`` or ``stat_test`` is requested."""
    from ._masks import ci_half_width, parse_ci_spec
    from .compute import compute_paired_or_onesample_stats, resolve_stat_test

    stat_method = resolve_stat_test(stat_test)
    ci_arg = kwargs.get("ci")
    ci_kind, _ = parse_ci_spec(ci_arg)
    if not (arr.ndim == 2 and arr.shape[1] == t_arr.size and (stat_method is not None or ci_kind in ("se", "ci"))):
        return arr, None, []
    plot_scores = arr.mean(axis=0)
    prov: list[dict[str, Any]] = [
        {
            "step": "decoding_group_mean",
            "status": "applied",
            "params": {"n_subjects": int(arr.shape[0]), "kind": "timecourse"},
        }
    ]
    if arr.shape[0] >= 2 and (ci_kind in ("se", "ci") or (ci_arg is None and stat_method is not None)):
        use_ci = "se" if ci_arg is None else ci_arg
        kwargs["ci"] = ci_half_width(arr, use_ci)
        if use_ci == "se":
            kwargs.setdefault("band_label", "±1 SE")
    stat_res = None
    if stat_method is not None and kwargs.get("mask") is None:
        method_key = stat_method
        stat_res = compute_paired_or_onesample_stats(
            arr,
            chance=float(kwargs.get("chance", 0.5)),
            method=method_key,
            alpha=alpha,
        )
        kwargs["mask"] = stat_res["sig_mask"]
        prov.append(
            {
                "step": "decoding_stat_test",
                "status": "applied",
                "params": {"method": method_key, "chance": float(kwargs.get("chance", 0.5)), "alpha": alpha},
            }
        )
    return plot_scores, stat_res, prov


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
    """Plot time-resolved decoding, temporal generalization, or a confusion matrix.

    Parameters
    ----------
    data : array-like
        - ``times`` array (in seconds) when ``scores`` is passed as the second positional argument.
        - ``{condition: (n_subjects, n_times)}`` with ``times=...``: one curve each, the mean (``ci=0.95`` adds its interval).
        - ``scores`` array when ``times=...`` is passed as a keyword argument.
        - Class × class counts or shares for ``kind='confusion'``.
    scores : array-like | None, optional
        Decoding scores array when ``data`` is ``times``.
    kind : {'auto', 'decoding', 'generalization', 'confusion'}, default 'auto'
        Decoding plot variant. ``'auto'`` chooses ``'generalization'`` when ``scores`` is
        a square 2-D ``(n_times, n_times)`` matrix (or 3-D subject stack), otherwise ``'decoding'``.
    ax, subfig, cax : matplotlib Axes / SubFigure, optional
        Optional target containers for composition inside ``bp.mosaic``.
    style : str | Style | None, optional
        Optional style preset override.
    **kwargs
        Forwarded to the underlying renderer (e.g. ``ci``, ``chance``, ``mask``,
        ``metric``, ``vlim``, ``cmap``, ``stat_test``, ``alpha``)
        plus post-plot options (``title``, ``xlabel``, ``ylabel``, ``xlim``, ``ylim``,
        ``caption``, ``save``).

    Returns
    -------
    Display
        :class:`brainplot.Display` handle wrapping the rendered figure.
    """
    kind = validate_kind(kind, _DECODING_KINDS, "decoding", kwargs)

    if ax is not None:
        kwargs["ax"] = ax
    if subfig is not None:
        kwargs["subfig"] = subfig
    if cax is not None:
        kwargs["cax"] = cax
    if style is not None:
        kwargs["style"] = style

    if kind.startswith("stats."):
        from . import stats

        if kind == "stats.network" and scores is not None:
            kwargs["info"] = scores
        return stats.plot(data, kind=kind.split(".")[1], **kwargs)

    if kind == "confusion":  # rows true class, columns predicted class, cells as shares of each row
        from . import stats

        cells = {
            "cmap": MAGNITUDE_CMAP,
            "fmt": ".0%",
            "vlim": (0.0, 1.0),
            "quantity": "Share",
            "square": True,
            "xlabel": "Predicted",
            "ylabel": "True",
        }
        labels = kwargs.pop("labels", None)
        return stats.plot(data, kind="heatmap", **{**cells, "row_labels": labels, "col_labels": labels, **kwargs})

    if isinstance(data, Mapping):  # one curve per condition
        from ._render.group_panels import named_curves

        ci_req = kwargs.pop("ci", None)
        curves = named_curves(data, ci_req)
        data, kind = curves.pop("means"), "decoding"
        kwargs = {**curves, **kwargs}
    if scores is not None and not isinstance(scores, bool):
        times_arg, scores_arg = data, scores
    elif "times" in kwargs:
        times_arg, scores_arg = kwargs.pop("times"), data
    else:
        raise ValueError("bp.decoding.plot() requires (times, scores) or (scores, times=times).")

    import numpy as np

    from .compute import compute_paired_or_onesample_stats, resolve_stat_test

    post_opts = collect_post_plot_options(kwargs)
    stat_test = kwargs.pop("stat_test", None)
    stat_method = resolve_stat_test(stat_test)
    alpha = float(kwargs.pop("alpha", 0.05))
    kwargs.pop("compose", None)  # accepted so every panel is called alike

    arr = np.asarray(scores_arg, dtype=float)
    t_arr = np.asarray(times_arg, dtype=float)
    is_subj_gen = arr.ndim == 3 and arr.shape[1:] == (t_arr.size, t_arr.size)
    is_gen = kind == "generalization" or (
        kind == "auto" and (is_subj_gen or (arr.ndim == 2 and arr.shape == (t_arr.size, t_arr.size)))
    )

    figure = "generalization" if is_gen else "decoding"
    style_ov = extract_style_overrides(kwargs, keep=frozenset({"cmap"}), figure=figure)
    with scoped_style(style_ov) as active:
        if is_gen:
            from ._render._axes import style_colorbar
            from ._render.decoding import plot_mvpa_generalization

            external_cax, own_fig = prepare_axes_and_cax(kwargs, with_cax=True)
            plot_scores = arr
            stat_res = None
            if is_subj_gen:
                plot_scores = arr.mean(axis=0)
                if stat_method is not None and kwargs.get("mask") is None:
                    method_key = stat_method
                    stat_res = compute_paired_or_onesample_stats(
                        arr,
                        chance=float(kwargs.get("chance", 0.5)),
                        method=method_key,
                        alpha=alpha,
                    )
                    kwargs["mask"] = stat_res["sig_mask"]

            ax_out = plot_mvpa_generalization(times_arg, plot_scores, alpha=alpha, **kwargs)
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
                                "method": stat_method,
                                "chance": float(kwargs.get("chance", 0.5)),
                                "alpha": alpha,
                            },
                        }
                    )
                root_figure(ax_out)._brainplot_provenance = {"steps": prov_steps}
            from ._guides import mappable_guides

            disp = Display(
                root_figure(ax_out),
                ax_out,
                kind="mvpa",
                guides=mappable_guides([mappable] if mappable is not None else [], metric_lbl),
            )
            return apply_post_plot_options(disp, post_opts, active=active)

        from ._render.decoding import plot_mvpa_timecourse

        prepare_axes_and_cax(kwargs, with_cax=False)
        plot_scores, stat_res, prov_steps_tc = _prepare_decoding_group(arr, t_arr, kwargs, stat_test, alpha)
        ax_out = plot_mvpa_timecourse(times_arg, plot_scores, alpha=alpha, **kwargs)
        if stat_res is not None:
            ax_out._brainplot_stats = stat_res
        if prov_steps_tc:
            root_figure(ax_out)._brainplot_provenance = {"steps": prov_steps_tc}
        disp = Display(root_figure(ax_out), ax_out, kind="mvpa")
        return apply_post_plot_options(disp, post_opts, active=active)


__getattr__ = figure_getattr(__name__)
