"""Decoding & MVPA domain namespace (``brainplot.decoding`` / ``bp.decoding``).

Covers time-resolved classification/regression accuracy curves, temporal
generalization matrices (train-time × test-time), and functional connectivity::

    import brainplot as bp

    disp = bp.decoding.plot(times, scores, kind="timecourse", chance=0.5)
    disp = bp.decoding.plot(times, gen_matrix, kind="generalization", chance=0.5)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ._adapters import is_spec_input
from ._display import Display
from ._namespace import validate_kind

__all__ = ["plot", "timecourse", "generalization"]

_DECODING_KINDS = ("auto", "timecourse", "generalization", "conn", "connectivity")


def plot(
    data: Any,
    scores: Any = None,
    *,
    kind: str = "auto",
    show: bool | int = True,
    **kwargs: Any,
) -> Display | list[Path]:
    """Plot time-resolved MVPA decoding, temporal generalization, or connectivity.

    Parameters
    ----------
    data : array-like | str | Path | dict
        - ``times`` array (in seconds) when ``scores`` is passed as the second positional argument.
        - ``scores`` array when ``times=...`` is passed as a keyword argument.
        - Square connectivity matrix for ``kind='conn'`` / ``'connectivity'``.
        - JSON spec path or spec ``dict`` for declarative mode.
    scores : array-like | bool | int | None, optional
        Decoding scores array in direct mode, or ``show`` flag in declarative spec mode.
    kind : {'auto', 'timecourse', 'generalization', 'conn', 'connectivity'}, default 'auto'
        Decoding plot variant. ``'auto'`` chooses ``'generalization'`` when ``scores`` is
        a square 2-D ``(n_times, n_times)`` matrix, otherwise ``'timecourse'``.
    show : bool | int, default True
        Display PNGs inline in notebooks (declarative spec mode).
    **kwargs
        Forwarded to the underlying renderer (e.g. ``sem``, ``chance``, ``sig_mask``,
        ``metric``, ``vlim``, ``cmap``, ``ax``, ``cax``, ``style``).

    Returns
    -------
    Display | list[Path]
        :class:`brainplot.Display` in direct in-process mode; ``list[Path]`` in spec mode.
    """
    import brainplot as _bp

    validate_kind(kind, _DECODING_KINDS, "decoding")

    if kind in ("conn", "connectivity"):
        if is_spec_input(data):
            use_show = show if scores is None else scores
            return _bp._plot("conn", data, use_show)
        from ._render.modalities import plot_conn

        ax = plot_conn(data, **kwargs)
        return _bp._wrap_display(ax, kind="conn")

    if is_spec_input(data):
        use_show = show if scores is None else scores
        return _bp._plot("mvpa", data, use_show)

    if scores is not None and not isinstance(scores, bool):
        times_arg, scores_arg = data, scores
    elif "times" in kwargs:
        times_arg, scores_arg = kwargs.pop("times"), data
    else:
        raise ValueError("Direct bp.decoding.plot() requires (times, scores) or (scores, times=times).")

    import numpy as np

    from .compute import compute_paired_or_onesample_stats

    stat_test = kwargs.pop("stat_test", None)
    auto_sem = bool(kwargs.pop("auto_sem", False))
    alpha = float(kwargs.pop("alpha", 0.05))

    arr = np.asarray(scores_arg, dtype=float)
    t_arr = np.asarray(times_arg, dtype=float)
    is_subj_gen = arr.ndim == 3 and arr.shape[1:] == (t_arr.size, t_arr.size)
    is_gen = kind == "generalization" or (
        kind == "auto" and (is_subj_gen or (arr.ndim == 2 and arr.shape == (t_arr.size, t_arr.size)))
    )
    if is_gen:
        from ._render.decoding import plot_mvpa_generalization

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
        ax = plot_mvpa_generalization(times_arg, plot_scores, **kwargs)
        if is_subj_gen:
            prov_steps = [
                {
                    "step": "decoding_group_mean",
                    "status": "applied",
                    "params": {"n_subjects": int(arr.shape[0]), "kind": "generalization"},
                }
            ]
            if stat_res is not None:
                ax._brainplot_stats = stat_res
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
            ax.figure._brainplot_provenance = {"steps": prov_steps}
        return _bp._wrap_display(ax, kind="mvpa")

    from ._render.decoding import plot_mvpa_timecourse

    plot_scores = arr
    stat_res = None
    prov_steps: list[dict[str, Any]] = []
    if arr.ndim == 2 and arr.shape[1] == t_arr.size and (stat_test is not None or auto_sem):
        plot_scores = arr.mean(axis=0)
        prov_steps.append(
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
            prov_steps.append(
                {
                    "step": "decoding_stat_test",
                    "status": "applied",
                    "params": {"method": method_key, "chance": float(kwargs.get("chance", 0.5)), "alpha": alpha},
                }
            )

    ax = plot_mvpa_timecourse(times_arg, plot_scores, **kwargs)
    if stat_res is not None:
        ax._brainplot_stats = stat_res
    if prov_steps:
        ax.figure._brainplot_provenance = {"steps": prov_steps}
    return _bp._wrap_display(ax, kind="mvpa")


def timecourse(times: Any, scores: Any = None, *, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    """Convenience alias for ``bp.decoding.plot(..., kind='timecourse')``."""
    return plot(times, scores, kind="timecourse", show=show, **kwargs)


def generalization(times: Any, scores: Any = None, *, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    """Convenience alias for ``bp.decoding.plot(..., kind='generalization')``."""
    return plot(times, scores, kind="generalization", show=show, **kwargs)
