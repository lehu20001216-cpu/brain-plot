"""EEG microstate domain namespace (``brainplot.microstate`` / ``bp.microstate``).

Covers GFP envelopes, multi-channel butterfly plots, microstate state sequences,
occupancy/transition summaries, and back-fitting segmentation::

    import brainplot as bp

    disp = bp.microstate.plot(evoked, kind="gfp")
    disp = bp.microstate.plot(evoked, kind="butterfly", show_gfp=True)
    disp = bp.microstate.plot(state_labels, kind="occupancy")
    labels = bp.microstate.segment(data, templates, sfreq=160.0, min_ms=20.0, sensitive=False)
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
from ._slide_helpers import STATE_COLOURS, segment, state_colour
from .compute import (
    align_templates,
    backfit_microstates as backfit,
    compare_microstate_approaches as compare_approaches,
    ensure_average_ref,
)

__all__ = [
    "plot",
    "gfp",
    "butterfly",
    "segment",
    "state_colour",
    "STATE_COLOURS",
    "align_templates",
    "backfit",
    "compare_approaches",
]

_MICROSTATE_KINDS = ("gfp", "butterfly", "sequence", "occupancy", "transitions", "ribbon")


def plot(
    data: Any,
    *,
    kind: str = "gfp",
    ax: Any = None,
    subfig: Any = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Plot microstate GFP, butterfly traces, or state sequences.

    Parameters
    ----------
    data : mne.Evoked | mne.BaseEpochs | np.ndarray | Sequence[str]
        MNE object, multichannel array, or 1-D state label sequence.
    kind : {'gfp', 'butterfly', 'sequence', 'occupancy', 'transitions', 'ribbon'}, default 'gfp'
        Plot type within the microstate domain.
    ax, subfig : matplotlib Axes / SubFigure, optional
        Optional target containers for composition inside ``bp.mosaic``.
    style : str | Style | None, optional
        Optional style preset override.
    **kwargs
        Forwarded to the underlying renderer plus post-plot options.

    Returns
    -------
    Display
        :class:`brainplot.Display` handle wrapping the rendered figure.
    """
    validate_kind(kind, _MICROSTATE_KINDS, "microstate")

    if ax is not None:
        kwargs["ax"] = ax
    if subfig is not None:
        kwargs["subfig"] = subfig
    if style is not None:
        kwargs["style"] = style

    post_opts = collect_post_plot_options(kwargs)
    style_ov = extract_style_overrides(kwargs)

    with scoped_style(style_ov) as active:
        prepare_axes_and_cax(kwargs, with_cax=False)

        if kind in ("sequence", "occupancy", "transitions", "ribbon"):
            from ._render.modalities import plot_sequence

            seq_kind = "ribbon" if kind == "sequence" else kind
            ax_seq = plot_sequence(data, kind=seq_kind, **kwargs)
            disp = Display(root_figure(ax_seq), ax_seq, kind="sequence")
            return apply_post_plot_options(disp, post_opts, active=active)

        if kind == "gfp":
            import numpy as np

            from ._render.microstate import plot_gfp

            templates = kwargs.pop("templates", None)
            n_states = kwargs.pop("n_states", None)
            average_ref = bool(kwargs.pop("average_ref", False))
            force_ref = bool(kwargs.pop("force_ref", False))
            min_ms = float(kwargs.pop("min_ms", 20.0))
            smooth_window = int(kwargs.pop("smooth_window", 3))
            smooth_lambda = float(kwargs.pop("smooth_lambda", 5.0))
            polarity_sensitive = bool(kwargs.pop("polarity_sensitive", False))
            sfreq_arg = kwargs.pop("sfreq", None)

            prov_steps: list[dict[str, Any]] = []
            if average_ref:
                plot_data, ref_prov = ensure_average_ref(data, force=force_ref, return_provenance=True)
                prov_steps.extend(ref_prov["steps"])
            else:
                plot_data = data

            bf_res = None
            if templates is not None or n_states is not None:
                if templates is None:
                    raise ValueError(
                        "brainplot does not fit microstate templates from scratch; "
                        "pass pre-fitted templates= from Cartool, EEGLAB, or MNE/Pycrostates."
                    )
                mod = (type(plot_data).__module__ or "").split(".", 1)[0]
                if mod == "mne" and hasattr(plot_data, "data") and hasattr(plot_data, "info"):
                    eeg_arr = np.asarray(plot_data.data, dtype=float)
                    sf = float(sfreq_arg if sfreq_arg is not None else plot_data.info["sfreq"])
                else:
                    eeg_arr = np.asarray(plot_data, dtype=float)
                    t_arg = kwargs.get("times")
                    if sfreq_arg is not None:
                        sf = float(sfreq_arg)
                    elif t_arg is not None and len(t_arg) >= 2:
                        t_sec = np.asarray(t_arg, dtype=float)
                        sf = 1.0 / max(float(np.median(np.diff(t_sec))), 1e-6)
                    else:
                        sf = 160.0
                bf_res = backfit(
                    eeg_arr,
                    templates,
                    sfreq=sf,
                    min_ms=min_ms,
                    polarity_sensitive=polarity_sensitive,
                    smooth_window=smooth_window,
                    smooth_lambda=smooth_lambda,
                    average_ref=True,
                    force_ref=force_ref,
                )
                prov_steps.extend(bf_res["provenance"]["steps"])
                labels_arr = np.array(
                    ["Unassigned" if int(v) < 0 else f"S{int(v) + 1}" for v in bf_res["labels"]],
                    dtype=object,
                )
                kwargs["labels"] = labels_arr

            ax_gfp = plot_gfp(plot_data, **kwargs)
            if bf_res is not None:
                ax_gfp._brainplot_backfit = bf_res
            rfig = root_figure(ax_gfp)
            if prov_steps:
                rfig._brainplot_provenance = {"steps": prov_steps}
            disp = Display(rfig, ax_gfp, kind="microstate")
            return apply_post_plot_options(disp, post_opts, active=active)

        # kind == "butterfly"
        from ._render.microstate import plot_butterfly

        ax_bf = plot_butterfly(data, **kwargs)
        disp = Display(root_figure(ax_bf), ax_bf, kind="microstate")
        return apply_post_plot_options(disp, post_opts, active=active)


def gfp(data: Any, **kwargs: Any) -> Display:
    """Convenience wrapper for ``bp.microstate.plot(data, kind='gfp', ...)``."""
    return plot(data, kind="gfp", **kwargs)


def butterfly(data: Any, **kwargs: Any) -> Display:
    """Convenience wrapper for ``bp.microstate.plot(data, kind='butterfly', ...)``."""
    return plot(data, kind="butterfly", **kwargs)
