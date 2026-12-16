"""EEG microstate domain namespace (``brainplot.microstate`` / ``bp.microstate``).

Covers GFP envelopes, multi-channel butterfly plots, microstate state sequences
and transition matrices, back-fitting segmentation, and full declarative
microstate figures::

    import brainplot as bp

    disp = bp.microstate.plot(evoked, kind="gfp")
    disp = bp.microstate.plot(evoked, kind="butterfly", show_gfp=True)
    disp = bp.microstate.plot(state_labels, kind="occupancy")
    labels = bp.microstate.segment(data, templates, sfreq=160.0, min_ms=20.0, sensitive=False)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ._adapters import is_spec_input
from ._display import Display
from ._namespace import make_callable_namespace, validate_kind
from ._slide_helpers import STATE_COLOURS, UNASSIGNED_COLOUR, segment, state_colour
from .compute import (
    align_templates,
    backfit_microstates as backfit,
    compare_microstate_approaches as compare_approaches,
    fit_microstate_templates as fit_templates,
    preprocess_eeg,
)

__all__ = [
    "plot",
    "inspect",
    "segment",
    "state_colour",
    "STATE_COLOURS",
    "fit_templates",
    "align_templates",
    "backfit",
    "compare_approaches",
]

_MICROSTATE_KINDS = ("gfp", "butterfly", "sequence", "occupancy", "transitions", "ribbon", "states", "by-K")


def plot(
    data: Any,
    *,
    kind: str = "gfp",
    show: bool | int = True,
    **kwargs: Any,
) -> Display | list[Path]:
    """Plot microstate GFP, butterfly traces, state sequences, or declarative microstate specs.

    Parameters
    ----------
    data : mne.Evoked | mne.BaseEpochs | array-like | Sequence[str] | str | Path | dict
        MNE object, multichannel array, 1-D state label sequence, or declarative spec path/dict.
    kind : {'gfp', 'butterfly', 'sequence', 'occupancy', 'transitions', 'ribbon', 'states', 'by-K'}, default 'gfp'
        Plot type within the microstate domain:

        - ``'gfp'``: global field power curve(s).
        - ``'butterfly'``: overlaid all-channel traces with optional GFP envelope.
        - ``'sequence'`` / ``'ribbon'`` / ``'occupancy'`` / ``'transitions'``: state sequence plots.
        - ``'states'`` / ``'by-K'``: declarative microstate spec figures.
    show : bool | int, default True
        Display PNGs inline in notebooks (declarative spec mode).
    **kwargs
        Forwarded to the underlying renderer.

    Returns
    -------
    Display | list[Path]
        :class:`brainplot.Display` in direct in-process mode; ``list[Path]`` in spec mode.
    """
    import brainplot as _bp

    validate_kind(kind, _MICROSTATE_KINDS, "microstate")

    if kind in ("sequence", "occupancy", "transitions", "ribbon"):
        if is_spec_input(data):
            return _bp._plot("sequence", data, show)
        from ._render.modalities import plot_sequence

        seq_kind = "ribbon" if kind == "sequence" else kind
        ax = plot_sequence(data, kind=seq_kind, **kwargs)
        return _bp._wrap_display(ax, kind="sequence")

    if is_spec_input(data):
        return _bp._plot("microstate", data, show)

    if kind == "gfp":
        import numpy as np

        from ._render.microstate import fill_state, plot_gfp

        templates = kwargs.pop("templates", None)
        n_states = kwargs.pop("n_states", None)
        corr_threshold = kwargs.pop("corr_threshold", None)
        average_ref = bool(kwargs.pop("average_ref", False))
        min_ms = float(kwargs.pop("min_ms", 20.0))
        polarity_sensitive = bool(kwargs.pop("polarity_sensitive", False))
        sfreq_arg = kwargs.pop("sfreq", None)

        plot_data = preprocess_eeg(data, average_ref=True) if average_ref else data
        bf_res = None
        if templates is not None or n_states is not None:
            mod = (type(plot_data).__module__ or "").split(".", 1)[0]
            if mod == "mne" and hasattr(plot_data, "data") and hasattr(plot_data, "info"):
                eeg_arr = np.asarray(plot_data.data, dtype=float)
                sf = float(sfreq_arg if sfreq_arg is not None else plot_data.info["sfreq"])
                t_sec = np.asarray(plot_data.times, dtype=float)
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
                t_sec = (
                    np.asarray(t_arg, dtype=float)
                    if t_arg is not None
                    else np.arange(eeg_arr.shape[-1], dtype=float) / sf
                )
            if templates is None:
                templates = fit_templates(
                    eeg_arr,
                    int(n_states),
                    sfreq=sf,
                    polarity_sensitive=polarity_sensitive,
                )
            bf_res = backfit(
                eeg_arr,
                templates,
                sfreq=sf,
                min_ms=min_ms,
                polarity_sensitive=polarity_sensitive,
                corr_threshold=corr_threshold,
                average_ref=True,
            )
            labels_arr = np.array(
                [None if int(v) < 0 else f"S{int(v) + 1}" for v in bf_res["labels"]],
                dtype=object,
            )
            kwargs["labels"] = labels_arr

        ax = plot_gfp(plot_data, **kwargs)
        if bf_res is not None and np.any(bf_res["labels"] < 0):
            # Shade unassigned (-1) segments in subtle neutral gray
            unass_mask = bf_res["labels"] < 0
            gfp_uv = bf_res["gfp"] * (1e6 if (type(plot_data).__module__ or "").startswith("mne") else 1.0)
            fill_state(ax, t_sec, gfp_uv, unass_mask, color=UNASSIGNED_COLOUR, alpha=0.55, lw=0.0, zorder=1)
        if bf_res is not None:
            ax._brainplot_backfit = bf_res
        return _bp._wrap_display(ax, kind="microstate")
    if kind == "butterfly":
        from ._render.microstate import plot_butterfly

        ax = plot_butterfly(data, **kwargs)
        return _bp._wrap_display(ax, kind="microstate")

    raise ValueError(f"Direct microstate kind={kind!r} requires a declarative spec path or dict.")


def inspect(data_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Inspect a microstate/EEG data folder before running a spec."""
    import brainplot as _bp

    return _bp.inspect(data_dir)


def _legacy_call(
    spec_or_data: Any,
    show: bool | int = True,
    *,
    kind: str = "gfp",
    **kwargs: Any,
) -> Display | list[Path]:
    if is_spec_input(spec_or_data):
        import brainplot as _bp

        return _bp._plot("microstate", spec_or_data, show)
    if kind not in ("gfp", "butterfly"):
        raise ValueError("Direct microstate kind must be 'gfp' or 'butterfly'.")
    return plot(spec_or_data, kind=kind, show=show, **kwargs)


make_callable_namespace(
    __name__,
    _legacy_call,
    old_name="brainplot.microstate(...)",
    new_target="brainplot.microstate.plot(...)",
)
