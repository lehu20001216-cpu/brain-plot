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
from ._slide_helpers import STATE_COLOURS, segment, state_colour

__all__ = [
    "plot",
    "inspect",
    "segment",
    "state_colour",
    "STATE_COLOURS",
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
        from ._render.microstate import plot_gfp

        ax = plot_gfp(data, **kwargs)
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
