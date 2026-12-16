"""ERP domain namespace (``brainplot.erp`` / ``bp.erp``).

Provides waveform plotting, single-trial ERP images, exploratory overviews,
candidate window discovery, and dataset inspection under a single domain API::

    import brainplot as bp

    disp = bp.erp.plot(evoked, picks=["Cz", "Pz"])
    disp = bp.erp.plot(epochs, kind="image", picks=["Pz"])
    pngs = bp.erp.explore("explore.json")
    windows = bp.erp.find_windows("spec.json")
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ._adapters import is_spec_input
from ._display import Display
from ._namespace import make_callable_namespace, validate_kind

__all__ = ["plot", "waveform", "image", "explore", "find_windows", "inspect"]

_ERP_KINDS = ("waveform", "image", "explore", "combo")


def plot(
    data: Any,
    *,
    kind: str = "waveform",
    show: bool | int = True,
    **kwargs: Any,
) -> Display | list[Path]:
    """Plot ERP waveforms, single-trial ERP images, or declarative ERP specs.

    Parameters
    ----------
    data : mne.Evoked | mne.BaseEpochs | Mapping | array-like | str | Path | dict
        - **Direct in-process mode**: ``mne.Evoked``, ``mne.BaseEpochs``, condition
          mapping, or NumPy array. Returns a :class:`brainplot.Display`.
        - **Declarative publication mode**: JSON spec path or spec ``dict``.
          Returns a ``list[Path]`` of rendered PNG files.
    kind : {'waveform', 'image', 'explore', 'combo'}, default 'waveform'
        Plot type within the ERP domain:

        - ``'waveform'``: grand-average / condition ERP waveforms.
        - ``'image'``: single-trial ERP image (trials × time heatmap).
        - ``'explore'``: exploratory channel overview (declarative spec mode).
        - ``'combo'``: declarative ERP + topography combo spec (in direct mode,
          renders a waveform and attaches topomap metadata when ``times`` is omitted).
    show : bool | int, default True
        In declarative spec mode, display PNGs inline in Jupyter (an ``int`` sets width in px).
    **kwargs
        Forwarded to the underlying renderer (e.g. ``picks``, ``times``, ``unit``,
        ``band``, ``windows``, ``polarity``, ``sort_by``, ``sigma``, ``ax``, ``style``).

    Returns
    -------
    Display | list[Path]
        :class:`brainplot.Display` in direct in-process mode; ``list[Path]`` in spec mode.
    """
    import brainplot as _bp

    validate_kind(kind, _ERP_KINDS, "erp")

    if kind == "explore":
        if not is_spec_input(data):
            raise ValueError("bp.erp.plot(..., kind='explore') expects a declarative spec path or dict.")
        return _bp._plot("erp_explore", data, show)

    if kind == "image":
        if is_spec_input(data):
            return _bp._plot("erp_image", data, show)
        from ._render.modalities import plot_erp_image

        ax = plot_erp_image(data, **kwargs)
        return _bp._wrap_display(ax, kind="erp_image")

    if is_spec_input(data):
        return _bp._plot("erp", data, show)

    from ._render.waveform import plot_erp_waveform

    ax = plot_erp_waveform(data, **kwargs)
    return _bp._wrap_display(ax, kind="erp")


def waveform(data: Any, *, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    """Convenience alias for ``bp.erp.plot(data, kind='waveform', ...)``."""
    return plot(data, kind="waveform", show=show, **kwargs)


def image(data: Any, *, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    """Convenience alias for ``bp.erp.plot(data, kind='image', ...)``."""
    return plot(data, kind="image", show=show, **kwargs)


def explore(spec: str | os.PathLike[str] | dict[str, Any], show: bool | int = True) -> list[Path]:
    """Render an exploratory 3 × 3 waveform grid and condition × component map overview.

    Parameters
    ----------
    spec : str | Path | dict
        Path to an ERP spec JSON or spec dictionary.
    show : bool | int, default True
        Display rendered PNGs inline in notebooks.

    Returns
    -------
    list[Path]
        Paths to the rendered PNG files.
    """
    import brainplot as _bp

    return _bp._plot("erp_explore", spec, show)


def find_windows(spec: str | os.PathLike[str] | dict[str, Any]) -> list[dict[str, Any]]:
    """Suggest heuristic candidate ERP component windows (``erp_plot.py windows``).

    Parameters
    ----------
    spec : str | Path | dict
        Path to an ERP spec JSON or spec dictionary.

    Returns
    -------
    list[dict[str, Any]]
        Candidate component windows as dictionaries (suggestions only).
    """
    import brainplot as _bp

    return _bp._run_erp_windows(spec)


def inspect(data_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Inspect an EEG data folder before writing a spec (``erp_plot.py inspect``).

    Parameters
    ----------
    data_dir : str | os.PathLike
        Directory containing subject ``*-epo.fif``, ``*-ave.fif``, or ``*.set`` files.

    Returns
    -------
    dict[str, Any]
        Summary of groups, subject counts, conditions, channels, montage, and sampling rate.
    """
    import brainplot as _bp

    return _bp.inspect(data_dir)


def _legacy_call(spec_or_data: Any, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    return plot(spec_or_data, kind="waveform", show=show, **kwargs)


make_callable_namespace(__name__, _legacy_call, old_name="brainplot.erp(...)", new_target="brainplot.erp.plot(...)")
