"""brainplot v5.0: single-track, publication-ready EEG/neuroscience plotting library.

Organized into 8 clean domain namespaces plus a polymorphic top-level
:func:`plot` dispatcher, universal :func:`load` / :func:`inspect` ingestion,
and composable :func:`mosaic` layouts, all sharing one house style:

* **Domain namespaces**: ``bp.erp``, ``bp.topo``, ``bp.tfr``, ``bp.microstate``,
  ``bp.decoding``, ``bp.stats``, ``bp.source``, ``bp.behavior``
* **Shared verbs**: ``bp.plot``, ``bp.load``, ``bp.inspect``, ``bp.mosaic``
* **Display & styling**: ``bp.Display``, ``bp.Style``, ``bp.theme``,
  ``bp.house_context``, ``bp.ppt_context``, ``bp.active_style_context``,
  ``bp.set_style``, ``bp.export_figure``

Example::

    import brainplot as bp

    disp = bp.plot(evoked, picks=["Cz", "Pz"])
    disp = bp.erp.joint(evoked)
    disp = bp.tfr.plot(spectrum, kind="psd", bands=True)
    disp = bp.topo.plot(evoked, times=[0.10, 0.25, 0.40], kind="row")
    disp.add_window(0.25, 0.40, label="P3").save("p3.png")
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._tokens import SELECTABLE_STYLE_PRESETS, VISUAL_TONES

if TYPE_CHECKING:
    from ._display import Display
    from ._readers.schema import AnalysisBundle
    from ._style import Style

__version__ = "5.0.0"

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "behavior",
        "compute",
        "decoding",
        "erp",
        "ica",
        "ingest",
        "look",
        "microstate",
        "mosaic",
        "plugins",
        "ppt",
        "source",
        "stats",
        "tfr",
        "topo",
    }
)

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "load": (".ingest", "load_analysis"),
    "Display": ("._display", "Display"),
    "Style": ("._style", "Style"),
    "_load_export_utils": ("._display", "_load_export_utils"),
    "AnalysisBundle": ("._readers.schema", "AnalysisBundle"),
    "active_style_context": ("._style", "active_style_context"),
    "panel_label": ("._style", "format_panel_label"),
    "house_context": ("._style", "house_context"),
    "ppt_context": ("._style", "ppt_context"),
    "set_style": ("._style", "set_style"),
    "theme": ("._style", "theme"),
    "COLOR_THEMES": ("._themes", "COLOR_THEMES"),
}


def _get_lazy(name: str) -> Any:
    val = globals().get(name)
    if val is None:
        val = __getattr__(name)
    return val


__all__ = [
    "__version__",
    # Domain namespaces
    "erp",
    "topo",
    "tfr",
    "microstate",
    "decoding",
    "stats",
    "source",
    "ica",
    "behavior",
    # The look of a published figure
    "look",
    # Universal ingestion & derived compute
    "ingest",
    "load",
    "inspect",
    "compute",
    "plugins",
    "ppt",
    "AnalysisBundle",
    # Shared verbs & layout
    "plot",
    "mosaic",
    # Display, errors, styling & utilities
    "Display",
    "Style",
    "BrainPlotError",
    "theme",
    "COLOR_THEMES",
    "house_context",
    "ppt_context",
    "active_style_context",
    "set_style",
    "panel_label",
    "SELECTABLE_STYLE_PRESETS",
    "VISUAL_TONES",
    "export_figure",
    "check_env",
]


class BrainPlotError(RuntimeError):
    """A brainplot input, rendering or environment error."""


def _wrap_display(ax_or_fig: Any, *, kind: str) -> Display:
    return _get_lazy("Display")._wrap_display(ax_or_fig, kind=kind)


def plot(data: Any, *args: Any, kind: str | None = None, **kwargs: Any) -> Display:
    """Polymorphic top-level entrypoint that auto-dispatches by input type and shape.

    Automatically routes MNE objects, ``AnalysisBundle``, DataFrames, condition
    mappings, and NumPy arrays to the appropriate domain namespace:

    - ``AnalysisBundle`` -> :func:`brainplot.ingest.plot_loaded`.
    - ``mne.Evoked`` -> :func:`brainplot.erp.joint` (when ``kind in ('joint', 'combo')``),
      :func:`brainplot.topo.plot` (when ``time``/``times`` is given), or
      :func:`brainplot.erp.plot` (default).
    - ``mne.BaseEpochs`` -> :func:`brainplot.erp.plot` (``kind='image'`` if
      ``sort_by``/``sigma``/``kind='image'`` is given, else ``kind='waveform'``).
    - ``mne.time_frequency.AverageTFR`` / ``EpochsTFR`` -> :func:`brainplot.tfr.plot`.
    - ``mne.time_frequency.Spectrum`` / ``EpochsSpectrum`` -> :func:`brainplot.tfr.plot`
      with ``kind='psd'``.
    - ``mne.SourceEstimate`` -> :func:`brainplot.source.plot`.
    - NIfTI image (``get_fdata`` + ``affine``) -> :func:`brainplot.source.plot`
      with ``kind='neuro_map'``.
    - ``pandas.DataFrame`` -> :func:`brainplot.behavior.plot` (or :func:`brainplot.stats.plot`
      when ``kind`` is a stats variant).
    - ``dict`` of MNE objects / arrays -> :func:`brainplot.erp.plot`.
    - NumPy arrays -> inferred from keyword arguments (``freqs``, ``info``, ``channels``,
      ``times``, ``chance``, ``labels``) and dimensionality.

    Parameters
    ----------
    data : Any
        MNE object, ``AnalysisBundle``, NumPy array, ``pandas.DataFrame``, or mapping.
    *args
        Optional extra positional arguments (e.g. ``scores`` for decoding, ``psd``
        for PSD, or ``info``/``time`` for topomaps).
    kind : str | None, optional
        Optional explicit plot kind override forwarded to the target domain.
    **kwargs
        Forwarded to the selected domain's ``plot()`` function.

    Returns
    -------
    Display
        :class:`brainplot.Display` handle wrapping the rendered Matplotlib figure.
    """
    mpl_mod = sys.modules.get("matplotlib")
    prev_backend = mpl_mod.get_backend() if mpl_mod is not None else None
    try:
        return _plot_dispatch_impl(data, *args, kind=kind, **kwargs)
    finally:
        if prev_backend is not None:
            cur_mpl = sys.modules.get("matplotlib")
            if cur_mpl is not None and cur_mpl.get_backend().lower() != prev_backend.lower():
                cur_mpl.use(prev_backend, force=True)


def _plot_dispatch_impl(data: Any, *args: Any, kind: str | None = None, **kwargs: Any) -> Display:
    if type(data).__name__ == "AnalysisBundle" and isinstance(data, _get_lazy("AnalysisBundle")):
        return _get_lazy("ingest").plot_loaded(data, kind=kind, **kwargs)

    if isinstance(data, (str, os.PathLike)):
        raise TypeError(
            f"brainplot.plot() expects an in-memory scientific object (not path {data!r}); "
            "load files first with bp.load(path) and pass the returned AnalysisBundle to bp.plot()."
        )

    mod = (type(data).__module__ or "").split(".", 1)[0]
    cls_name = type(data).__name__

    # 1. NIfTI / neuroimaging volume
    if hasattr(data, "get_fdata") and hasattr(data, "affine"):
        if kind is None:
            from importlib.util import find_spec

            default_kind = "ortho" if find_spec("nilearn") is not None else "neuro_map"
        else:
            default_kind = kind
        return _get_lazy("source").plot(data, kind=default_kind, **kwargs)

    # 2. MNE objects
    if mod == "mne":
        # ICA
        if cls_name == "ICA" or (hasattr(data, "get_components") and hasattr(data, "unmixing_matrix_")):
            return _get_lazy("ica").plot(data, kind=kind or "auto", **kwargs)
        # Spectrum / EpochsSpectrum
        if hasattr(data, "freqs") and hasattr(data, "get_data") and not hasattr(data, "times"):
            return _get_lazy("tfr").plot(data, kind=kind or "psd", **kwargs)
        # AverageTFR / EpochsTFR
        if hasattr(data, "freqs") and hasattr(data, "times") and hasattr(data, "data"):
            return _get_lazy("tfr").plot(data, kind=kind or "power", **kwargs)
        # SourceEstimate
        if hasattr(data, "vertices") and hasattr(data, "times") and hasattr(data, "data"):
            return _get_lazy("source").plot(data, kind=kind or "envelope", **kwargs)
        # Evoked
        if "Evoked" in cls_name:
            if kind in ("joint", "combo"):
                return _get_lazy("erp").plot(data, kind=kind, **kwargs)
            if kind in ("gfp", "butterfly"):
                return _get_lazy("microstate").plot(data, kind=kind, **kwargs)
            if kind in ("single", "row", "uncertainty") or "time" in kwargs or "times" in kwargs or args:
                return _get_lazy("topo").plot(data, *args, kind=kind or "auto", **kwargs)
            return _get_lazy("erp").plot(data, kind=kind or "waveform", **kwargs)
        # Epochs
        if "Epochs" in cls_name:
            if kind in ("gfp", "butterfly"):
                return _get_lazy("microstate").plot(data, kind=kind, **kwargs)
            if kind == "image" or "sort_by" in kwargs or "sigma" in kwargs or "overlay_times" in kwargs:
                return _get_lazy("erp").plot(data, kind="image", **kwargs)
            return _get_lazy("erp").plot(data, kind=kind or "waveform", **kwargs)

    # 3. pandas DataFrame / Series
    if mod == "pandas":
        if cls_name == "Series":
            import numpy as np

            arr = np.asarray(data)
            if arr.dtype.kind in ("U", "S", "O"):
                return _get_lazy("microstate").plot(data, kind=kind or "sequence", **kwargs)
            return _get_lazy("behavior").plot(data, kind=kind or "distribution", **kwargs)
        if kind in ("paired", "scatter", "forest", "cluster", "conn"):
            return _get_lazy("stats").plot(data, kind=kind, **kwargs)
        return _get_lazy("behavior").plot(data, kind=kind or "raincloud", **kwargs)

    # 4. Condition / columnar Mapping
    if isinstance(data, Mapping):
        if "x" in kwargs or "y" in kwargs or "value" in kwargs or "hue" in kwargs:
            if kind in ("paired", "scatter", "forest"):
                return _get_lazy("stats").plot(data, kind=kind, **kwargs)
            return _get_lazy("behavior").plot(data, kind=kind or "raincloud", **kwargs)
        if kind in ("gfp", "butterfly"):
            return _get_lazy("microstate").plot(data, kind=kind, **kwargs)
        return _get_lazy("erp").plot(data, kind=kind or "waveform", **kwargs)

    # 5. NumPy arrays & Python sequences
    import numpy as np

    if args:
        second = args[0]
        if kind in ("psd", "psd_topomap"):
            return _get_lazy("tfr").plot(data, second, kind=kind, **kwargs)
        if kind in ("timecourse", "generalization"):
            return _get_lazy("decoding").plot(data, second, kind=kind, **kwargs)
        if hasattr(second, "ch_names"):  # mne.Info
            return _get_lazy("topo").plot(data, second, kind=kind or "auto", **kwargs)
        if "chance" in kwargs or "metric" in kwargs:
            return _get_lazy("decoding").plot(data, second, kind=kind or "auto", **kwargs)
        if "bands" in kwargs or "fmin" in kwargs or "fmax" in kwargs:
            return _get_lazy("tfr").plot(data, second, kind="psd", **kwargs)
        arr2 = np.asarray(second)
        arr1 = np.asarray(data)
        if arr1.ndim == 1 and arr2.ndim == 2 and arr2.shape == (arr1.size, arr1.size):
            return _get_lazy("decoding").plot(data, second, kind=kind or "generalization", **kwargs)
        return _get_lazy("decoding").plot(data, second, kind=kind or "auto", **kwargs)

    arr = np.asarray(data)
    if (
        arr.ndim == 1
        and arr.size > 0
        and (
            arr.dtype.kind in ("U", "S")
            or (
                arr.dtype.kind == "O"
                and all(v is None or isinstance(v, (str, bytes)) for v in arr)
                and any(isinstance(v, (str, bytes)) for v in arr)
            )
        )
    ):
        return _get_lazy("microstate").plot(data, kind=kind or "sequence", **kwargs)
    if arr.dtype.kind == "O":
        raise TypeError(
            f"Unsupported data type {type(data).__name__!r} for brainplot.plot(). "
            "Expected an MNE object, AnalysisBundle, DataFrame, Mapping, numeric array, or 1-D state sequence."
        )

    if kind is not None:
        if kind in ("joint", "topo_grid") and "freqs" in kwargs:
            return _get_lazy("tfr").plot(data, kind=kind, **kwargs)
        if kind in ("waveform", "image", "topo_grid", "joint", "combo"):
            return _get_lazy("erp").plot(data, kind=kind, **kwargs)
        if kind in ("power", "itc", "psd", "psd_topomap"):
            return _get_lazy("tfr").plot(data, kind=kind, **kwargs)
        if kind in ("single", "row", "uncertainty", "template"):
            return _get_lazy("topo").plot(data, kind=kind, **kwargs)
        if kind in ("gfp", "butterfly", "sequence", "occupancy", "transitions", "ribbon"):
            return _get_lazy("microstate").plot(data, kind=kind, **kwargs)
        if kind in ("timecourse", "generalization"):
            return _get_lazy("decoding").plot(data, kind=kind, **kwargs)
        if kind in ("cluster", "cluster_topomap", "paired", "scatter", "forest", "conn", "matrix", "circle"):
            return _get_lazy("stats").plot(data, kind=kind, **kwargs)
        if kind in ("envelope", "traces", "neuro_map", "slice", "ortho", "glass_brain", "3d", "cortical"):
            return _get_lazy("source").plot(data, kind=kind, **kwargs)
        if kind in ("raincloud", "box", "violin", "bar", "distribution", "ecdf", "hist", "qq", "grammar"):
            return _get_lazy("behavior").plot(data, kind=kind, **kwargs)
        raise ValueError(f"Unsupported kind={kind!r} in brainplot.plot().")

    # Infer from keyword arguments and array dimensionality
    if "freqs" in kwargs:
        if arr.ndim == 2 and "times" in kwargs:
            return _get_lazy("tfr").plot(data, kind="power", **kwargs)
        return _get_lazy("tfr").plot(data, kind="psd", **kwargs)
    if "info" in kwargs or "uncertainty" in kwargs:
        return _get_lazy("topo").plot(data, kind="auto", **kwargs)
    if "channels" in kwargs:
        return _get_lazy("stats").plot(data, kind="cluster", **kwargs)
    if "chance" in kwargs or "metric" in kwargs:
        return _get_lazy("decoding").plot(data, kind="auto", **kwargs)
    if arr.ndim == 3:
        return _get_lazy("source").plot(data, kind="neuro_map", **kwargs)
    if arr.ndim == 2 and arr.shape[0] == arr.shape[1] and "times" not in kwargs and "unit" not in kwargs:
        return _get_lazy("stats").plot(data, kind="conn", **kwargs)
    if "times" in kwargs:
        if arr.ndim == 2 and arr.shape[0] == arr.shape[1] and "unit" not in kwargs:
            return _get_lazy("decoding").plot(data, kind="generalization", **kwargs)
        return _get_lazy("erp").plot(data, kind="waveform", **kwargs)
    if "ci" in kwargs:
        return _get_lazy("stats").plot(data, kind="forest", **kwargs)

    raise ValueError(
        f"Cannot automatically infer plot domain for {type(data).__name__} with shape {arr.shape}. "
        "Specify kind=... or call a domain namespace directly (e.g. bp.erp.plot, bp.tfr.plot, bp.topo.plot)."
    )


def inspect(data_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Inspect a data file or folder via the universal ingestion entry point.

    Supports MNE (``-ave.fif``, ``-epo.fif``, ``-tfr.h5``, ``-psd.h5``, ``.vhdr``,
    ``.edf``, ``.bdf``, ``.stc``), BIDS-EEG directories, Cartool, FieldTrip,
    EEGLAB, BESA, tabular CSV/TSV/Excel, and NPZ files.

    Parameters
    ----------
    data_path : str | os.PathLike
        Path to a data file or directory.

    Returns
    -------
    dict[str, Any]
        Structured inspection report dictionary.
    """
    from ._inspect import inspect_path

    return inspect_path(Path(data_path)).to_dict()


def export_figure(
    fig: Any,
    out_stem: str | os.PathLike[str],
    *,
    formats: list[str] | tuple[str, ...] = ("png", "svg"),
    style: str | None = None,
    dpi: int = 600,
    savefig_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export a Matplotlib figure to publication formats (PNG, SVG, PDF, EPS, LZW TIFF).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Rendered Matplotlib figure.
    out_stem : str | Path
        Output path without extension (suffixes are appended per format).
    formats : sequence of str, default ('png', 'svg')
        Target formats from ``('png', 'svg', 'pdf', 'eps', 'tiff')``.
    style : str | None, optional
        Optional house-style preset name.
    dpi : int, default 600
        Resolution for raster outputs.
    savefig_kwargs : dict | None, optional
        Extra keyword arguments forwarded to ``Figure.savefig``.

    Returns
    -------
    dict[str, Any]
        Export manifest with ``'outputs'`` mapping format names to written ``Path`` objects.
    """
    utils = _get_lazy("_load_export_utils")()
    return utils.export_figure(
        fig,
        Path(out_stem),
        formats=list(formats),
        style=style,
        dpi=dpi,
        savefig_kwargs=savefig_kwargs,
    )


def check_env() -> None:
    """Print Python and package versions, registered fonts, and missing optional requirements."""
    from ._check_env import main as run_check_env

    if run_check_env():
        raise BrainPlotError("environment check failed; see the messages above")


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = import_module(f".{name}", package=__name__)
        globals()[name] = mod
        return mod
    if name in _LAZY_ATTRS:
        mod_rel, attr = _LAZY_ATTRS[name]
        val = getattr(import_module(mod_rel, package=__name__), attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
