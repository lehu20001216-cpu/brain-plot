"""brainplot: publication-ready EEG/neuroscience plotting library.

Supports two seamless workflows with one house style:

1. **Direct in-process MNE-style Python API** — pass ``mne.Evoked``, ``mne.Epochs``,
   ``mne.time_frequency.AverageTFR``, ``mne.time_frequency.Spectrum``, ``numpy.ndarray``,
   ``pandas.DataFrame``, or a condition dict to render in-process and receive a
   lightweight :class:`Display` handle (no subprocess overhead)::

       import brainplot as bp

       disp = bp.erp(evoked, picks=["Cz", "Pz"])
       disp.add_window(0.25, 0.40, label="P3").caption("Grand-average P3").save("p3.png")

2. **Declarative publication spec mode** — pass a JSON spec path or spec ``dict`` to
   run the full isolated publication pipeline (QA, provenance, multi-format export)::

       pngs = bp.erp("specs/p3_combo.json")

Axes-level primitives (``bp.plot_*``) accept ``ax=`` for custom multi-panel Matplotlib
layouts without mutating global ``matplotlib.rcParams``.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
from functools import wraps
from pathlib import Path
from typing import Any, Union

from ._adapters import extract_spectrum, is_spec_input
from ._display import Display
from ._style import active_style_context, house_context, set_style, theme

__version__ = "4.0.0"

__all__ = [
    "BrainPlotError",
    "Display",
    "erp",
    "erp_explore",
    "erp_windows",
    "inspect",
    "microstate",
    "tfr",
    "cluster",
    "source",
    "behavior",
    "erp_image",
    "conn",
    "distribution",
    "grammar",
    "neuro_map",
    "sequence",
    "stats",
    "psd",
    "mvpa",
    "compose",
    "check_env",
    "scripts_dir",
    "set_style",
    "theme",
    "house_context",
    "plot_erp_waveform",
    "plot_topomap",
    "plot_topomap_row",
    "plot_butterfly",
    "plot_gfp",
    "plot_tfr",
    "plot_cluster_raster",
    "plot_psd",
    "plot_psd_topomap",
    "plot_mvpa_timecourse",
    "plot_mvpa_generalization",
    "plot_erp_image",
    "plot_behavior",
    "plot_conn",
    "plot_distribution",
    "plot_sequence",
    "plot_stats",
    "plot_grammar",
    "plot_source",
    "plot_neuro_map",
    "STATE_COLOURS",
    "TOPO",
    "common_sphere",
    "topomap",
    "segment",
    "state_colour",
    "to_info_order",
    "shared_vmax",
]

_SLIDE_EXPORTS = {
    "STATE_COLOURS",
    "TOPO",
    "common_sphere",
    "topomap",
    "segment",
    "state_colour",
    "to_info_order",
    "shared_vmax",
}

_RENDER_EXPORTS = {
    "plot_erp_waveform": "waveform",
    "plot_topomap": "topomap",
    "plot_topomap_row": "topomap",
    "plot_butterfly": "microstate",
    "plot_gfp": "microstate",
    "plot_tfr": "spectral",
    "plot_cluster_raster": "spectral",
    "plot_psd": "spectral",
    "plot_psd_topomap": "spectral",
    "plot_mvpa_timecourse": "decoding",
    "plot_mvpa_generalization": "decoding",
    "plot_erp_image": "modalities",
    "plot_behavior": "modalities",
    "plot_conn": "modalities",
    "plot_distribution": "modalities",
    "plot_sequence": "modalities",
    "plot_stats": "modalities",
    "plot_grammar": "modalities",
    "plot_source": "modalities",
    "plot_neuro_map": "modalities",
}


def __getattr__(name: str) -> Any:
    module_name = _RENDER_EXPORTS.get(name)
    if name in _SLIDE_EXPORTS:
        from . import _slide_helpers

        value = getattr(_slide_helpers, name)
        globals()[name] = value
        return value
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(f"._render.{module_name}", package=__name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


Spec = Union[str, os.PathLike, dict]
Show = Union[bool, int]

#: Display width (pixels) of figures shown inline in notebooks; the files on disk keep their full 600 dpi.
SHOW_WIDTH = 800


class BrainPlotError(RuntimeError):
    """A brainplot input, rendering or environment error."""


# ---------- locating and importing the scripts ----------
def scripts_dir() -> Path:
    """Return the folder holding the brain-plot CLI scripts (``brain-plot/`` in the repository).

    Returns
    -------
    Path
        Absolute path to the directory containing ``erp_plot.py`` and companion scripts.
    """
    try:
        spec = importlib.util.find_spec("brainplot._scripts")
    except ImportError:
        spec = None
    if spec is not None and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            if (Path(loc) / "erp_plot.py").exists():
                return Path(loc)
    here = Path(__file__).resolve().parent.parent / "brain-plot"  # running from a checkout without install
    if (here / "erp_plot.py").exists():
        return here
    raise BrainPlotError("cannot find the brain-plot scripts (erp_plot.py); reinstall with `pip install -e .`")


def _public(func):
    """Normalize routine errors in declarative spec calls without intercepting KeyboardInterrupt."""

    @wraps(func)
    def checked(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except BrainPlotError:
            raise
        except Exception as exc:
            raise BrainPlotError(f"{type(exc).__name__}: {exc}") from exc

    return checked


def _encode(obj: Any) -> str:
    if isinstance(obj, os.PathLike):
        return os.fsdecode(obj)
    raise TypeError(f"expected a JSON-compatible spec, got {type(obj).__name__}")


def _worker(operation: str, spec: Any = None, **options: Any) -> Any:
    if spec is not None and not isinstance(spec, (dict, str, os.PathLike)):
        raise BrainPlotError("spec must be a JSON path or a dict")
    request = {
        "operation": operation,
        "spec": spec,
        "options": options,
        "style_context": active_style_context(),
    }
    with tempfile.TemporaryDirectory(prefix="brainplot-") as directory:
        root = Path(directory)
        if operation == "source":
            for key, writer, suffix in (
                ("src", "write_source_spaces", "-src.fif"),
                ("bem", "write_bem_solution", "-bem-sol.fif"),
                ("fwd", "write_forward_solution", "-fwd.fif"),
            ):
                obj = options.get(key)
                if obj is None or isinstance(obj, (str, os.PathLike)):
                    continue
                import mne

                if key == "fwd":
                    from mne.io.constants import FIFF

                    original = obj.get("_orig_source_ori")
                    if original != obj.get("source_ori") or (
                        original == FIFF.FIFFV_MNE_FREE_ORI and obj.get("surf_ori")
                    ):
                        raise BrainPlotError(
                            "converted forward solutions cannot be transferred losslessly; "
                            "pass the original forward solution or its FIF path"
                        )
                path = root / ("custom" + suffix)
                getattr(mne, writer)(path, obj, overwrite=True, verbose="error")
                request.setdefault("source_files", {})[key] = str(path)
                del options[key]
        payload = json.dumps(request, ensure_ascii=False, default=_encode, allow_nan=False)
        response = root / "result.json"
        worker = Path(__file__).with_name("_worker.py").resolve()
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", str(worker), str(scripts_dir()), str(response)],
            input=payload,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.stdout:
            print(proc.stdout, end="")
        if proc.returncode or not response.is_file():
            detail = proc.stderr.strip().splitlines()
            raise BrainPlotError(
                f"{operation} worker stopped (exit {proc.returncode})" + (f": {detail[-1]}" if detail else "")
            )
        result = json.loads(response.read_text(encoding="utf-8"))
        if "error" in result:
            raise BrainPlotError(result["error"])
        if proc.stderr:
            print(proc.stderr, end="", file=sys.stderr)
        return result["result"]


def _show(pngs: list[Path], show: Show) -> None:
    """Display PNGs inline when running under IPython/Jupyter; no-op in plain scripts."""
    if not show or not pngs:
        return
    try:
        from IPython import get_ipython
        from IPython.display import Image, display
    except ImportError:
        return
    if get_ipython() is None:
        return
    from PIL import Image as PILImage  # pillow ships with matplotlib

    width = SHOW_WIDTH if show is True else int(show)
    for p in pngs:
        with PILImage.open(p) as im:
            if im.width > 2 * width:
                im = im.resize((2 * width, round(im.height * 2 * width / im.width)), PILImage.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
        display(Image(data=buf.getvalue(), format="png", width=width))


@_public
def _plot(operation: str, spec: Spec, show: Show, **options: Any) -> list[Path]:
    if not isinstance(show, (bool, int)) or (type(show) is int and show <= 0):
        raise ValueError("show must be a bool or a positive integer width")
    if spec is None:
        raise ValueError("spec must be a JSON path or a dict")
    pngs = [Path(p) for p in _worker(operation, spec, **options)]
    _show(pngs, show)
    return pngs


def _wrap_display(ax_or_fig: Any, *, kind: str) -> Display:
    from matplotlib.figure import Figure

    if isinstance(ax_or_fig, Figure):
        return Display(ax_or_fig, list(ax_or_fig.axes), kind=kind)
    return Display(ax_or_fig.figure, ax_or_fig, kind=kind)


# ---------- public API (polymorphic MNE-style direct + declarative spec) ----------
def erp(spec_or_data: Any, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    """Plot ERP waveforms (polymorphic direct MNE/array API and declarative spec pipeline).

    Parameters
    ----------
    spec_or_data : mne.Evoked | mne.BaseEpochs | Mapping | array-like | str | Path | dict
        - **Direct in-process mode**: Pass an ``mne.Evoked``, ``mne.BaseEpochs``,
          ``dict[str, Evoked | list[Evoked]]``, or NumPy array to render in-process
          via :func:`plot_erp_waveform` and return a :class:`Display`.
        - **Declarative publication mode**: Pass a JSON spec path or spec ``dict``
          to run ``erp_plot.py plot`` in an isolated subprocess and return PNG paths.
    show : bool | int, default True
        In declarative mode, display PNGs inline in Jupyter (an ``int`` sets width in px).
    **kwargs
        Forwarded to :func:`plot_erp_waveform` in direct mode (e.g. ``picks``, ``times``,
        ``unit``, ``band``, ``windows``, ``polarity``, ``ax``, ``style``).

    Returns
    -------
    Display | list[Path]
        :class:`Display` in direct in-process mode; ``list[Path]`` of PNGs in spec mode.

    Examples
    --------
    >>> import numpy as np
    >>> import brainplot as bp
    >>> t = np.linspace(-0.2, 0.6, 81)
    >>> disp = bp.erp(np.sin(2 * np.pi * 2 * t), times=t, unit="uV")
    """
    if is_spec_input(spec_or_data):
        return _plot("erp", spec_or_data, show)
    ax = __getattr__("plot_erp_waveform")(spec_or_data, **kwargs)
    return _wrap_display(ax, kind="erp")


@_public
def erp_explore(spec: Spec, show: Show = True) -> list[Path]:
    """Overview before windows are chosen: 3 x 3 channel waveform grid and condition x component maps.

    Parameters
    ----------
    spec : str | Path | dict
        Path to a spec JSON or spec dictionary (same schema as :func:`erp`).
    show : bool | int, default True
        Show the rendered PNGs inline in notebooks.

    Returns
    -------
    list[Path]
        Paths to the rendered PNG files.
    """
    return _plot("erp_explore", spec, show)


@_public
def erp_windows(spec: Spec) -> list[dict[str, Any]]:
    """Suggest heuristic candidate ERP component windows (``erp_plot.py windows``).

    Parameters
    ----------
    spec : str | Path | dict
        Path to a spec JSON or spec dictionary.

    Returns
    -------
    list[dict[str, Any]]
        Candidate component windows as dictionaries (suggestions only).
    """
    if spec is None:
        raise ValueError("spec must be a JSON path or a dict")
    return _worker("erp_windows", spec)


@_public
def inspect(data_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Inspect a data folder before writing a spec (``erp_plot.py inspect``).

    Parameters
    ----------
    data_dir : str | os.PathLike
        Directory containing subject ``*-epo.fif``, ``*-ave.fif``, or ``*.set`` files.

    Returns
    -------
    dict[str, Any]
        Summary of groups, subject counts, conditions, channels, montage, and sampling rate.
    """
    return _worker("inspect", Path(data_dir))


def microstate(spec_or_data: Any, show: Show = True, *, kind: str = "gfp", **kwargs: Any) -> Display | list[Path]:
    """Plot microstate GFP/butterfly traces (direct mode) or full microstate specs (declarative mode).

    Parameters
    ----------
    spec_or_data : mne.Evoked | mne.BaseEpochs | array-like | str | Path | dict
        MNE object or array for direct in-process rendering, or JSON spec path/dict.
    show : bool | int, default True
        Show PNGs inline in declarative mode.
    kind : {'gfp', 'butterfly'}, default 'gfp'
        Direct-mode plot type (ignored in declarative spec mode).
    **kwargs
        Forwarded to :func:`plot_gfp` or :func:`plot_butterfly` in direct mode.

    Returns
    -------
    Display | list[Path]
        :class:`Display` in direct mode; ``list[Path]`` of PNGs in declarative mode.
    """
    if is_spec_input(spec_or_data):
        return _plot("microstate", spec_or_data, show)
    if kind == "gfp":
        ax = __getattr__("plot_gfp")(spec_or_data, **kwargs)
    elif kind == "butterfly":
        ax = __getattr__("plot_butterfly")(spec_or_data, **kwargs)
    else:
        raise ValueError("Direct microstate kind must be 'gfp' or 'butterfly'.")
    return _wrap_display(ax, kind="microstate")


def tfr(spec_or_data: Any, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    """Plot time-frequency power or ITC (direct MNE/array mode or declarative spec mode).

    Parameters
    ----------
    spec_or_data : mne.time_frequency.AverageTFR | EpochsTFR | array-like | str | Path | dict
        MNE TFR object or 2-D ``(n_freqs, n_times)`` array for direct mode, or JSON spec path/dict.
    show : bool | int, default True
        Show PNGs inline in declarative mode.
    **kwargs
        Forwarded to :func:`plot_tfr` in direct mode (e.g. ``times``, ``freqs``, ``unit``, ``ax``).

    Returns
    -------
    Display | list[Path]
        :class:`Display` in direct mode; ``list[Path]`` of PNGs in declarative mode.
    """
    if is_spec_input(spec_or_data):
        return _plot("tfr", spec_or_data, show)
    ax = __getattr__("plot_tfr")(spec_or_data, **kwargs)
    return _wrap_display(ax, kind="tfr")


def cluster(spec_or_data: Any, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    """Plot cluster-permutation statistics (direct raster mode or declarative spec mode).

    Parameters
    ----------
    spec_or_data : array-like | str | Path | dict
        2-D ``(n_channels, n_times)`` statistic matrix for direct mode, or JSON spec path/dict.
    show : bool | int, default True
        Show PNGs inline in declarative mode.
    **kwargs
        Forwarded to :func:`plot_cluster_raster` in direct mode (``times``, ``channels``, ``sig_mask``, ``ax``).

    Returns
    -------
    Display | list[Path]
        :class:`Display` in direct mode; ``list[Path]`` of PNGs in declarative mode.
    """
    if is_spec_input(spec_or_data):
        return _plot("cluster", spec_or_data, show)
    ax = __getattr__("plot_cluster_raster")(spec_or_data, **kwargs)
    return _wrap_display(ax, kind="cluster")


def source(
    spec_or_data: Any,
    show: Show = True,
    subjects_dir: str | os.PathLike[str] | None = None,
    src: Any = None,
    bem: Any = None,
    fwd: Any = None,
    **kwargs: Any,
) -> Display | list[Path]:
    """Plot source-space activations (direct 2-D time-course mode or declarative 3-D fsaverage mode).

    Parameters
    ----------
    spec_or_data : mne.SourceEstimate | array-like | str | Path | dict
        ``SourceEstimate`` or array for direct 2-D in-process rendering (no ``pyvista`` required),
        or JSON spec path/dict for full 3-D cortical rendering (requires ``brainplot[source]``).
    show : bool | int, default True
        Show PNGs inline in declarative mode.
    subjects_dir : str | os.PathLike | None, optional
        FreeSurfer subjects directory in declarative mode.
    src, bem, fwd : Any, optional
        Precomputed MNE source space, BEM solution, or forward solution (or FIF paths) in declarative mode.
    **kwargs
        Forwarded to :func:`plot_source` in direct mode (e.g. ``times``, ``kind``, ``ax``, ``style``).

    Returns
    -------
    Display | list[Path]
        :class:`Display` in direct mode; ``list[Path]`` of PNGs in declarative mode.
    """
    if is_spec_input(spec_or_data):
        return _plot("source", spec_or_data, show, subjects_dir=subjects_dir, src=src, bem=bem, fwd=fwd)
    ax = __getattr__("plot_source")(spec_or_data, **kwargs)
    return _wrap_display(ax, kind="source")


def behavior(spec_or_data: Any, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    """Plot behavioral data (direct DataFrame/array/dict mode or declarative spec mode).

    Parameters
    ----------
    spec_or_data : pandas.DataFrame | Mapping | array-like | str | Path | dict
        Behavioral dataset for direct in-process rendering, or JSON spec path/dict.
    show : bool | int, default True
        Show PNGs inline in declarative mode.
    **kwargs
        Forwarded to :func:`plot_behavior` in direct mode (e.g. ``x``, ``y``, ``kind``, ``ax``, ``style``).

    Returns
    -------
    Display | list[Path]
        :class:`Display` in direct mode; ``list[Path]`` of PNGs in declarative mode.
    """
    if is_spec_input(spec_or_data):
        return _plot("behavior", spec_or_data, show)
    ax = __getattr__("plot_behavior")(spec_or_data, **kwargs)
    return _wrap_display(ax, kind="behavior")


def erp_image(spec_or_data: Any, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    """Plot a single-trial ERP image (direct Epochs/array mode or declarative spec mode).

    Parameters
    ----------
    spec_or_data : mne.BaseEpochs | array-like | str | Path | dict
        MNE ``Epochs`` or 2-D ``(n_trials, n_times)`` array for direct mode, or JSON spec path/dict.
    show : bool | int, default True
        Show PNGs inline in declarative mode.
    **kwargs
        Forwarded to :func:`plot_erp_image` in direct mode (``times``, ``unit``, ``sort_by``, ``sigma``, ``ax``).

    Returns
    -------
    Display | list[Path]
        :class:`Display` in direct mode; ``list[Path]`` of PNGs in declarative mode.
    """
    if is_spec_input(spec_or_data):
        return _plot("erp_image", spec_or_data, show)
    ax = __getattr__("plot_erp_image")(spec_or_data, **kwargs)
    return _wrap_display(ax, kind="erp_image")


def conn(spec_or_data: Any, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    """Plot a connectivity matrix or circular connectogram (direct mode or declarative spec mode).

    Parameters
    ----------
    spec_or_data : array-like | pandas.DataFrame | str | Path | dict
        Square connectivity matrix or DataFrame for direct mode, or JSON spec path/dict.
    show : bool | int, default True
        Show PNGs inline in declarative mode.
    **kwargs
        Forwarded to :func:`plot_conn` in direct mode (``labels``, ``kind``, ``threshold``, ``ax``).

    Returns
    -------
    Display | list[Path]
        :class:`Display` in direct mode; ``list[Path]`` of PNGs in declarative mode.
    """
    if is_spec_input(spec_or_data):
        return _plot("conn", spec_or_data, show)
    ax = __getattr__("plot_conn")(spec_or_data, **kwargs)
    return _wrap_display(ax, kind="conn")


def distribution(spec_or_data: Any, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    """Plot a distribution diagnostic (ECDF, hist, QQ, paired) in direct or declarative mode.

    Parameters
    ----------
    spec_or_data : pandas.DataFrame | Mapping | array-like | str | Path | dict
        Observations for direct in-process rendering, or JSON spec path/dict.
    show : bool | int, default True
        Show PNGs inline in declarative mode.
    **kwargs
        Forwarded to :func:`plot_distribution` in direct mode (``value``, ``group``, ``kind``, ``ax``).

    Returns
    -------
    Display | list[Path]
        :class:`Display` in direct mode; ``list[Path]`` of PNGs in declarative mode.
    """
    if is_spec_input(spec_or_data):
        return _plot("distribution", spec_or_data, show)
    ax = __getattr__("plot_distribution")(spec_or_data, **kwargs)
    return _wrap_display(ax, kind="distribution")


def grammar(spec_or_data: Any, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    """Plot a grammar-of-graphics layer (direct DataFrame mode or declarative spec mode).

    Parameters
    ----------
    spec_or_data : pandas.DataFrame | Mapping | str | Path | dict
        DataFrame for direct in-process rendering, or JSON spec path/dict.
    show : bool | int, default True
        Show PNGs inline in declarative mode.
    **kwargs
        Forwarded to :func:`plot_grammar` in direct mode (``x``, ``y``, ``hue``, ``geom``, ``ax``).

    Returns
    -------
    Display | list[Path]
        :class:`Display` in direct mode; ``list[Path]`` of PNGs in declarative mode.
    """
    if is_spec_input(spec_or_data):
        return _plot("grammar", spec_or_data, show)
    ax = __getattr__("plot_grammar")(spec_or_data, **kwargs)
    return _wrap_display(ax, kind="grammar")


def neuro_map(spec_or_data: Any, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    """Plot a neuroimaging slice/map (direct array/NIfTI mode or declarative spec mode).

    Parameters
    ----------
    spec_or_data : array-like | nibabel.Nifti1Image | str | Path | dict
        2-D/3-D array or NIfTI image for direct mode, or JSON spec path/dict.
    show : bool | int, default True
        Show PNGs inline in declarative mode.
    **kwargs
        Forwarded to :func:`plot_neuro_map` in direct mode (``axis``, ``slice_index``, ``threshold``, ``ax``).

    Returns
    -------
    Display | list[Path]
        :class:`Display` in direct mode; ``list[Path]`` of PNGs in declarative mode.
    """
    if is_spec_input(spec_or_data):
        return _plot("neuro_map", spec_or_data, show)
    ax = __getattr__("plot_neuro_map")(spec_or_data, **kwargs)
    return _wrap_display(ax, kind="neuro_map")


def sequence(spec_or_data: Any, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    """Plot a state sequence summary (direct array/series mode or declarative spec mode).

    Parameters
    ----------
    spec_or_data : array-like | pandas.Series | str | Path | dict
        1-D sequence of state labels for direct mode, or JSON spec path/dict.
    show : bool | int, default True
        Show PNGs inline in declarative mode.
    **kwargs
        Forwarded to :func:`plot_sequence` in direct mode (``times``, ``state_order``, ``kind``, ``ax``).

    Returns
    -------
    Display | list[Path]
        :class:`Display` in direct mode; ``list[Path]`` of PNGs in declarative mode.
    """
    if is_spec_input(spec_or_data):
        return _plot("sequence", spec_or_data, show)
    ax = __getattr__("plot_sequence")(spec_or_data, **kwargs)
    return _wrap_display(ax, kind="sequence")


def stats(spec_or_data: Any, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    """Plot a statistical summary (paired, scatter, forest) in direct or declarative mode.

    Parameters
    ----------
    spec_or_data : pandas.DataFrame | Mapping | array-like | str | Path | dict
        Tabular or array data for direct in-process rendering, or JSON spec path/dict.
    show : bool | int, default True
        Show PNGs inline in declarative mode.
    **kwargs
        Forwarded to :func:`plot_stats` in direct mode (``x``, ``y``, ``kind``, ``ci``, ``labels``, ``ax``).

    Returns
    -------
    Display | list[Path]
        :class:`Display` in direct mode; ``list[Path]`` of PNGs in declarative mode.
    """
    if is_spec_input(spec_or_data):
        return _plot("stats", spec_or_data, show)
    ax = __getattr__("plot_stats")(spec_or_data, **kwargs)
    return _wrap_display(ax, kind="stats")


def psd(spec_or_data: Any, psd_values: Any = None, *, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    """Plot power spectral density (direct MNE Spectrum/array mode or declarative spec mode).

    Parameters
    ----------
    spec_or_data : mne.time_frequency.Spectrum | EpochsSpectrum | array-like | str | Path | dict
        - MNE ``Spectrum`` / ``EpochsSpectrum`` (extracts frequencies and PSD automatically).
        - ``freqs`` array when ``psd_values`` is passed as the second positional argument.
        - ``psd`` array when ``freqs=...`` is passed as a keyword argument.
        - JSON spec path or spec ``dict`` for declarative mode.
    psd_values : array-like | bool | int | None, optional
        PSD values when ``spec_or_data`` is ``freqs`` (in direct mode), or ``show`` flag
        when called positionally in declarative mode (``bp.psd(spec, False)``).
    show : bool | int, default True
        Show PNGs inline in declarative mode.
    **kwargs
        Forwarded to :func:`plot_psd` in direct mode (e.g. ``sem``, ``labels``, ``bands``, ``ax``).

    Returns
    -------
    Display | list[Path]
        :class:`Display` in direct mode; ``list[Path]`` of PNGs in declarative mode.
    """
    if is_spec_input(spec_or_data):
        use_show = psd_values if isinstance(psd_values, (bool, int)) else show
        return _plot("psd", spec_or_data, use_show)
    plot_fn = __getattr__("plot_psd")
    if hasattr(spec_or_data, "freqs") and hasattr(spec_or_data, "get_data"):
        picks = kwargs.pop("picks", None)
        average_channels = kwargs.pop("average_channels", True)
        freqs, values, sem, _ = extract_spectrum(spec_or_data, picks=picks, average_channels=average_channels)
        if sem is not None and "sem" not in kwargs:
            kwargs["sem"] = sem
        ax = plot_fn(freqs, values, **kwargs)
    elif psd_values is not None and not isinstance(psd_values, bool):
        ax = plot_fn(spec_or_data, psd_values, **kwargs)
    elif "freqs" in kwargs:
        freqs = kwargs.pop("freqs")
        ax = plot_fn(freqs, spec_or_data, **kwargs)
    else:
        raise ValueError("Direct bp.psd() requires an MNE Spectrum, bp.psd(freqs, psd), or bp.psd(psd, freqs=freqs).")
    return _wrap_display(ax, kind="psd")


def mvpa(
    spec_or_data: Any,
    scores: Any = None,
    *,
    show: Show = True,
    kind: str | None = None,
    **kwargs: Any,
) -> Display | list[Path]:
    """Plot MVPA decoding time-course or temporal generalization (direct or declarative mode).

    Parameters
    ----------
    spec_or_data : array-like | str | Path | dict
        - ``times`` array (in seconds) when ``scores`` is passed as the second positional argument.
        - ``scores`` array when ``times=...`` is passed as a keyword argument.
        - JSON spec path or spec ``dict`` for declarative mode.
    scores : array-like | bool | int | None, optional
        Decoding scores array in direct mode, or ``show`` flag when called positionally in spec mode.
    show : bool | int, default True
        Show PNGs inline in declarative mode.
    kind : {'timecourse', 'generalization'} | None, optional
        Explicitly choose 1-D time-course or 2-D temporal generalization; inferred from
        ``scores`` shape when None.
    **kwargs
        Forwarded to :func:`plot_mvpa_timecourse` or :func:`plot_mvpa_generalization`.

    Returns
    -------
    Display | list[Path]
        :class:`Display` in direct mode; ``list[Path]`` of PNGs in declarative mode.
    """
    if is_spec_input(spec_or_data):
        use_show = scores if isinstance(scores, (bool, int)) else show
        return _plot("mvpa", spec_or_data, use_show)
    if scores is not None and not isinstance(scores, bool):
        times_arg, scores_arg = spec_or_data, scores
    elif "times" in kwargs:
        times_arg, scores_arg = kwargs.pop("times"), spec_or_data
    else:
        raise ValueError("Direct bp.mvpa() requires bp.mvpa(times, scores) or bp.mvpa(scores, times=times).")
    import numpy as np

    arr = np.asarray(scores_arg)
    t_arr = np.asarray(times_arg)
    is_gen = kind == "generalization" or (kind is None and arr.ndim == 2 and arr.shape == (t_arr.size, t_arr.size))
    if is_gen:
        ax = __getattr__("plot_mvpa_generalization")(times_arg, scores_arg, **kwargs)
    else:
        ax = __getattr__("plot_mvpa_timecourse")(times_arg, scores_arg, **kwargs)
    return _wrap_display(ax, kind="mvpa")


@_public
def compose(spec: Spec, show: Show = True) -> list[Path]:
    """Compose a multi-panel publication figure from a Figure Contract v2.0 spec (``brain_plot.py plot``).

    Parameters
    ----------
    spec : str | Path | dict
        Path to a Figure Contract JSON file or spec dictionary.
    show : bool | int, default True
        Show rendered PNGs inline in notebooks.

    Returns
    -------
    list[Path]
        Paths to the rendered PNG files.
    """
    return _plot("compose", spec, show)


@_public
def check_env() -> None:
    """Print Python and package versions, registered fonts, and missing optional requirements."""
    _worker("check_env")
