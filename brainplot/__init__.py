"""brainplot: publication-ready EEG/neuroscience plotting library.

Organized into clean domain namespaces plus a polymorphic top-level
:func:`plot` dispatcher, all sharing one house style:

* **Domain namespaces**: ``bp.erp``, ``bp.tfr``, ``bp.topo``, ``bp.microstate``,
  ``bp.decoding``, ``bp.stats``, ``bp.source``, ``bp.behavior``
* **Shared verbs**: ``bp.plot``, ``bp.explore``, ``bp.find_windows``,
  ``bp.inspect``, ``bp.compose``
* **Display & styling**: ``bp.Display``, ``bp.theme``, ``bp.house_context``,
  ``bp.set_style``, ``bp.export_figure``

Example::

    import brainplot as bp

    disp = bp.plot(evoked, picks=["Cz", "Pz"])
    disp = bp.erp.plot(evoked, kind="waveform", picks=["Cz", "Pz"])
    disp = bp.tfr.plot(spectrum, kind="psd", bands=True)
    disp = bp.topo.plot(evoked, times=[0.10, 0.25, 0.40], kind="row")
    disp.add_window(0.25, 0.40, label="P3").save("p3.png")

All 54 legacy flat top-level names remain available as backward-compatible
aliases that emit :class:`DeprecationWarning` pointing to the layered API.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import types
from collections.abc import Mapping
from functools import wraps
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._namespace import deprecate_alias
from ._tokens import SELECTABLE_STYLE_PRESETS, VISUAL_TONES

if TYPE_CHECKING:
    from ._display import Display

__version__ = "4.0.0"

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "behavior",
        "compute",
        "decoding",
        "erp",
        "ingest",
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
    "_load_export_utils": ("._display", "_load_export_utils"),
    "AnalysisBundle": ("._readers.schema", "AnalysisBundle"),
    "active_style_context": ("._style", "active_style_context"),
    "panel_label": ("._style", "format_panel_label"),
    "house_context": ("._style", "house_context"),
    "ppt_context": ("._style", "ppt_context"),
    "set_style": ("._style", "set_style"),
    "theme": ("._style", "theme"),
}


def _get_lazy(name: str) -> Any:
    val = globals().get(name)
    if val is None:
        val = __getattr__(name)
    return val


__all__ = [
    # Domain namespaces
    "erp",
    "tfr",
    "topo",
    "microstate",
    "decoding",
    "stats",
    "source",
    "behavior",
    # Universal ingestion & derived compute
    "ingest",
    "load",
    "compute",
    "plugins",
    "ppt",
    "AnalysisBundle",
    # Shared verbs
    "plot",
    "explore",
    "find_windows",
    "inspect",
    "compose",
    "mosaic",
    # Display, errors, styling & utilities
    "Display",
    "BrainPlotError",
    "theme",
    "house_context",
    "set_style",
    "panel_label",
    "SELECTABLE_STYLE_PRESETS",
    "VISUAL_TONES",
    "export_figure",
    "check_env",
]

_LEGACY_SLIDE_EXPORTS: dict[str, str] = {
    "STATE_COLOURS": "brainplot.microstate.STATE_COLOURS",
    "TOPO": "brainplot.topo.TOPO",
    "common_sphere": "brainplot.topo.common_sphere",
    "topomap": "brainplot.topo.plot",
    "segment": "brainplot.microstate.segment",
    "state_colour": "brainplot.microstate.state_colour",
    "to_info_order": "brainplot.topo.to_info_order",
    "shared_vmax": "brainplot.topo.shared_vmax",
}

_LEGACY_RENDER_EXPORTS: dict[str, tuple[str, str]] = {
    "plot_erp_waveform": ("waveform", "brainplot.erp.plot(..., kind='waveform', ax=...)"),
    "plot_topomap": ("topomap", "brainplot.topo.plot(..., kind='single', ax=...)"),
    "plot_topomap_row": ("topomap", "brainplot.topo.plot(..., kind='row')"),
    "plot_butterfly": ("microstate", "brainplot.microstate.plot(..., kind='butterfly', ax=...)"),
    "plot_gfp": ("microstate", "brainplot.microstate.plot(..., kind='gfp', ax=...)"),
    "plot_tfr": ("spectral", "brainplot.tfr.plot(..., kind='power', ax=...)"),
    "plot_cluster_raster": ("spectral", "brainplot.stats.plot(..., kind='cluster', ax=...)"),
    "plot_psd": ("spectral", "brainplot.tfr.plot(..., kind='psd', ax=...)"),
    "plot_psd_topomap": ("spectral", "brainplot.topo.plot(..., kind='psd', ax=...)"),
    "plot_mvpa_timecourse": ("decoding", "brainplot.decoding.plot(..., kind='timecourse', ax=...)"),
    "plot_mvpa_generalization": ("decoding", "brainplot.decoding.plot(..., kind='generalization', ax=...)"),
    "plot_erp_image": ("modalities", "brainplot.erp.plot(..., kind='image', ax=...)"),
    "plot_behavior": ("modalities", "brainplot.behavior.plot(..., ax=...)"),
    "plot_conn": ("modalities", "brainplot.stats.plot(..., kind='conn', ax=...)"),
    "plot_distribution": ("modalities", "brainplot.behavior.plot(..., kind='distribution', ax=...)"),
    "plot_sequence": ("modalities", "brainplot.microstate.plot(..., kind='sequence', ax=...)"),
    "plot_stats": ("modalities", "brainplot.stats.plot(..., ax=...)"),
    "plot_grammar": ("modalities", "brainplot.behavior.plot(..., kind='grammar', ax=...)"),
    "plot_source": ("modalities", "brainplot.source.plot(..., ax=...)"),
    "plot_neuro_map": ("modalities", "brainplot.source.plot(..., kind='neuro_map', ax=...)"),
}

Spec = str | os.PathLike | dict
Show = bool | int

#: Display width (pixels) of figures shown inline in notebooks; the files on disk keep their full 600 dpi.
SHOW_WIDTH = 800


class BrainPlotError(RuntimeError):
    """A brainplot input, rendering or environment error."""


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


def _run_worker(operation: str, spec: Any = None, *, fail_on_qa: bool = False, **options: Any) -> Any:
    if spec is not None and not isinstance(spec, (dict, str, os.PathLike)):
        raise BrainPlotError("spec must be a JSON path or a dict")
    from ._style import active_style_context

    request: dict[str, Any] = {
        "operation": operation,
        "spec": spec,
        "options": options,
        "style_context": active_style_context(),
    }
    if fail_on_qa:
        request["fail_on_qa"] = True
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
            [sys.executable, "-X", "utf8", str(worker), str(response)],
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


_worker = _run_worker


def _invoke_worker(operation: str, spec: Any = None, **options: Any) -> Any:
    """Invoke the subprocess worker while honoring patches to ``brainplot._worker`` and avoiding submodule collisions."""
    worker_attr = globals().get("_worker")
    if callable(worker_attr) and worker_attr is not _run_worker and not isinstance(worker_attr, types.ModuleType):
        return worker_attr(operation, spec, **options)
    return _run_worker(operation, spec, **options)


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
    pngs = [Path(p) for p in _invoke_worker(operation, spec, **options)]
    _show(pngs, show)
    return pngs


@_public
def _run_erp_windows(spec: Spec) -> list[dict[str, Any]]:
    if spec is None:
        raise ValueError("spec must be a JSON path or a dict")
    return _invoke_worker("erp_windows", spec)


def _wrap_display(ax_or_fig: Any, *, kind: str) -> Any:
    from matplotlib.figure import Figure

    display_cls = _get_lazy("Display")
    if isinstance(ax_or_fig, Figure):
        return display_cls(ax_or_fig, list(ax_or_fig.axes), kind=kind)
    return display_cls(ax_or_fig.figure, ax_or_fig, kind=kind)


# ---------- polymorphic top-level plot() dispatcher ----------
def _dispatch_spec(spec: Any, *, kind: str | None, show: Show, **kwargs: Any) -> list[Path]:
    """Route a declarative JSON path or spec dict to the appropriate pipeline."""
    if kind is not None:
        mapping = {
            "erp": "erp",
            "waveform": "erp",
            "combo": "erp",
            "topo": "erp",
            "explore": "erp_explore",
            "image": "erp_image",
            "erp_image": "erp_image",
            "tfr": "tfr",
            "power": "tfr",
            "itc": "tfr",
            "psd": "psd",
            "cluster": "cluster",
            "microstate": "microstate",
            "sequence": "sequence",
            "mvpa": "mvpa",
            "decoding": "mvpa",
            "source": "source",
            "cortical": "source",
            "neuro_map": "neuro_map",
            "behavior": "behavior",
            "distribution": "distribution",
            "stats": "stats",
            "grammar": "grammar",
            "conn": "conn",
            "compose": "compose",
        }
        op = mapping.get(kind)
        if op is None:
            raise ValueError(f"Unsupported spec kind={kind!r} in brainplot.plot().")
        return _plot(op, spec, show, **kwargs)

    if isinstance(spec, Mapping):
        if "panels" in spec:
            return _plot("compose", spec, show, **kwargs)
        if "templates" in spec or "blocks" in spec:
            return _plot("microstate", spec, show, **kwargs)
        spec_kind = spec.get("kind")
        if spec_kind in ("erp", "topo", "combo"):
            return _plot("erp", spec, show, **kwargs)
        if spec_kind in (
            "tfr",
            "cluster",
            "source",
            "behavior",
            "erp_image",
            "psd",
            "mvpa",
            "conn",
            "distribution",
            "stats",
            "grammar",
            "neuro_map",
            "sequence",
        ):
            return _plot(str(spec_kind), spec, show, **kwargs)
    return _plot("erp", spec, show, **kwargs)


def plot(data: Any, *args: Any, kind: str | None = None, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    """Polymorphic top-level entrypoint that auto-dispatches by input type and shape.

    Automatically routes MNE objects, DataFrames, mappings, NumPy arrays, and
    declarative specs to the appropriate domain namespace:

    - ``mne.Evoked`` -> :func:`brainplot.topo.plot` (when ``time``/``times`` is given)
      or :func:`brainplot.erp.plot` (default).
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
    - Declarative JSON spec path or spec ``dict`` -> dispatches to the matching
      publication pipeline.

    Parameters
    ----------
    data : Any
        MNE object, NumPy array, ``pandas.DataFrame``, condition mapping, or spec.
    *args
        Optional extra positional arguments (e.g. ``scores`` for decoding, ``psd``
        for PSD, or ``info``/``time`` for topomaps).
    kind : str | None, optional
        Optional explicit plot kind override forwarded to the target domain.
    show : bool | int, default True
        Display PNGs inline in notebooks (declarative spec mode).
    **kwargs
        Forwarded to the selected domain's ``plot()`` function.

    Returns
    -------
    Display | list[Path]
        :class:`Display` in direct in-process mode; ``list[Path]`` in declarative spec mode.
    """
    mpl_mod = sys.modules.get("matplotlib")
    prev_backend = mpl_mod.get_backend() if mpl_mod is not None else None
    try:
        return _plot_dispatch_impl(data, *args, kind=kind, show=show, **kwargs)
    finally:
        if prev_backend is not None:
            cur_mpl = sys.modules.get("matplotlib")
            if cur_mpl is not None and cur_mpl.get_backend().lower() != prev_backend.lower():
                cur_mpl.use(prev_backend, force=True)


def _plot_dispatch_impl(
    data: Any, *args: Any, kind: str | None = None, show: Show = True, **kwargs: Any
) -> Display | list[Path]:
    if type(data).__name__ == "AnalysisBundle" and isinstance(data, _get_lazy("AnalysisBundle")):
        return _get_lazy("ingest").plot_loaded(data, kind=kind, **kwargs)

    from ._adapters import is_spec_input

    if is_spec_input(data):
        if args:
            raise TypeError("brainplot.plot() does not accept extra positional arguments for declarative specs")
        return _dispatch_spec(data, kind=kind, show=show, **kwargs)

    mod = (type(data).__module__ or "").split(".", 1)[0]
    cls_name = type(data).__name__

    # 1. NIfTI / neuroimaging volume
    if hasattr(data, "get_fdata") and hasattr(data, "affine"):
        return _get_lazy("source").plot(data, kind=kind or "neuro_map", show=show, **kwargs)

    # 2. MNE objects
    if mod == "mne":
        # Spectrum / EpochsSpectrum
        if hasattr(data, "freqs") and hasattr(data, "get_data") and not hasattr(data, "times"):
            return _get_lazy("tfr").plot(data, kind=kind or "psd", show=show, **kwargs)
        # AverageTFR / EpochsTFR
        if hasattr(data, "freqs") and hasattr(data, "times") and hasattr(data, "data"):
            return _get_lazy("tfr").plot(data, kind=kind or "power", show=show, **kwargs)
        # SourceEstimate
        if hasattr(data, "vertices") and hasattr(data, "times") and hasattr(data, "data"):
            return _get_lazy("source").plot(data, kind=kind or "envelope", show=show, **kwargs)
        # Evoked
        if "Evoked" in cls_name:
            if kind in ("gfp", "butterfly"):
                return _get_lazy("microstate").plot(data, kind=kind, show=show, **kwargs)
            if kind in ("single", "row", "uncertainty") or "time" in kwargs or "times" in kwargs or args:
                return _get_lazy("topo").plot(data, *args, kind=kind or "auto", show=show, **kwargs)
            return _get_lazy("erp").plot(data, kind=kind or "waveform", show=show, **kwargs)
        # Epochs
        if "Epochs" in cls_name:
            if kind in ("gfp", "butterfly"):
                return _get_lazy("microstate").plot(data, kind=kind, show=show, **kwargs)
            if kind == "image" or "sort_by" in kwargs or "sigma" in kwargs:
                return _get_lazy("erp").plot(data, kind="image", show=show, **kwargs)
            return _get_lazy("erp").plot(data, kind=kind or "waveform", show=show, **kwargs)

    # 3. pandas DataFrame
    if mod == "pandas":
        if cls_name == "Series":
            import numpy as np

            arr = np.asarray(data)
            if arr.dtype.kind in ("U", "S", "O"):
                return _get_lazy("microstate").plot(data, kind=kind or "sequence", show=show, **kwargs)
            return _get_lazy("behavior").plot(data, kind=kind or "distribution", show=show, **kwargs)
        if kind in ("paired", "scatter", "forest", "cluster", "conn"):
            return _get_lazy("stats").plot(data, kind=kind, show=show, **kwargs)
        return _get_lazy("behavior").plot(data, kind=kind or "raincloud", show=show, **kwargs)

    # 4. Condition / columnar Mapping
    if isinstance(data, Mapping):
        if "x" in kwargs or "y" in kwargs or "value" in kwargs or "hue" in kwargs:
            if kind in ("paired", "scatter", "forest"):
                return _get_lazy("stats").plot(data, kind=kind, show=show, **kwargs)
            return _get_lazy("behavior").plot(data, kind=kind or "raincloud", show=show, **kwargs)
        if kind in ("gfp", "butterfly"):
            return _get_lazy("microstate").plot(data, kind=kind, show=show, **kwargs)
        return _get_lazy("erp").plot(data, kind=kind or "waveform", show=show, **kwargs)

    # 5. NumPy arrays & Python sequences
    import numpy as np

    # Explicit two-argument array forms: bp.plot(freqs, psd, kind='psd') or bp.plot(times, scores, ...)
    if args:
        second = args[0]
        if kind in ("psd", "psd_topomap"):
            return _get_lazy("tfr").plot(data, second, kind=kind, show=show, **kwargs)
        if kind in ("timecourse", "generalization"):
            return _get_lazy("decoding").plot(data, second, kind=kind, show=show, **kwargs)
        if hasattr(second, "ch_names"):  # mne.Info
            return _get_lazy("topo").plot(data, second, kind=kind or "auto", show=show, **kwargs)
        if "chance" in kwargs or "metric" in kwargs:
            return _get_lazy("decoding").plot(data, second, kind=kind or "auto", show=show, **kwargs)
        if "bands" in kwargs or "fmin" in kwargs or "fmax" in kwargs:
            return _get_lazy("tfr").plot(data, second, kind="psd", show=show, **kwargs)
        # Default 2-positional numeric arrays -> decoding if square or 1-D with times-like first arg
        arr2 = np.asarray(second)
        arr1 = np.asarray(data)
        if arr1.ndim == 1 and arr2.ndim == 2 and arr2.shape == (arr1.size, arr1.size):
            return _get_lazy("decoding").plot(data, second, kind=kind or "generalization", show=show, **kwargs)
        return _get_lazy("decoding").plot(data, second, kind=kind or "auto", show=show, **kwargs)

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
        return _get_lazy("microstate").plot(data, kind=kind or "sequence", show=show, **kwargs)
    if arr.dtype.kind == "O":
        raise TypeError(
            f"Unsupported data type {type(data).__name__!r} for brainplot.plot(). "
            "Expected an MNE object, DataFrame, Mapping, numeric array, 1-D sequence of state labels, or spec path/dict."
        )

    if kind is not None:
        if kind in ("waveform", "image", "explore", "combo"):
            return _get_lazy("erp").plot(data, kind=kind, show=show, **kwargs)
        if kind in ("power", "itc", "psd", "psd_topomap"):
            return _get_lazy("tfr").plot(data, kind=kind, show=show, **kwargs)
        if kind in ("single", "row", "uncertainty", "template"):
            return _get_lazy("topo").plot(data, kind=kind, show=show, **kwargs)
        if kind in ("gfp", "butterfly", "sequence", "occupancy", "transitions", "ribbon"):
            return _get_lazy("microstate").plot(data, kind=kind, show=show, **kwargs)
        if kind in ("timecourse", "generalization"):
            return _get_lazy("decoding").plot(data, kind=kind, show=show, **kwargs)
        if kind in ("cluster", "paired", "scatter", "forest", "conn", "matrix", "circle"):
            return _get_lazy("stats").plot(data, kind=kind, show=show, **kwargs)
        if kind in ("envelope", "traces", "cortical", "neuro_map", "slice"):
            return _get_lazy("source").plot(data, kind=kind, show=show, **kwargs)
        if kind in ("raincloud", "box", "violin", "bar", "distribution", "ecdf", "hist", "qq", "grammar"):
            return _get_lazy("behavior").plot(data, kind=kind, show=show, **kwargs)
        raise ValueError(f"Unsupported kind={kind!r} in brainplot.plot().")

    # Infer from keyword arguments and array dimensionality
    if "freqs" in kwargs:
        if arr.ndim == 2 and "times" in kwargs:
            return _get_lazy("tfr").plot(data, kind="power", show=show, **kwargs)
        return _get_lazy("tfr").plot(data, kind="psd", show=show, **kwargs)
    if "info" in kwargs or "uncertainty" in kwargs:
        return _get_lazy("topo").plot(data, kind="auto", show=show, **kwargs)
    if "channels" in kwargs:
        return _get_lazy("stats").plot(data, kind="cluster", show=show, **kwargs)
    if "chance" in kwargs or "metric" in kwargs:
        return _get_lazy("decoding").plot(data, kind="auto", show=show, **kwargs)
    if arr.ndim == 3:
        return _get_lazy("source").plot(data, kind="neuro_map", show=show, **kwargs)
    if arr.ndim == 2 and arr.shape[0] == arr.shape[1] and "times" not in kwargs and "unit" not in kwargs:
        return _get_lazy("stats").plot(data, kind="conn", show=show, **kwargs)
    if "times" in kwargs:
        if arr.ndim == 2 and arr.shape[0] == arr.shape[1] and "unit" not in kwargs:
            return _get_lazy("decoding").plot(data, kind="generalization", show=show, **kwargs)
        return _get_lazy("erp").plot(data, kind="waveform", show=show, **kwargs)
    if "ci" in kwargs:
        return _get_lazy("stats").plot(data, kind="forest", show=show, **kwargs)

    raise ValueError(
        f"Cannot automatically infer plot domain for {type(data).__name__} with shape {arr.shape}. "
        "Specify kind=... or call a domain namespace directly (e.g. bp.erp.plot, bp.tfr.plot, bp.topo.plot)."
    )


# ---------- shared top-level verbs & utilities ----------
def explore(spec: Spec, show: Show = True) -> list[Path]:
    """Overview before windows are chosen: 3 × 3 waveform grid and condition × component maps.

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
    return _get_lazy("erp").explore(spec, show=show)


def find_windows(spec: Spec) -> list[dict[str, Any]]:
    """Suggest heuristic candidate ERP component windows from a declarative spec.

    Parameters
    ----------
    spec : str | Path | dict
        Path to an ERP spec JSON or spec dictionary.

    Returns
    -------
    list[dict[str, Any]]
        Candidate component windows as dictionaries (suggestions only).
    """
    return _get_lazy("erp").find_windows(spec)


@_public
def inspect(data_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Inspect a data file or folder via the universal ingestion entry point.

    For directories containing grouped MNE/EEGLAB subject files (``*-epo.fif``,
    ``*-ave.fif``, ``*.set``), returns the full subject/group/channel summary.
    For all other files and software exports (Cartool, FieldTrip, EEGLAB, BESA,
    tables, NPZ), delegates to :func:`brainplot.ingest.inspect_path`.

    Parameters
    ----------
    data_path : str | os.PathLike
        Path to a data file or directory.

    Returns
    -------
    dict[str, Any]
        Structured summary dictionary.
    """
    target = Path(data_path)
    if target.is_dir():
        has_mne_subjects = any(next(target.rglob(pat), None) is not None for pat in ("*-epo.fif", "*-ave.fif", "*.set"))
        if has_mne_subjects:
            return _invoke_worker("inspect", target)
    return _get_lazy("ingest").inspect_path(target).to_dict()


@_public
def compose(spec: Spec, show: Show = True) -> list[Path]:
    """Compose a multi-panel publication figure from a Figure Contract v2.0 spec (``brainplot compose`` / ``brainplot plot``).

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


@_public
def check_env() -> None:
    """Print Python and package versions, registered fonts, and missing optional requirements."""
    from ._check_env import main as run_check_env

    if run_check_env():
        raise BrainPlotError("environment check failed; see the messages above")


# ---------- backward-compatible legacy flat aliases (emit DeprecationWarning) ----------
def _legacy_erp_explore(spec: Spec, show: Show = True) -> list[Path]:
    return _get_lazy("erp").explore(spec, show=show)


def _legacy_erp_windows(spec: Spec) -> list[dict[str, Any]]:
    return _get_lazy("erp").find_windows(spec)


def _legacy_cluster(spec_or_data: Any, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    return _get_lazy("stats").plot(spec_or_data, kind="cluster", show=show, **kwargs)


def _legacy_erp_image(spec_or_data: Any, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    return _get_lazy("erp").plot(spec_or_data, kind="image", show=show, **kwargs)


def _legacy_conn(spec_or_data: Any, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    kind = kwargs.pop("kind", "conn")
    return _get_lazy("stats").plot(spec_or_data, kind=kind, show=show, **kwargs)


def _legacy_distribution(spec_or_data: Any, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    kind = kwargs.pop("kind", "distribution")
    return _get_lazy("behavior").plot(spec_or_data, kind=kind, show=show, **kwargs)


def _legacy_grammar(spec_or_data: Any, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    return _get_lazy("behavior").plot(spec_or_data, kind="grammar", show=show, **kwargs)


def _legacy_neuro_map(spec_or_data: Any, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    return _get_lazy("source").plot(spec_or_data, kind="neuro_map", show=show, **kwargs)


def _legacy_sequence(spec_or_data: Any, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    kind = kwargs.pop("kind", "sequence")
    return _get_lazy("microstate").plot(spec_or_data, kind=kind, show=show, **kwargs)


def _legacy_psd(spec_or_data: Any, psd_values: Any = None, *, show: Show = True, **kwargs: Any) -> Display | list[Path]:
    return _get_lazy("tfr").plot(spec_or_data, psd_values, kind="psd", show=show, **kwargs)


def _legacy_mvpa(
    spec_or_data: Any,
    scores: Any = None,
    *,
    show: Show = True,
    kind: str | None = None,
    **kwargs: Any,
) -> Display | list[Path]:
    return _get_lazy("decoding").plot(spec_or_data, scores, kind=kind or "auto", show=show, **kwargs)


_LEGACY_VERB_EXPORTS: dict[str, tuple[Any, str]] = {
    "erp_explore": (_legacy_erp_explore, "brainplot.erp.explore(...)"),
    "erp_windows": (_legacy_erp_windows, "brainplot.erp.find_windows(...)"),
    "cluster": (_legacy_cluster, "brainplot.stats.plot(..., kind='cluster')"),
    "erp_image": (_legacy_erp_image, "brainplot.erp.plot(..., kind='image')"),
    "conn": (_legacy_conn, "brainplot.stats.plot(..., kind='conn')"),
    "distribution": (_legacy_distribution, "brainplot.behavior.plot(..., kind='distribution')"),
    "grammar": (_legacy_grammar, "brainplot.behavior.plot(..., kind='grammar')"),
    "neuro_map": (_legacy_neuro_map, "brainplot.source.plot(..., kind='neuro_map')"),
    "sequence": (_legacy_sequence, "brainplot.microstate.plot(..., kind='sequence')"),
    "psd": (_legacy_psd, "brainplot.tfr.plot(..., kind='psd')"),
    "mvpa": (_legacy_mvpa, "brainplot.decoding.plot(...)"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = import_module(f".{name}", package=__name__)
        globals()[name] = mod
        return mod

    if name in _LAZY_ATTRS:
        module_name, attr_name = _LAZY_ATTRS[name]
        value = getattr(import_module(module_name, package=__name__), attr_name)
        globals()[name] = value
        return value

    if name in _LEGACY_VERB_EXPORTS:
        fn, target = _LEGACY_VERB_EXPORTS[name]
        deprecate_alias(f"brainplot.{name}", target, stacklevel=2)
        return fn

    if name in _LEGACY_SLIDE_EXPORTS:
        from . import _slide_helpers

        deprecate_alias(f"brainplot.{name}", _LEGACY_SLIDE_EXPORTS[name], stacklevel=2)
        return getattr(_slide_helpers, name)

    if name in _LEGACY_RENDER_EXPORTS:
        module_name, target = _LEGACY_RENDER_EXPORTS[name]
        deprecate_alias(f"brainplot.{name}", target, stacklevel=2)
        return getattr(import_module(f"._render.{module_name}", package=__name__), name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_LAZY_SUBMODULES) | set(_LAZY_ATTRS))
