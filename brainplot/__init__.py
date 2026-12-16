"""brainplot: import the brain-plot figure scripts like a library.

    import brainplot as bp

    bp.erp("specs/p3_combo.json")            # ERP waveforms + topographies
    bp.microstate(spec_dict)                 # templates + butterfly/GFP + segmentation
    bp.tfr(...), bp.cluster(...), bp.source(...), bp.behavior(...), bp.erp_image(...), bp.compose(...)

Each high-level spec function takes the same JSON spec as the matching command-line script
(``python brain-plot/erp_plot.py plot spec.json``), either as a path to the JSON file or as a dict.
It writes the usual PNG/SVG + ``_caption.md`` + ``_run.json`` files, shows the PNGs inline when called
from Jupyter / VS Code notebooks, and returns the list of PNG paths it wrote.

Spec calls run in an isolated Python subprocess: the notebook's backend,
existing figures and style are not touched. Routine failures raise BrainPlotError.
The in-memory slide helpers don't import the plotting scripts or use pyplot.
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
from typing import Union

from ._style import active_style_context, house_context, set_style, theme

__version__ = "4.0.0"

__all__ = [
    "BrainPlotError",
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
}


def __getattr__(name):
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


def __dir__():
    return sorted(set(globals()) | set(__all__))


Spec = Union[str, os.PathLike, dict]
Show = Union[bool, int]

#: Display width (pixels) of figures shown inline in notebooks; the files on disk keep their full 600 dpi.
SHOW_WIDTH = 800


class BrainPlotError(RuntimeError):
    """A brainplot input, rendering or environment error."""


# ---------- locating and importing the scripts ----------
def scripts_dir() -> Path:
    """Folder holding the brain-plot scripts (``brain-plot/`` in the repository)."""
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
    """Normalize routine errors without intercepting a user interrupt."""

    @wraps(func)
    def checked(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except BrainPlotError:
            raise
        except Exception as exc:
            raise BrainPlotError(f"{type(exc).__name__}: {exc}") from exc

    return checked


def _encode(obj):
    if isinstance(obj, os.PathLike):
        return os.fsdecode(obj)
    raise TypeError(f"expected a JSON-compatible spec, got {type(obj).__name__}")


def _worker(operation, spec=None, **options):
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
        # a 2x-width preview keeps it sharp on HiDPI screens without embedding the 600 dpi file in the notebook
        with PILImage.open(p) as im:
            if im.width > 2 * width:
                im = im.resize((2 * width, round(im.height * 2 * width / im.width)), PILImage.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
        display(Image(data=buf.getvalue(), format="png", width=width))


def _plot(operation: str, spec: Spec, show: Show, **options) -> list[Path]:
    if not isinstance(show, (bool, int)) or (type(show) is int and show <= 0):
        raise ValueError("show must be a bool or a positive integer width")
    if spec is None:
        raise ValueError("spec must be a JSON path or a dict")
    pngs = [Path(p) for p in _worker(operation, spec, **options)]
    _show(pngs, show)
    return pngs


# ---------- public API ----------
@_public
def erp(spec: Spec, show: Show = True) -> list[Path]:
    """ERP figures: waveforms + scalp topographies (``erp_plot.py plot``).

    Parameters
    ----------
    spec : str | Path | dict
        Path to a spec JSON or the spec as a dict. Keys as in ``brain-plot/references/spec.md``
        (``data``, ``conditions``, ``components``, ``kind`` = "combo" | "topo" | "erp", ``layout``, ...).
        Relative ``data`` paths: relative to the JSON file, or to the working directory for a dict.
    show : bool | int
        Show the PNGs inline in a notebook (an int sets the display width in pixels).

    Returns
    -------
    list of Path
        The PNG files written (SVG, ``_caption.md`` and ``_run.json`` sit next to each).

    Examples
    --------
    >>> import brainplot as bp
    >>> bp.erp({"data": "derivatives/epochs", "conditions": {"go": "Go", "nogo": "NoGo"},
    ...         "components": [{"name": "N2", "tmin_ms": 200, "tmax_ms": 300, "channels": ["FCz", "Cz"]}]})
    """
    return _plot("erp", spec, show)


@_public
def erp_explore(spec: Spec, show: Show = True) -> list[Path]:
    """Overview before windows are chosen: 3 x 3 channel waveform grid and condition x component maps
    (``erp_plot.py explore``). Same spec as :func:`erp`. Returns the PNG paths."""
    return _plot("erp_explore", spec, show)


@_public
def erp_windows(spec: Spec) -> list[dict]:
    """Heuristic candidate component windows (``erp_plot.py windows``); prints the report and returns the
    candidates as a list of dicts. Suggestions only: you choose the final windows."""
    if spec is None:
        raise ValueError("spec must be a JSON path or a dict")
    return _worker("erp_windows", spec)


@_public
def inspect(data_dir: str | os.PathLike) -> dict:
    """Facts about a data folder before writing a spec (``erp_plot.py inspect``): groups and subject counts,
    conditions and trial counts, channels, montage, time range, sampling rate, baseline, filter, metadata."""
    return _worker("inspect", Path(data_dir))


@_public
def microstate(spec: Spec, show: Show = True) -> list[Path]:
    """Microstate figures from saved templates (``microstate_plot.py plot``).

    ``figure``: "states" (template maps + butterfly/GFP + segmentation ribbon per condition),
    "by-K" (one template row per K) or "compare" (same-K template rows). Draws only: templates are read,
    never re-fitted. Spec keys: ``brain-plot/references/microstate.md``. Returns the PNG paths.
    """
    return _plot("microstate", spec, show)


@_public
def tfr(spec: Spec, show: Show = True) -> list[Path]:
    """Time-frequency figures: power (dB) or ITC per condition over an ROI (``tfr_plot.py plot``).
    Spec keys: ``brain-plot/references/tfr.md``. Returns the PNG paths."""
    return _plot("tfr", spec, show)


@_public
def cluster(spec: Spec, show: Show = True) -> list[Path]:
    """Figures of a saved cluster-permutation run (``cluster_plot.py plot``), ``layout`` "columns" or "waves".
    Computes no statistics. Spec keys: ``brain-plot/references/cluster.md``. Returns the PNG paths."""
    return _plot("cluster", spec, show)


@_public
def source(spec: Spec, show: Show = True, subjects_dir=None, src=None, bem=None, fwd=None) -> list[Path]:
    """Source maps (dSPM / sLORETA / eLORETA on fsaverage) per window or time point (``source_plot.py plot``).
    Needs ``pyvista`` (``pip install -e ".[source]"``) and local fsaverage. Precomputed
    ``src``, ``bem``, and ``fwd`` accept FIF paths or MNE objects (transported through temporary FIF files).
    To preserve custom orientation, use MNE’s original forward solution; FIF stores that solution. Spec keys: ``brain-plot/references/source.md``. Returns the PNG paths."""
    return _plot("source", spec, show, subjects_dir=subjects_dir, src=src, bem=bem, fwd=fwd)


@_public
def behavior(spec: Spec, show: Show = True) -> list[Path]:
    """Behaviour figures from a table (raincloud, box, bar, line, density, correlation)
    (``behavior_plot.py plot``). Returns the PNG paths."""
    return _plot("behavior", spec, show)


@_public
def erp_image(spec: Spec, show: Show = True) -> list[Path]:
    """Single-trial ERP image (trials x time, optional sorting and bottom ERP) (``erp_image_plot.py plot``).
    Returns the PNG paths."""
    return _plot("erp_image", spec, show)


@_public
def conn(spec: Spec, show: Show = True) -> list[Path]:
    """Connectivity matrix or circle plot (``conn_plot.py plot``). Returns the PNG paths."""
    return _plot("conn", spec, show)


@_public
def distribution(spec: Spec, show: Show = True) -> list[Path]:
    """Distribution figure (ECDF, paired, agreement, QQ, quantile shift) (``distribution_plot.py``). Returns the PNG paths."""
    return _plot("distribution", spec, show)


@_public
def grammar(spec: Spec, show: Show = True) -> list[Path]:
    """Declarative grammar-of-graphics figure (``grammar_plot.py plot``). Returns the PNG paths."""
    return _plot("grammar", spec, show)


@_public
def neuro_map(spec: Spec, show: Show = True) -> list[Path]:
    """Neuroimaging map figure (slice, glass brain, surface, connectome) (``neuro_map_plot.py plot``). Returns the PNG paths."""
    return _plot("neuro_map", spec, show)


@_public
def sequence(spec: Spec, show: Show = True) -> list[Path]:
    """State sequence figure (transitions, scanpath, occupancy, dwell) (``sequence_plot.py``). Returns the PNG paths."""
    return _plot("sequence", spec, show)


@_public
def stats(spec: Spec, show: Show = True) -> list[Path]:
    """Statistical summary figure (paired, scatter, forest) (``stats_plot.py plot``). Returns the PNG paths."""
    return _plot("stats", spec, show)


@_public
def psd(spec: Spec, show: Show = True) -> list[Path]:
    """Power spectral density figure with optional band topomaps (``psd_plot.py plot``). Returns the PNG paths."""
    return _plot("psd", spec, show)


@_public
def mvpa(spec: Spec, show: Show = True) -> list[Path]:
    """MVPA decoding time-course and/or temporal generalization figure (``mvpa_plot.py plot``). Returns the PNG paths."""
    return _plot("mvpa", spec, show)


@_public
def compose(spec: Spec, show: Show = True) -> list[Path]:
    """Multi-panel figure from a Figure Contract v2.0 spec (``brain_plot.py plot``). The spec is validated
    first; problems raise :class:`BrainPlotError` listing every error. Returns the PNG paths."""
    return _plot("compose", spec, show)


@_public
def check_env() -> None:
    """Print Python and package versions, fonts and missing requirements."""
    _worker("check_env")
