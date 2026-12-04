"""brainplot: import the brain-plot figure scripts like a library.

    import brainplot as bp

    bp.erp("specs/p3_combo.json")            # ERP waveforms + topographies
    bp.microstate(spec_dict)                 # templates + butterfly/GFP + segmentation
    bp.tfr(...), bp.cluster(...), bp.source(...), bp.behavior(...), bp.erp_image(...), bp.compose(...)

Every plotting function takes the same JSON spec as the matching command-line script
(``python brain-plot/erp_plot.py plot spec.json``), either as a path to the JSON file or as a dict.
It writes the usual PNG/SVG + ``_caption.md`` + ``_run.json`` files, shows the PNGs inline when called
from Jupyter / VS Code notebooks, and returns the list of PNG paths it wrote.

This module is a thin wrapper: the drawing code lives unchanged in the ``brain-plot/`` scripts.
Differences from running the scripts directly, all to make notebook use safe:

* errors raise :class:`BrainPlotError` instead of exiting the interpreter;
* importing does not switch your matplotlib backend to Agg, and the scripts' style changes
  (``rcParams``) are undone after each call, so your own mne/matplotlib figures look as before;
* heavy or optional dependencies (pyvista for source maps) load only when the function needs them.
"""
from __future__ import annotations

import contextlib
import copy
import importlib
import importlib.util
import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Union

__version__ = "3.0.0"

__all__ = [
    "BrainPlotError",
    "erp", "erp_explore", "erp_windows", "inspect",
    "microstate", "tfr", "cluster", "source",
    "behavior", "erp_image", "compose",
    "check_env", "scripts_dir",
]

Spec = Union[str, os.PathLike, dict]
Show = Union[bool, int]

#: Display width (pixels) of figures shown inline in notebooks; the files on disk keep their full 600 dpi.
SHOW_WIDTH = 800

_MODULES = ("erp_plot", "microstate_plot", "tfr_plot", "cluster_plot", "source_plot", "brain_plot",
            "behavior_plot", "erp_image_plot", "brain_style", "brain_qa", "brain_adapters", "grammar_plot",
            "neuro_map_plot", "stats_plot", "conn_plot", "besa_to_run", "check_env")


class BrainPlotError(RuntimeError):
    """A spec or data problem that the brain-plot scripts refuse to draw (their ``ERROR: ...`` message)."""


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


def _module(name: str):
    """Import one script as a module (the scripts import each other by bare name, so their folder goes on sys.path)."""
    if name in sys.modules:
        return sys.modules[name]
    folder = str(scripts_dir())
    if folder not in sys.path:
        sys.path.insert(0, folder)
    with _agg_backend():  # the scripts call matplotlib.use("Agg") at import; the notebook keeps its own backend
        return importlib.import_module(name)


@contextlib.contextmanager
def _agg_backend():
    """Run on the Agg backend (the scripts measure text with Agg renderers), then restore the caller's backend."""
    import matplotlib
    import matplotlib.pyplot as plt
    before = matplotlib.get_backend()
    if before.lower() != "agg":
        plt.switch_backend("agg")
    try:
        yield
    finally:
        if matplotlib.get_backend() != before:
            plt.switch_backend(before)


def __getattr__(name: str):
    """``bp.erp_plot``, ``bp.microstate_plot`` ...: the underlying script modules, for advanced use."""
    if name in _MODULES:
        return _module(name)
    raise AttributeError(f"module 'brainplot' has no attribute {name!r}")


# ---------- running a script function safely ----------
def _load(spec: Spec, reader=None) -> tuple[dict, Path]:
    """(spec dict, base folder). A path is read like the CLI does (relative data paths = relative to the JSON);
    a dict is copied, and its relative paths are relative to the current working directory."""
    if isinstance(spec, dict):
        return copy.deepcopy(spec), Path.cwd()
    path = Path(spec)
    if not path.exists():
        raise FileNotFoundError(f"spec file not found: {path}")
    if reader is not None:
        return reader(path), path.parent
    return json.loads(path.read_text(encoding="utf8")), path.parent


def _run(func, *args, **kwargs) -> tuple[Any, list[Path]]:
    """Call a script function: SystemExit -> BrainPlotError, rcParams restored, PNG files written are collected."""
    import matplotlib
    from matplotlib.figure import Figure

    written: list[Path] = []
    original = Figure.savefig

    def recording_savefig(self, fname, *a, **kw):
        result = original(self, fname, *a, **kw)
        if isinstance(fname, (str, os.PathLike)) and str(fname).lower().endswith(".png"):
            written.append(Path(fname))
        return result

    Figure.savefig = recording_savefig
    try:
        with _agg_backend(), matplotlib.rc_context():
            result = func(*args, **kwargs)
    except SystemExit as e:
        if e.code in (None, 0):
            result = None
        else:
            raise BrainPlotError(str(e.code).removeprefix("ERROR: ")) from None
    finally:
        Figure.savefig = original
    pngs = list(dict.fromkeys(p.resolve() for p in written if p.exists()))
    return result, pngs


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


def _plot(module: str, func: str, spec: Spec, show: Show, reader: str | None = None,
          base_dir: bool = False, **extra) -> list[Path]:
    mod = _module(module)
    read = getattr(_module("microstate_plot" if reader == "microstate" else "erp_plot"),
                   "read_microstate_spec" if reader == "microstate" else "read_spec") if reader else None
    s, base = _load(spec, read)
    kw = dict(extra)
    if base_dir:
        kw["base_dir"] = base
    _, pngs = _run(getattr(mod, func), s, **kw)
    _show(pngs, show)
    return pngs


# ---------- public API ----------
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
    return _plot("erp_plot", "plot", spec, show, reader="erp")


def erp_explore(spec: Spec, show: Show = True) -> list[Path]:
    """Overview before windows are chosen: 3 x 3 channel waveform grid and condition x component maps
    (``erp_plot.py explore``). Same spec as :func:`erp`. Returns the PNG paths."""
    return _plot("erp_plot", "explore", spec, show, reader="erp")


def erp_windows(spec: Spec) -> list[dict]:
    """Heuristic candidate component windows (``erp_plot.py windows``); prints the report and returns the
    candidates as a list of dicts. Suggestions only: you choose the final windows."""
    mod = _module("erp_plot")
    s, _ = _load(spec, mod.read_spec)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            _run(mod.windows, s)
    finally:
        print(buf.getvalue(), end="")
    for line in buf.getvalue().splitlines():
        if line.startswith("WINDOWS_JSON "):
            return json.loads(line[len("WINDOWS_JSON "):])
    return []


def inspect(data_dir: str | os.PathLike) -> dict:
    """Facts about a data folder before writing a spec (``erp_plot.py inspect``): groups and subject counts,
    conditions and trial counts, channels, montage, time range, sampling rate, baseline, filter, metadata."""
    mod = _module("erp_plot")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _run(mod.inspect, str(data_dir))
    return json.loads(buf.getvalue())


def microstate(spec: Spec, show: Show = True) -> list[Path]:
    """Microstate figures from saved templates (``microstate_plot.py plot``).

    ``figure``: "states" (template maps + butterfly/GFP + segmentation ribbon per condition),
    "by-K" (one template row per K) or "compare" (same-K template rows). Draws only: templates are read,
    never re-fitted. Spec keys: ``brain-plot/references/microstate.md``. Returns the PNG paths.
    """
    return _plot("microstate_plot", "plot", spec, show, reader="microstate")


def tfr(spec: Spec, show: Show = True) -> list[Path]:
    """Time-frequency figures: power (dB) or ITC per condition over an ROI (``tfr_plot.py plot``).
    Spec keys: ``brain-plot/references/tfr.md``. Returns the PNG paths."""
    return _plot("tfr_plot", "plot", spec, show, reader="erp")


def cluster(spec: Spec, show: Show = True) -> list[Path]:
    """Figures of a saved cluster-permutation run (``cluster_plot.py plot``), ``layout`` "columns" or "waves".
    Computes no statistics. Spec keys: ``brain-plot/references/cluster.md``. Returns the PNG paths."""
    return _plot("cluster_plot", "plot", spec, show, reader="erp")


def source(spec: Spec, show: Show = True, subjects_dir=None, src=None, bem=None, fwd=None) -> list[Path]:
    """Source maps (dSPM / sLORETA / eLORETA on fsaverage) per window or time point (``source_plot.py plot``).
    Needs ``pyvista`` (``pip install -e .[source]``). Precomputed ``src`` / ``bem`` / ``fwd`` can be passed
    to skip recomputation. Spec keys: ``brain-plot/references/source.md``. Returns the PNG paths."""
    return _plot("source_plot", "plot", spec, show, reader="erp",
                 subjects_dir=subjects_dir, src=src, bem=bem, fwd=fwd)


def behavior(spec: Spec, show: Show = True) -> list[Path]:
    """Behaviour figures from a table (raincloud, box, bar, line, density, correlation)
    (``behavior_plot.py plot``). Returns the PNG paths."""
    return _plot("behavior_plot", "plot_behavior", spec, show, base_dir=True)


def erp_image(spec: Spec, show: Show = True) -> list[Path]:
    """Single-trial ERP image (trials x time, optional sorting and bottom ERP) (``erp_image_plot.py plot``).
    Returns the PNG paths."""
    return _plot("erp_image_plot", "plot_erp_image", spec, show, base_dir=True)


def compose(spec: Spec, show: Show = True) -> list[Path]:
    """Multi-panel figure from a Figure Contract v2.0 spec (``brain_plot.py plot``). The spec is validated
    first; problems raise :class:`BrainPlotError` listing every error. Returns the PNG paths."""
    mod = _module("brain_plot")
    s, base = _load(spec)
    errs = mod.validate_contract(s, base_dir=base)
    if errs:
        raise BrainPlotError("invalid spec:\n  " + "\n  ".join(errs))
    _, pngs = _run(mod.compose_figure, s, base_dir=base)
    _show(pngs, show)
    return pngs


def check_env() -> None:
    """Print Python and package versions, font availability, and "OK" or what to install."""
    _run(_module("check_env").main)
