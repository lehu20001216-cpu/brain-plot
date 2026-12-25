"""Figure names of every domain namespace, and what each old name is called now.

One word is a single figure. Words joined by ``_`` are a combined figure, main panel first, and every word is itself
the name of a single figure. The same single figure laid out by time, band or electrode keeps its name (``by=``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import sys
from typing import Any
import warnings

__all__ = [
    "FIGURES",
    "OLD_FUNCTIONS",
    "OLD_KINDS",
    "caller_level",
    "figure_getattr",
    "loaded_for_figure",
    "single_names",
    "validate_kind",
    "warn_renamed",
]

FIGURES: dict[str, tuple[str, ...]] = {
    "erp": (
        "waveform",
        "difference",
        "butterfly",
        "gfp",
        "erpimage",
        "waveform_topomap",
        "waveform_topomap_bar",
        "butterfly_topomap",
        "erpimage_waveform",
    ),
    "topo": ("topomap", "electrodes"),
    "tfr": ("tfr", "psd", "tfr_topomap", "waveform_tfr"),
    "microstate": (
        "templates",
        "ribbon",
        "share",
        "coverage",
        "transitions",
        "gfp",
        "tanova",
        "templates_butterfly_ribbon",
        "templates_gfp",
        "tanova_gfp_topomap",
    ),
    "decoding": ("decoding", "generalization", "confusion"),
    "stats": (
        "raster",
        "topomap",
        "null",
        "timecourse",
        "heatmap",
        "forest",
        "scatter",
        "sweep",
        "connectivity",
        "network",
        "connectogram",
        "raster_topomap",
        "topomap_waveform",
    ),
    "behavior": (
        "raincloud",
        "box",
        "violin",
        "bar",
        "points",
        "paired",
        "interaction",
        "histogram",
        "ecdf",
        "qq",
        "quantiles",
    ),
    "eye": ("scanpath", "fixations", "position", "saccades", "pupil", "looks", "dwell", "regions"),
    "source": ("cortex", "ortho", "slice", "glassbrain", "envelope", "traces", "envelope_waveform"),
    "ica": ("topomap", "topomap_erpimage_psd_variance"),
}

# Drawn only as a panel inside a combined figure
PANEL_ONLY = ("variance",)

# old kind -> (figure, options that make it draw what the old kind drew); "domain.figure" when the figure moved
OLD_KINDS: dict[str, dict[str, tuple[str, dict[str, Any]]]] = {
    "eye": {},
    "erp": {
        "image": ("erpimage_waveform", {}),
        "topo_grid": ("waveform", {"by": "electrode"}),
        "joint": ("butterfly_topomap", {}),
        "combo": ("waveform_topomap", {}),
    },
    "topo": {
        "auto": ("topomap", {}),
        "single": ("topomap", {}),
        "template": ("topomap", {}),
        "table": ("topomap", {}),
        "row": ("topomap", {"by": "time"}),
        "psd": ("topomap", {"by": "band"}),
        "uncertainty": ("topomap", {"error": "se"}),
    },
    "tfr": {
        "power": ("tfr", {}),
        "itc": ("tfr", {"measure": "itc"}),
        "aperiodic": ("psd", {"aperiodic": True}),
        "joint": ("tfr_topomap", {}),
        "topo_grid": ("tfr", {"by": "electrode"}),
        "cluster": ("stats.raster", {}),
    },
    "microstate": {
        "butterfly": ("erp.butterfly", {}),
        "sequence": ("ribbon", {}),
        "raster": ("ribbon", {"by": "subject"}),
        "occupancy": ("coverage", {}),
        "states": ("templates_butterfly_ribbon", {}),
    },
    "decoding": {
        "timecourse": ("decoding", {}),
        "conn": ("stats.connectivity", {}),
        "connectivity": ("stats.connectivity", {}),
        "circle": ("stats.connectogram", {}),
        "network": ("stats.network", {}),
    },
    "stats": {
        "cluster": ("raster", {}),
        "cluster_topomap": ("topomap", {}),
        "curve": ("sweep", {}),
        "conn": ("connectivity", {}),
        "matrix": ("connectivity", {}),
        "circle": ("connectogram", {}),
        "distribution": ("ecdf", {}),
        "hist": ("histogram", {}),
    },
    "behavior": {
        "point_ci": ("points", {}),
        "paired_points": ("paired", {"ci": True}),
        "distribution": ("ecdf", {}),
        "hist": ("histogram", {}),
        "correlation": ("scatter", {}),
    },
    "source": {
        "timecourse": ("traces", {}),
        "neuro_map": ("slice", {}),
        "glass_brain": ("glassbrain", {}),
        "3d": ("cortex", {}),
        "cortical": ("cortex", {}),
    },
    "ica": {
        "components": ("topomap", {}),
        "properties": ("topomap_erpimage_psd_variance", {}),
    },
}

# Old functions whose arguments differ from ``plot(kind=...)``: name -> (what to use now, attribute that still draws it)
OLD_FUNCTIONS: dict[str, dict[str, tuple[str, str]]] = {
    "erp": {
        "combo": ("bp.erp.waveform_topomap(...)", "waveform_topomap"),
        "rt_image": ("bp.erp.erpimage_waveform(..., sort_by='RT')", "_rt_image"),
    },
    "topo": {
        "template": ("bp.topo.topomap(ax, ...)", "_template"),
        "table": ("bp.topo.topomap(..., components=...)", "_table"),
        "timeseries": ("bp.topo.topomap(..., times=...)", "_timeseries"),
        "hop_gif": ("bp.topo.topomap(..., method='hop', gif=...)", "_hop_gif"),
        "animate": ("bp.erp.waveform_topomap(..., gif=...)", "_animate"),
    },
    "tfr": {"erp_tfr": ("bp.tfr.waveform_tfr(...)", "waveform_tfr")},
    "microstate": {
        "states": ("bp.microstate.templates_butterfly_ribbon(...)", "templates_butterfly_ribbon"),
        "compare_grid": ("bp.microstate.templates_gfp(...)", "templates_gfp"),
    },
    "stats": {"cluster_summary": ("bp.stats.raster_topomap(...)", "raster_topomap")},
    "source": {"wave": ("bp.source.envelope_waveform(...)", "envelope_waveform")},
    "ica": {"components": ("bp.ica.topomap(...)", "topomap")},
}

# Aliases kept for good: MNE users look for these two, and "auto" is the default choice, not a figure
QUIET = {("erp", "joint"), ("ica", "properties"), ("topo", "auto")}


def single_names() -> set[str]:
    """Names of all single figures; combined names are built from these words only."""
    return {n for names in FIGURES.values() for n in names if "_" not in n} | set(PANEL_ONLY)


def caller_level() -> int:
    """Stack level of the first frame outside ``brainplot``."""
    level, frame = 2, sys._getframe(1)
    while frame.f_back is not None and frame.f_globals.get("__name__", "").split(".")[0] == "brainplot":
        level, frame = level + 1, frame.f_back
    return level


def warn_renamed(old: str, new: str) -> None:
    """Tell the caller outside brainplot what ``old`` is called now."""
    warnings.warn(f"{old} is now {new}; the old name still works.", FutureWarning, stacklevel=caller_level())


def validate_kind(
    kind: Any,
    allowed: Iterable[str],
    domain: str,
    kwargs: dict[str, Any] | None = None,
    *,
    old_means: Mapping[str, str] | None = None,
) -> str:
    """Return the figure name for ``kind``; an old kind warns, and its options are added to ``kwargs``.

    ``old_means`` overrides the figure an old kind stands for when that depends on the data.
    """
    allowed_tuple = tuple(allowed)
    if isinstance(kind, str):
        if kind in allowed_tuple:
            return kind
        if (domain, kind) == ("tfr", "psd_topomap"):  # reads as spectrum + maps now, so it cannot stay an alias
            raise ValueError(
                "kind='psd_topomap' drew band-power maps only; use bp.topo.topomap(spectrum, by='band', ...) for them."
            )
        if kind in OLD_KINDS[domain]:
            new, options = OLD_KINDS[domain][kind]
            new = (old_means or {}).get(kind, new)
            if kwargs is not None:
                for key, value in options.items():
                    kwargs.setdefault(key, value)
            if (domain, kind) not in QUIET:
                where, name = new.split(".") if "." in new else (domain, new)
                shown = "".join(f", {k}={v!r}" for k, v in options.items())
                warn_renamed(f"bp.{domain} {kind!r}", f"bp.{where}.{name}(...{shown})")
            return new
    opts = ", ".join(repr(k) for k in allowed_tuple)
    raise ValueError(f"Unsupported kind={kind!r} for brainplot.{domain}.plot(); expected one of {opts}.")


from ._handoff import loaded_for_figure


def figure_getattr(module_name: str) -> Callable[[str], Any]:
    """Module ``__getattr__`` that offers every figure of the domain as a function, old names included."""
    from ._panels import panel_maker
    from ._design import designed

    domain = module_name.rsplit(".", 1)[-1]
    sys.modules[module_name].plot = designed(sys.modules[module_name].plot, domain)
    sys.modules[module_name].__dir__ = lambda: sorted(
        {*getattr(sys.modules[module_name], "__all__", ()), *FIGURES[domain]}
    )

    def __getattr__(name: str) -> Any:
        module, own = sys.modules[module_name], None
        if name in OLD_FUNCTIONS.get(domain, {}):
            new, target = OLD_FUNCTIONS[domain][name]

            def draw(*args: Any, **kwargs: Any) -> Any:
                warn_renamed(f"bp.{domain}.{name}()", new)
                return getattr(module, target)(*args, **kwargs)

        elif own := vars(module).get(f"_draw_{name}"):  # takes more than the data by place

            def draw(*args: Any, **kwargs: Any) -> Any:
                c_args, c_kw = loaded_for_figure(args, kwargs, domain, name)
                return designed(own, domain, name)(*c_args, **c_kw)

        elif name in getattr(module, f"_{domain.upper()}_KINDS") or name in OLD_KINDS[domain]:

            def draw(*args: Any, **kwargs: Any) -> Any:
                c_args, c_kw = loaded_for_figure(args, kwargs, domain, name)
                return module.plot(*c_args, kind=name, **c_kw)

        else:
            raise AttributeError(f"module {module_name!r} has no attribute {name!r}")
        draw.__name__, draw.__qualname__, draw.__module__ = name, name, module_name
        draw.panel = panel_maker(f"{domain}.{name}", draw)
        draw.__doc__ = f"Same as ``bp.{domain}.plot(..., kind={name!r})``."
        if name in FIGURES[domain]:
            from ._signature import PLAIN_FIGURES, describe, describe_plain, entry

            if figure := entry(domain, name):
                describe(draw, figure, own or module.plot)
            elif f"{domain}.{name}" in PLAIN_FIGURES:
                describe_plain(draw, domain, name)
            setattr(module, name, draw)  # the same function every time
        return draw

    return __getattr__
