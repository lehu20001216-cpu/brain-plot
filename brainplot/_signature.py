"""Signature and help text of the figures whose parts can be styled, put together from the renderers and the parts table.

Nothing is listed by hand but the few arguments the public function handles itself, so ``help()``, the editor (through
the ``.pyi`` files of ``scripts/build_stubs.py``) and the check for unknown names cannot drift from the code.
"""

from __future__ import annotations

import inspect
from importlib import import_module
from textwrap import fill
from typing import Any

from ._auto import AUTO, OF_VALUES
from ._design import ARGS, design_args
from ._display import Display
from ._docs import figure_doc
from ._parts import OLD_ARGS, PARTS, flat_names, useless_style
from ._pipeline import POST_PLOT_KEYS, STYLE_OVERRIDE_KEYS

# figure, or domain.figure where a name means something else there:
# (module, renderers, arguments the public function handles itself)
_FIGURES: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "waveform": (
        "waveform",
        ("plot_erp_waveform",),
        ("by", "average_ref", "force", "stat_test", "alpha"),
    ),
    "topomap": (
        "topomap",
        ("plot_topomap", "plot_topomap_row"),
        (
            "by",
            "components",
            "bands",
            "uncertainty",
            "error",
            "method",
            "quantity",
            "diameter_mm",
            "windows",
            "difference",
        ),
    ),
    "points": ("modalities", ("plot_behavior",), ()),
    "waveform_topomap": ("presets", ("plot_erp_combo",), ("gif", "labels")),
    "waveform_topomap_bar": ("presets", ("plot_erp_combo_bar",), ("labels",)),
}
_CONN = ("modalities", ("plot_conn",), ())
_LINES = ("group_panels", ("plot_timecourse",), ())
_SPREAD = ("modalities", ("plot_distribution",), ())
_TWO = ("modalities", ("plot_stats",), ("annotate_stats", "nonparametric"))
_FIGURES |= {
    **dict.fromkeys(("interaction", "raincloud", "box", "violin", "bar"), _FIGURES["points"]),
    "paired": ("modalities", ("plot_behavior",), ("annotate_stats", "nonparametric")),
    **dict.fromkeys(("histogram", "ecdf", "qq"), _SPREAD),
    "difference": ("group_panels", ("plot_timecourse",), ("picks", "combine", "unit", "labels")),
    "gfp": ("group_panels", ("plot_timecourse",), ("unit", "labels")),
    **dict.fromkeys(("timecourse", "tanova", "pupil"), _LINES),
    "quantiles": ("group_panels", ("plot_timecourse",), ("x", "y", "subject", "hue", "order")),
    **{k: ("eye", (f"plot_{k}",), ()) for k in ("scanpath", "fixations", "position", "saccades", "looks")},
    **dict.fromkeys(("scatter", "forest"), _TWO),
    "butterfly": ("microstate", ("plot_butterfly",), ()),
    "erpimage": ("modalities", ("plot_erp_image",), ()),
    "tfr": ("spectral", ("plot_tfr",), ("by", "info", "baseline", "mode", "force", "alpha", "quantity")),
    "psd": ("spectral", ("plot_psd",), ("freqs", "aperiodic", "fit_range", "fits", "combine", "picks")),
    "microstate.gfp": (
        "microstate",
        ("plot_gfp",),
        ("templates", "sfreq", "min_ms", "smooth_window", "smooth_lambda", "polarity_sensitive", "average_ref"),
    ),
    "templates": (".microstate", ("_templates",), ()),
    "ribbon": ("modalities", ("plot_sequence",), ("by", "groups")),
    **dict.fromkeys(("coverage", "transitions"), ("modalities", ("plot_sequence",), ())),
    "share": ("summary", ("plot_state_share",), ()),
    "decoding": ("decoding", ("plot_mvpa_timecourse",), ("stat_test", "alpha")),
    "generalization": ("decoding", ("plot_mvpa_generalization",), ("alpha",)),
    "confusion": ("summary", ("plot_heatmap",), ("labels", "metric")),
    "raster": ("spectral", ("plot_cluster_raster",), ("info", "stat_method", "alpha", "mask_window", "quantity")),
    "null": ("group_panels", ("plot_null",), ()),
    "heatmap": ("summary", ("plot_heatmap",), ("quantity",)),
    "sweep": ("summary", ("plot_curve",), ()),
    "network": ("group_panels", ("plot_network",), ("quantity",)),
    **dict.fromkeys(("connectivity", "connectogram"), _CONN),
    **dict.fromkeys(("envelope", "traces"), ("modalities", ("plot_source",), ())),
    "slice": ("modalities", ("plot_neuro_map",), ("colorbar_label",)),
}
_FIGURES |= {
    "butterfly_topomap": ("joint", ("plot_erp_joint",), ()),
    "erpimage_waveform": ("modalities", ("plot_erp_image",), ("erp_split", "ci", "colors")),
    "waveform_tfr": ("presets", ("plot_erp_tfr",), ()),
    "tfr_topomap": ("spectral", ("plot_tfr_joint",), ("baseline", "mode", "force")),
    "raster_topomap": ("presets", ("plot_cluster_summary",), ()),
    "topomap_waveform": ("cluster_layouts", ("plot_cluster_waves",), ("conditions",)),
    "envelope_waveform": ("presets", ("plot_source_wave",), ()),
    "templates_butterfly_ribbon": ("presets", ("plot_microstate_states",), ()),
    "templates_gfp": ("presets", ("plot_microstate_compare_grid",), ()),
    "tanova_gfp_topomap": ("presets", ("plot_tanova_combo",), ()),
    "topomap_erpimage_psd_variance": (".ica", ("_draw_topomap_erpimage_psd_variance",), ()),
}
_SAME = {"dwell": "points", "regions": "interaction"}  # drawn as these
_NO_PARTS = {"stats.topomap", "ica.topomap"}  # share a name with bp.topo.topomap but take other arguments
# Arguments a renderer shares with other figures but which this figure refuses or ignores: not in its help.
_NOT_HERE: dict[str, set[str]] = {
    "raincloud": {"show_points"},
    "paired": {"show_points"},
    "violin": {"show_points"},
    "coverage": {"times", "vlim", "time_unit", "row_labels", "show_state_labels", "bar_height", "self_transitions"},
    "transitions": {
        "times",
        "time_unit",
        "row_labels",
        "show_state_labels",
        "bar_height",
        "colors",
        "grayscale",
        "hatch",
    },
    "ribbon": {"vlim", "self_transitions"},
    "confusion": {"metric"},
    "envelope": {"colors", "labels"},
    "scatter": {"labels", "ci", "reference"},
    "forest": {"colors", "x", "y", "hue", "annotate_stats", "nonparametric"},
    "connectivity": {
        "top_k",
        "n_lines",
        "bundling",
        "node_groups",
        "node_colors",
        "node_angles",
        "symmetrize",
    },
    "erpimage_waveform": {"cax"},
    "tfr": {"values"},
    "tfr_topomap": {"values"},
}
_INTERNAL = {"data", "counts", "kind", "compose", "kwargs", "baseline_mode", "row_middle_mm"}
_KEYWORD = inspect.Parameter.KEYWORD_ONLY

# Figures that have no entry in _FIGURES (so designed() leaves them alone) yet deserve a real signature and help text.
PLAIN_FIGURES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "stats.topomap": (".stats", "_plot_cluster_topomap_impl", ("title", "caption", "save", "size_mm")),
    "source.cortex": ("source_3d", "plot_source_3d", ("title", "caption", "save", "size_mm")),
    "source.ortho": ("modalities", "plot_ortho_map", ("title", "caption", "save", "size_mm")),
    "source.glassbrain": ("modalities", "plot_glass_brain_map", ("title", "caption", "save", "size_mm")),
    "topo.electrodes": (".topo", "_draw_electrodes", ("title", "caption", "save", "size_mm")),
}
_PLAIN_SKIP = frozenset({"stat_res", "active", "post_opts", "renderer", "clusters", "compose"})
_OUTER_DOC: dict[str, str] = {
    "title": "title : str | None, optional\n    Optional figure title.",
    "caption": "caption : str | None, optional\n    Override the automatic figure caption.",
    "save": "save : str | Path | dict | None, optional\n    Write the figure to a file immediately after drawing.",
    "size_mm": "size_mm : sequence of float | None, optional\n    Physical figure size ``(width, height)`` in millimetres.",
}


def entry(domain: str, name: str) -> str | None:
    """The key of ``bp.<domain>.<name>`` in the tables here and in ``_parts``; None if it has no parts to style."""
    name = _SAME.get(name, name)
    key = f"{domain}.{name}"
    return key if key in _FIGURES else name if name in _FIGURES and key not in _NO_PARTS else None


def _renderers(figure: str) -> list[Any]:
    module, names, _ = _FIGURES[figure]
    return [getattr(import_module(f".{module}", "brainplot._render"), name) for name in names]


def takes(figure: str) -> dict[str, Any]:
    """The arguments of ``figure`` other than those of its parts, with their defaults."""
    out: dict[str, Any] = {}
    for renderer in _renderers(figure):
        for p in inspect.signature(renderer).parameters.values():
            out.setdefault(p.name, None if p.default is p.empty else p.default)
    return {**out, **dict.fromkeys(_FIGURES[figure][2])}


def arguments(figure: str) -> set[str]:
    """Every name that means something to the figure."""
    return {*takes(figure), *signature(figure, []).parameters, "subject"}


_CORE_WHOLE = (
    "invert_y",
    "cmap",
    "style",
    "style_mode",
    "size_mm",
    "title",
    "xlabel",
    "ylabel",
    "xlim",
    "ylim",
    "caption",
    "save",
    "ax",
    "parts",
)

# Common MNE-aligned parameter order (followed by any remaining figure-specific parameters).
_COMMON_ORDER = (
    "picks",
    "combine",
    "times",
    "windows",
    "mask_window",
    "mask_title",
    "ci",
    "mask",
    "alpha",
    "vlim",
    "cmap",
    "unit",
    "time_unit",
    "baseline",
    "mode",
    "measure",
    "db",
    "fmin",
    "fmax",
    "xscale",
    "bands",
    "freqs",
    "info",
    "ch_names",
    "sensors",
    "names",
    "colors",
    "labels",
    "invert_y",
    "average",
    "by",
    "style",
)

_PARAM_TYPES: dict[str, str] = {
    "picks": "str | int | builtins.slice | Sequence[str | int] | Mapping[str, str | Sequence[str]] | np.ndarray | None",
    "combine": "Literal['mean', 'median'] | bool | None",
    "times": "float | Sequence[float] | ArrayLike | None",
    "windows": "tuple[Any, ...] | Sequence[tuple[Any, ...]] | None",
    "mask_window": "tuple[float, float] | Sequence[tuple[float, float]] | None",
    "mask_title": "str | Sequence[str] | None",
    "ci": "bool | float | Literal['se'] | ArrayLike | None",
    "mask": "ArrayLike | tuple[Any, ...] | Sequence[tuple[float, float]] | None",
    "alpha": "float | None",
    "vlim": "Sequence[float | None] | None",
    "xlim": "Sequence[float] | None",
    "ylim": "Sequence[float] | None",
    "size_mm": "Literal['single', 'double'] | Sequence[float] | None",
    "cmap": "str | Colormap | None",
    "unit": "str | None",
    "time_unit": "Literal['ms', 's']",
    "baseline": "tuple[float | None, float | None] | None",
    "mode": "Literal['mean', 'ratio', 'logratio', 'percent', 'zscore', 'zlogratio'] | None",
    "measure": "Literal['power', 'itc']",
    "db": "bool",
    "fmin": "float | None",
    "fmax": "float | None",
    "xscale": "Literal['linear', 'log']",
    "bands": "bool | Mapping[str, tuple[float, float]] | Sequence[tuple[str, float, float]] | None",
    "freqs": "ArrayLike | None",
    "info": "mne.Info | None",
    "ch_names": "Sequence[str] | None",
    "sensors": "bool | str | None",
    "names": "bool | Sequence[str] | None",
    "colors": "Sequence[Any] | Mapping[str, Any] | None",
    "labels": "str | Sequence[str] | Mapping[str, str] | ArrayLike | None",
    "ch_type": "str | None",
    "average": "float | None",
    "sigma": "float | None",
    "sfreq": "float | None",
    "min_ms": "float | None",
    "min_peak_distance_ms": "float | None",
    "smooth_window": "int | None",
    "smooth_lambda": "float | None",
    "diameter_mm": "float | None",
    "fill_alpha": "float | None",
    "butterfly_alpha": "float | None",
    "butterfly_lw": "float | None",
    "invert_y": "bool | None",
    "average_ref": "bool | None",
    "force": "bool | None",
    "normalize": "bool | None",
    "spatial_colors": "bool | None",
    "aperiodic": "bool | None",
    "difference": "bool | None",
    "dash_redundancy": "bool | None",
    "show_butterfly": "bool | None",
    "show_dividers": "bool | None",
    "grayscale": "bool | None",
    "hatch": "bool | None",
    "polarity_sensitive": "bool | None",
    "annotate_stats": "bool | None",
    "nonparametric": "bool | None",
    "stat_test": "bool | str | None",
    "stat_method": "str | None",
    "by": "str | None",
    "style": "str | Any | None",
    "style_mode": "Literal['house', 'fidelity'] | None",
    "title": "str | None",
    "xlabel": "str | None",
    "ylabel": "str | None",
    "caption": "str | None",
    "save": "str | Path | dict[str, Any] | None",
    "group_label": "str | None",
    "roi_label": "bool | str | None",
    "band_label": "str | None",
    "label": "str | None",
    "row_label": "str | None",
    "group_title": "str | None",
    "quantity": "str | None",
    "ax": "Axes | None",
    "cax": "Axes | None",
    "subfig": "SubFigure | None",
    "parts": "Mapping[str, Any] | None",
    "hue": "str | Sequence[str] | None",
    "split": "str | int | Sequence[str | int] | None",
    "factors": "Sequence[str] | None",
    "within": "bool | str | Sequence[str] | None",
    "cond_labels": "Mapping[str, str] | None",
    "state_order": "Sequence[str] | None",
    "state_colors": "Sequence[str] | Mapping[str, str] | None",
    "state_labels": "Sequence[str] | None",
    "blocks": "Sequence[str] | None",
    "fit_range": "tuple[float, float] | None",
    "fits": "Mapping[str, tuple[float, float]] | None",
    "highlight_channels": "Sequence[str] | None",
    "linestyles": "str | Sequence[Any] | Mapping[str, Any] | None",
    "mask_params": "Mapping[str, Any] | None",
    "topomap_args": "Mapping[str, Any] | None",
    "timefreqs": "Sequence[tuple[float, ...]] | None",
    "layout": "str",
    "correlation": "bool",
    "polarity": "str",
    "metric": "str | None",
}

_PART_EXAMPLES: dict[str, str] = {
    "color": "'#0072B2'",
    "edge_color": "'#0072B2'",
    "width": "1.2",
    "edge_width": "0.8",
    "cap_width": "0.8",
    "cap_size": "2.5",
    "alpha": "0.6",
    "y": "0.5",
    "size": "4.0",
    "style": "'--'",
    "weight": "'bold'",
    "marker": "'o'",
    "ncol": "2",
    "length": "0.7",
    "label": "'Value'",
    "cmap": "'viridis'",
    "steps": "10",
    "loc": "'upper right'",
}


def _param_type(name: str, figure: str, default: Any = inspect.Parameter.empty) -> str:
    if name == "mode" and figure not in ("tfr", "tfr_topomap"):
        return "Any"
    if name == "baseline" and figure not in ("tfr", "tfr_topomap"):
        return "float | None"
    if name == "times" and figure == "butterfly_topomap":
        return "Literal['peaks'] | float | Sequence[float] | ArrayLike | None"
    if name == "combine" and figure == "waveform":
        return "Literal['mean'] | None"
    ann = _PARAM_TYPES.get(name, "Any")
    if default is None and ann != "Any" and "None" not in ann:
        ann = f"{ann} | None"
    return ann


def _whole_figure(figure: str) -> list[str]:
    """Core style and post-plot arguments exposed in the public signature."""
    style_allowed = STYLE_OVERRIDE_KEYS - useless_style(figure) - {"visual_tone"}
    post_set = set(POST_PLOT_KEYS)
    whole = ("parts",) if "_" in figure else ("ax", "parts")
    return [k for k in _CORE_WHOLE if k in style_allowed or k in post_set or k in whole]


def signature(figure: str, first: list[inspect.Parameter]) -> inspect.Signature:
    """``(<data>, *, <common & data args>, <design args>, <core layout/style>, **style_kwargs)``."""
    not_here = _NOT_HERE.get(figure, set())
    params = {p.name: p.replace(annotation="Any") for p in first if p.name not in not_here}
    by_place = {
        p.name
        for draw in _renderers(figure)
        for p in inspect.signature(draw).parameters.values()
        if p.kind is p.POSITIONAL_OR_KEYWORD
    }
    flat = set(flat_names(figure))
    skip = {*_INTERNAL, *OLD_ARGS, *(by_place - {*_FIGURES[figure][2]}), *flat, *not_here} | (
        {"ax"} if "_" in figure else set()
    )
    known = {
        k: v for k, v in takes(figure).items() if k not in skip and (k not in STYLE_OVERRIDE_KEYS or k in _CORE_WHOLE)
    }
    order = {k: i for i, k in enumerate(_COMMON_ORDER)}
    ordered_known = sorted(known.items(), key=lambda item: order.get(item[0], len(order)))
    for name, default in ordered_known:
        params.setdefault(
            name, inspect.Parameter(name, _KEYWORD, default=default, annotation=_param_type(name, figure, default))
        )
    for name in design_args(figure):
        params.setdefault(
            name, inspect.Parameter(name, _KEYWORD, default=None, annotation=_param_type(name, figure, None))
        )
    for name in _whole_figure(figure):
        params.setdefault(
            name, inspect.Parameter(name, _KEYWORD, default=None, annotation=_param_type(name, figure, None))
        )
    for name in AUTO.get(figure, ()):
        kind = params[name].annotation
        kind = kind if kind.startswith("str") or kind == "Any" else f"Literal['auto'] | {kind}"
        if figure in OF_VALUES and name in ("hue", "split"):
            kind += " | Literal[False]"  # leave this one out
        params[name] = params[name].replace(default="auto", annotation=kind)
    params["style_kwargs"] = inspect.Parameter("style_kwargs", inspect.Parameter.VAR_KEYWORD, annotation="Any")
    return inspect.Signature(list(params.values()), return_annotation="Display")


def parts_doc(figure: str) -> str:
    """Concise list of parts, their properties, and a runnable ``parts=`` example."""
    lines = ["Parts", "-----"]
    parts: dict[str, list[str]] = {}
    for name, (part, prop) in flat_names(figure).items():
        parts.setdefault(part, [])
        if prop is not None:
            parts[part].append(prop)
    example = None
    for part, props in parts.items():
        prop_text = ", ".join(props) if props else "True/False"
        lines.append(f"{part} : {PARTS[part]} ({prop_text})")
        if example is None and props:
            p0 = props[0]
            val = _PART_EXAMPLES.get(p0, "1.0")
            example = f"parts={{{part!r}: {{{p0!r}: {val}}}}}"
    example = example or "parts={'legend': False}"
    lines += [
        "",
        f"Style any part via ``{example}`` (or pass ``False`` to hide it, e.g. ``parts={{'legend': False}}``).",
        "Flat arguments such as ``line_width=1.2`` remain supported without warnings. Global style overrides",
        "(``palette``, ``tone``, ``facecolor``, ``grid``, ``spines``, ``font_size``, etc.) are accepted via ``**style_kwargs``.",
    ]
    return "\n".join(lines)


def parts_list(figure: str) -> str:
    """:func:`parts_doc` as a list for the notes of a numpydoc text."""
    entries, example = parts_doc(figure).split("\n\n")
    items = [f"- ``{name}``: {what}" for name, what in (e.split(" : ", 1) for e in entries.splitlines()[2:])]
    head = "Parts of the figure, for ``parts`` and for arguments such as ``line_width``:"
    return "\n".join([head, "", *items, "", example.splitlines()[0]])


def design_doc(figure: str) -> str:
    """What ``split``, ``factors`` and ``within`` do, for the figures that take them."""
    args = design_args(figure)
    if not args:
        return ""
    lines = [f"{a} :\n" + fill(ARGS[a], 112, initial_indent="    ", subsequent_indent="    ") for a in args]
    return "\n".join(["Factorial designs", "-----------------", *lines, "", ""])


def describe(draw: Any, figure: str, plot: Any) -> None:
    """Give a public plotting function its full signature and help text; ``plot`` is what it passes its data to."""
    first = []
    for p in inspect.signature(plot).parameters.values():
        if p.kind is not p.POSITIONAL_OR_KEYWORD or p.name == "kind":
            break
        first.append(p)
    if figure == "waveform_topomap":
        from .erp import _waveform_topomap as source
    elif figure == "waveform_topomap_bar":
        from .erp import _waveform_topomap_bar as source
    elif figure == "decoding":
        from .decoding import plot as source
    else:
        source = _renderers(figure)[0]
    doc = inspect.getdoc(source) or ""
    doc = doc.split("\nExamples\n")[0].split("\nReturns\n")[0].rstrip()
    draw.__signature__ = signature(figure, first)
    draw.__annotations__ = {"return": Display}
    own = figure_doc(f"{draw.__module__.rsplit('.', 1)[-1]}.{draw.__name__}", parts_list(figure))
    draw.__doc__ = f"{own}\n" if own else f"{doc}\n\n{design_doc(figure)}{parts_doc(figure)}\n"


def describe_plain(draw: Any, domain: str, name: str) -> None:
    """Give a figure outside ``_FIGURES`` its renderer signature and help text, with outer post-plot options."""
    key = f"{domain}.{name}"
    module, attr, outer = PLAIN_FIGURES[key]
    pkg = "brainplot" if module.startswith(".") else "brainplot._render"
    target = module if module.startswith(".") else f".{module}"
    source = getattr(import_module(target, pkg), attr)
    params: list[inspect.Parameter] = []
    var_kw: inspect.Parameter | None = None
    seen: set[str] = set()
    for p in inspect.signature(source).parameters.values():
        if p.name in _PLAIN_SKIP:
            continue
        if p.kind is inspect.Parameter.VAR_KEYWORD:
            var_kw = p.replace(annotation="Any")
            continue
        ann = _param_type(p.name, name, p.default)
        if p.name not in _PARAM_TYPES and p.annotation is not inspect.Parameter.empty:
            ann = p.annotation if isinstance(p.annotation, str) else getattr(p.annotation, "__name__", "Any")
        params.append(p.replace(annotation=ann))
        seen.add(p.name)
    for opt in outer:
        if opt not in seen:
            params.append(inspect.Parameter(opt, _KEYWORD, default=None, annotation=_param_type(opt, name, None)))
            seen.add(opt)
    if var_kw is not None:
        params.append(var_kw)
    doc = (inspect.getdoc(source) or "").split("\nReturns\n")[0].rstrip()
    extra = [line for opt, line in _OUTER_DOC.items() if opt in outer and f"\n{opt} " not in doc]
    if extra:
        head = "" if "\nParameters\n" in doc else "\n\nParameters\n----------"
        doc = f"{doc}{head}\n" + "\n".join(extra)
    draw.__signature__ = inspect.Signature(params, return_annotation="Display")
    draw.__annotations__ = {"return": Display}
    draw.__doc__ = f"{figure_doc(key, '') or doc}\n"
