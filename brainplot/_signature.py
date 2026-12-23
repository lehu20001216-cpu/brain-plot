"""Signature and help text of the figures whose parts can be styled, put together from the renderers and the parts table.

Nothing is listed by hand but the few arguments the public function handles itself, so ``help()``, the editor (through
the ``.pyi`` files of ``scripts/build_stubs.py``) and the check for unknown names cannot drift from the code.
"""

from __future__ import annotations

import inspect
from importlib import import_module
from textwrap import fill
from typing import Any

from ._design import ARGS, design_args
from ._display import Display
from ._parts import LISTED, OLD_ARGS, PARTS, PROPS, flat_names, useless_style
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
    "waveform_topomap": ("presets", ("plot_erp_combo",), ("gif",)),
}
_CONN = ("modalities", ("plot_conn",), ())
_LINES = ("group_panels", ("plot_timecourse",), ())
_SPREAD = ("modalities", ("plot_distribution",), ())
_TWO = ("modalities", ("plot_stats",), ("annotate_stats", "nonparametric"))
_FIGURES |= {
    **dict.fromkeys(("interaction", "raincloud", "box", "violin", "bar"), _FIGURES["points"]),
    "paired": ("modalities", ("plot_behavior",), ("annotate_stats", "nonparametric")),
    **dict.fromkeys(("histogram", "ecdf", "qq"), _SPREAD),
    "difference": ("group_panels", ("plot_timecourse",), ("picks", "combine", "unit")),
    "gfp": ("group_panels", ("plot_timecourse",), ("unit",)),
    **dict.fromkeys(("timecourse", "tanova", "quantiles", "pupil"), _LINES),
    **{k: ("eye", (f"plot_{k}",), ()) for k in ("scanpath", "fixations", "position", "saccades", "looks")},
    **dict.fromkeys(("scatter", "forest"), _TWO),
    "butterfly": ("microstate", ("plot_butterfly",), ()),
    "erpimage": ("modalities", ("plot_erp_image",), ()),
    "tfr": ("spectral", ("plot_tfr",), ("by", "baseline", "baseline_mode", "force", "alpha", "quantity")),
    "psd": ("spectral", ("plot_psd",), ("aperiodic", "fit_range", "fits", "combine", "picks")),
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
    "raster": ("spectral", ("plot_cluster_raster",), ("info", "stat_method", "alpha", "windows", "quantity")),
    "null": ("group_panels", ("plot_null",), ()),
    "heatmap": ("summary", ("plot_heatmap",), ("quantity",)),
    "sweep": ("summary", ("plot_curve",), ()),
    "network": ("group_panels", ("plot_network",), ("quantity",)),
    **dict.fromkeys(("connectivity", "connectogram"), _CONN),
    **dict.fromkeys(("envelope", "traces"), ("modalities", ("plot_source",), ())),
    "slice": ("modalities", ("plot_neuro_map",), ()),
}
_FIGURES |= {
    "butterfly_topomap": ("joint", ("plot_erp_joint",), ()),
    "erpimage_waveform": ("modalities", ("plot_erp_image",), ("erp_split", "ci")),
    "waveform_tfr": ("presets", ("plot_erp_tfr",), ()),
    "tfr_topomap": ("spectral", ("plot_tfr_joint",), ("baseline", "baseline_mode", "force")),
    "raster_topomap": ("presets", ("plot_cluster_summary",), ()),
    "envelope_waveform": ("presets", ("plot_source_wave",), ()),
    "templates_butterfly_ribbon": ("presets", ("plot_microstate_states",), ()),
    "templates_gfp": ("presets", ("plot_microstate_compare_grid",), ()),
    "tanova_gfp_topomap": ("presets", ("plot_tanova_combo",), ()),
    "topomap_erpimage_psd_variance": (".ica", ("_draw_topomap_erpimage_psd_variance",), ()),
}
_SAME = {"dwell": "points", "regions": "interaction"}  # drawn as these
_NO_PARTS = {"stats.topomap", "ica.topomap"}  # share a name with bp.topo.topomap but take other arguments
_INTERNAL = {"data", "counts", "kind", "compose", "kwargs"}
_KEYWORD = inspect.Parameter.KEYWORD_ONLY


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


def _whole_figure(figure: str) -> list[str]:
    """Style arguments that show in the figure, then the arguments applied to the finished axes."""
    style = sorted(STYLE_OVERRIDE_KEYS - useless_style(figure) - {"parts", "visual_tone"})
    return [*style, *POST_PLOT_KEYS, "parts"]


def signature(figure: str, first: list[inspect.Parameter]) -> inspect.Signature:
    """``(<data>, *, <data and layout>, <every part>, <whole figure>)``; ``first`` are the arguments given by place."""
    params = {p.name: p.replace(annotation="Any") for p in first}
    by_place = {
        p.name
        for draw in _renderers(figure)
        for p in inspect.signature(draw).parameters.values()
        if p.kind is p.POSITIONAL_OR_KEYWORD
    }
    skip = {*_INTERNAL, *OLD_ARGS, *by_place}
    known = {k: v for k, v in takes(figure).items() if k not in skip}
    for name, default in known.items():
        params.setdefault(name, inspect.Parameter(name, _KEYWORD, default=default, annotation="Any"))
    for name in design_args(figure):
        params.setdefault(name, inspect.Parameter(name, _KEYWORD, default=None, annotation="Any"))
    for name, (part, prop) in flat_names(figure).items():
        kind = PROPS[prop][0] if prop else "bool | str" if part == "legend" else "bool"
        note = f"{kind} | list[{kind}] | None" if prop and part in LISTED else f"{kind} | None"
        params.setdefault(
            name, inspect.Parameter(name, _KEYWORD, default=None, annotation="Any" if kind == "Any" else note)
        )
    for name in _whole_figure(figure):
        params.setdefault(name, inspect.Parameter(name, _KEYWORD, default=None, annotation="Any"))
    return inspect.Signature(list(params.values()), return_annotation="Display")


def parts_doc(figure: str) -> str:
    """One entry per part: what it is and the arguments that change it."""
    lines = ["Parts", "-----"]
    parts: dict[str, list[str]] = {}
    for name, (part, prop) in flat_names(figure).items():
        parts.setdefault(part, [])
        if prop is not None:
            parts[part].append(name)
    for part, names in parts.items():
        lines += [f"{part} : {PARTS[part]}", f"    {', '.join(names)}"]
    used = {prop for _, prop in flat_names(figure).values() if prop}
    lines += [
        "",
        "Give a part ``False`` to leave it out, such as ``legend=False``. Parts drawn once per",
        "condition or window also take a list, one value each. ``parts={'line': {'width': 2}}`` says the same as ``line_width=2``; use it for one panel of a combined",
        "figure (``parts={'topomap.2': {...}}``) or for a whole paper (``bp.theme(parts=...)``).",
        "",
        "Settings",
        "--------",
        *(f"{p} : {text}" for p, (_, text) in PROPS.items() if p in used),
    ]
    return "\n".join(lines)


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
    else:
        source = _renderers(figure)[0]
    doc = inspect.getdoc(source) or ""
    doc = doc.split("\nExamples\n")[0].split("\nReturns\n")[0].rstrip()
    draw.__signature__ = signature(figure, first)
    draw.__annotations__ = {"return": Display}
    draw.__doc__ = f"{doc}\n\n{design_doc(figure)}{parts_doc(figure)}\n"
