"""Signature and help text of the figures whose parts can be styled, put together from the renderers and the parts table.

Nothing is listed by hand but the few arguments the public function handles itself, so ``help()``, the editor (through
the ``.pyi`` files of ``scripts/build_stubs.py``) and the check for unknown names cannot drift from the code.
"""

from __future__ import annotations

import inspect
from importlib import import_module
from typing import Any

from ._display import Display
from ._parts import _NO_EFFECT, LISTED, LOOKS, OLD_ARGS, PARTS, PROPS, flat_names
from ._pipeline import POST_PLOT_KEYS, STYLE_OVERRIDE_KEYS

# figure: (module, renderers, arguments the public function handles itself)
_FIGURES: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "waveform": (
        "waveform",
        ("plot_erp_waveform",),
        ("by", "average_ref", "force", "stat_test", "alpha"),
    ),
    "topomap": (
        "topomap",
        ("plot_topomap", "plot_topomap_row"),
        ("by", "components", "bands", "uncertainty", "error", "method", "quantity", "diameter_mm", "vmax"),
    ),
    "points": ("modalities", ("plot_behavior",), ()),
    "waveform_topomap": ("presets", ("plot_erp_combo",), ("gif",)),
}
_FIGURES["interaction"] = _FIGURES["points"]
_INTERNAL = {"data", "kind", "compose", "legacy", "kwargs"}
_KEYWORD = inspect.Parameter.KEYWORD_ONLY


def takes(figure: str) -> dict[str, Any]:
    """The arguments of ``figure`` other than those of its parts, with their defaults."""
    module, names, own = _FIGURES[figure]
    out: dict[str, Any] = {}
    for name in names:
        renderer = getattr(import_module(f"brainplot._render.{module}"), name)
        for p in inspect.signature(renderer).parameters.values():
            out.setdefault(p.name, None if p.default is p.empty else p.default)
    return {**out, **dict.fromkeys(own)}


def _whole_figure(figure: str) -> list[str]:
    """Style arguments that show in the figure, then the arguments applied to the finished axes."""
    single = [n for n in LOOKS if n.split(" by ")[0] == figure or n in figure.split("_")]
    useless = set.intersection(*(_NO_EFFECT[n] for n in single))
    style = sorted(STYLE_OVERRIDE_KEYS - useless - {"parts", "visual_tone"})
    return [*style, *POST_PLOT_KEYS, "parts"]


def signature(figure: str) -> inspect.Signature:
    """``(data, *, <data and layout>, <every part>, <whole figure>)``."""
    params = {"data": inspect.Parameter("data", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation="Any")}
    known = {k: v for k, v in takes(figure).items() if k not in _INTERNAL and k not in OLD_ARGS}
    for name, default in known.items():
        params[name] = inspect.Parameter(name, _KEYWORD, default=default, annotation="Any")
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


def describe(draw: Any, figure: str) -> None:
    """Give a public plotting function its full signature and help text."""
    module, names, _ = _FIGURES[figure]
    if figure == "waveform_topomap":
        from .erp import _waveform_topomap as source
    else:
        source = getattr(import_module(f"brainplot._render.{module}"), names[0])
    doc = inspect.getdoc(source) or ""
    doc = doc.split("\nExamples\n")[0].split("\nReturns\n")[0].rstrip()
    draw.__signature__ = signature(figure)
    draw.__annotations__ = {"return": Display}
    draw.__doc__ = f"{doc}\n\n{parts_doc(figure)}\n"


def is_described(figure: str) -> bool:
    return figure in _FIGURES
