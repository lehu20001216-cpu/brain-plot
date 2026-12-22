"""AST guard ensuring refactored composite presets never draw or place axes directly."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

PRESETS_PATH = Path(__file__).resolve().parents[1] / "brainplot" / "_render" / "presets.py"

REFACTORED_PRESETS = (
    "plot_erp_combo",
    "plot_microstate_states",
    "plot_topo_table",
    "plot_topo_timeseries",
    "plot_erp_tfr",
    "plot_cluster_summary",
    "plot_source_wave",
    "plot_erp_rt_image",
    "plot_microstate_compare_grid",
    "plot_microstate_subject_ribbons",
)

FORBIDDEN_ATTR_CALLS = {
    "add_axes",
    "plot",
    "fill_between",
    "imshow",
    "text",
    "colorbar",
    "add_patch",
    "axvline",
    "axvspan",
    "legend",
}

FORBIDDEN_DIRECT_NAMES = {
    "slide_topomap",
    "draw_topomap",
    "draw_waveform_trace",
    "draw_butterfly",
    "draw_gfp",
    "cross_axes",
    "journal_l_axes",
    "Figure",
    "GridSpec",
}

# Allowed `.plot(...)` calls are strictly domain module public API calls (e.g. `_erp.plot`, `_topo.plot`, `_ms.plot`).
ALLOWED_PLOT_RECEIVERS = {
    "_erp",
    "_topo",
    "_ms",
    "_tfr",
    "_stats",
    "_source",
    "erp",
    "topo",
    "microstate",
    "tfr",
    "stats",
    "source",
}


def _parse_presets_functions() -> dict[str, ast.FunctionDef]:
    tree = ast.parse(PRESETS_PATH.read_text(encoding="utf-8"), filename=str(PRESETS_PATH))
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}


def _scan_function(fn_node: ast.FunctionDef) -> list[str]:
    violations: list[str] = []
    for node in ast.walk(fn_node):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id in FORBIDDEN_DIRECT_NAMES:
            violations.append(f"L{node.lineno}: forbidden call `{func.id}(...)`")
        elif isinstance(func, ast.Attribute):
            if func.attr == "plot":
                recv = func.value.id if isinstance(func.value, ast.Name) else None
                if recv not in ALLOWED_PLOT_RECEIVERS:
                    violations.append(f"L{node.lineno}: direct `.plot(...)` on `{ast.unparse(func.value)}`")
            elif func.attr in FORBIDDEN_ATTR_CALLS:
                violations.append(f"L{node.lineno}: forbidden method `{ast.unparse(func)}(...)`")
    return violations


@pytest.mark.parametrize("fn_name", REFACTORED_PRESETS)
def test_refactored_preset_has_no_direct_draw_calls(fn_name):
    funcs = _parse_presets_functions()
    assert fn_name in funcs, f"Missing preset function: {fn_name}"
    violations = _scan_function(funcs[fn_name])
    assert not violations, f"Direct draw/placement calls in {fn_name}:\n" + "\n".join(violations)


def test_presets_module_has_no_slide_topomap_or_add_axes():
    src = PRESETS_PATH.read_text(encoding="utf-8")
    assert "slide_topomap" not in src
    assert "add_axes" not in src
    assert "fill_between" not in src
    assert "imshow" not in src
    assert "add_patch" not in src
    assert ".colorbar(" not in src
