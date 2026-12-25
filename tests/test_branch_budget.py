"""No function branches more than it does today, and new ones stay below ``MOST``.

A function over the limit is split, not given a larger number. One that got simpler has its number here lowered, or its
line removed, so it cannot grow back. ``python tests/test_branch_budget.py`` prints the table as it is now.
"""

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "brainplot"
MOST = 40
TODAY = {
    "_qa.py::_inspect_axis_data_content": 188,
    "__init__.py::_plot_dispatch_impl": 107,
    "topo.py::plot": 101,
    "_readers/fieldtrip.py::read_fieldtrip": 97,
    "_render/modalities.py::plot_behavior": 79,
    "ingest.py::plot_loaded": 81,
    "stats.py::plot": 59,
    "_inspect.py::_inspect_directory": 88,
    "erp.py::plot": 54,
    "mosaic.py::Mosaic.apply_rules": 87,
    "_readers/tabular.py::inspect_path": 83,
    "_render/spectral.py::plot_psd": 68,
    "_qa.py::_build_export_artifact_checks": 77,
    "_design.py::_split": 67,
    "_render/presets.py::plot_erp_combo": 50,
    "_inspect.py::_inspect_single_file": 70,
    "ingest.py::read_mne": 69,
    "_readers/schema.py::AnalysisBundle.to_slide15_payload": 62,
    "_render/waveform.py::render_erp_topo_grid": 59,
    "look.py::read": 58,
    "_render/modalities.py::plot_sequence": 49,
    "_style.py::_apply_overrides": 47,
    "_readers/fieldtrip.py::_parse_mat_v5_struct_header": 51,
    "mosaic.py::place_inset_topomaps": 48,
    "_render/waveform.py::plot_erp_topo_grid": 47,
    "_qa.py::_axis_has_covering_colorbar": 46,
    "stats.py::_plot_cluster_topomap_impl": 43,
    "_render/modalities.py::_grouped_arrays": 44,
    "microstate.py::plot": 44,
    "_render/source_3d.py::plot_source_3d": 41,
}

_BRANCHES = (ast.If, ast.IfExp, ast.For, ast.While, ast.ExceptHandler, ast.comprehension, ast.Assert, ast.match_case)


def _branches(function: ast.AST) -> int:
    """Ways through a function, with the functions inside it."""
    nodes = list(ast.walk(function))
    either = sum(len(n.values) - 1 for n in nodes if isinstance(n, ast.BoolOp))
    return 1 + either + sum(isinstance(n, _BRANCHES) for n in nodes)


def _over_the_limit() -> dict[str, int]:
    found = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf8"))
        scopes = [("", tree), *((f"{c.name}.", c) for c in tree.body if isinstance(c, ast.ClassDef))]
        for prefix, scope in scopes:
            for f in scope.body:
                if isinstance(f, ast.FunctionDef) and (n := _branches(f)) > MOST:
                    found[f"{path.relative_to(PACKAGE).as_posix()}::{prefix}{f.name}"] = n
    return found


def test_no_function_branches_more_than_today():
    now = _over_the_limit()
    grown = {k: (TODAY.get(k, MOST), n) for k, n in now.items() if n > TODAY.get(k, MOST)}
    assert not grown, f"split these up; allowed and found: {grown}"


def test_the_numbers_go_down_with_the_code():
    now = _over_the_limit()
    lower = {k: now.get(k, "remove the line") for k, n in TODAY.items() if now.get(k, 0) < n}
    assert not lower, f"simpler than recorded, so record it: {lower}"


def test_no_function_replaces_another_of_its_module():
    twice = {}
    for path in PACKAGE.rglob("*.py"):
        names = [f.name for f in ast.parse(path.read_text(encoding="utf8")).body if isinstance(f, ast.FunctionDef)]
        if again := {n for n in names if names.count(n) > 1}:
            twice[path.name] = again
    assert not twice, f"the later one silently replaces the earlier: {twice}"


if __name__ == "__main__":
    print("\n".join(f'    "{k}": {n},' for k, n in sorted(_over_the_limit().items(), key=lambda kn: -kn[1])))
