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
    "topo.py::plot": 102,
    "_readers/fieldtrip.py::read_fieldtrip": 97,
    "_render/modalities.py::plot_behavior": 93,
    "ingest.py::plot_loaded": 91,
    "stats.py::plot": 91,
    "_inspect.py::_inspect_directory": 88,
    "erp.py::plot": 88,
    "mosaic.py::Mosaic.apply_rules": 87,
    "_readers/tabular.py::inspect_path": 83,
    "_render/spectral.py::plot_psd": 78,
    "_qa.py::_build_export_artifact_checks": 77,
    "_design.py::_split": 74,
    "_render/presets.py::plot_erp_combo": 71,
    "_inspect.py::_inspect_single_file": 70,
    "ingest.py::read_mne": 69,
    "_readers/schema.py::AnalysisBundle.to_slide15_payload": 62,
    "_render/waveform.py::render_erp_topo_grid": 59,
    "look.py::read": 58,
    "_render/modalities.py::plot_sequence": 54,
    "_render/waveform.py::plot_erp_waveform": 52,
    "_style.py::_apply_overrides": 52,
    "_readers/fieldtrip.py::_parse_mat_v5_struct_header": 51,
    "mosaic.py::place_inset_topomaps": 48,
    "_render/waveform.py::plot_erp_topo_grid": 47,
    "_page.py::_justify_rows": 46,
    "_qa.py::_axis_has_covering_colorbar": 46,
    "stats.py::_plot_cluster_topomap_impl": 46,
    "_render/modalities.py::_grouped_arrays": 45,
    "_render/topomap.py::plot_topomap": 45,
    "decoding.py::plot": 44,
    "microstate.py::plot": 44,
    "_render/joint.py::plot_erp_joint": 43,
    "_render/source_3d.py::plot_source_3d": 43,
    "_render/topo_animate.py::animate": 43,
    "_render/modalities.py::plot_stats": 42,
    "_render/presets.py::plot_microstate_states": 42,
    "_render/spectral.py::plot_psd_topomap": 42,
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


if __name__ == "__main__":
    print("\n".join(f'    "{k}": {n},' for k, n in sorted(_over_the_limit().items(), key=lambda kn: -kn[1])))
