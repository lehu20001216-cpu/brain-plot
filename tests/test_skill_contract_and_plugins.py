"""Regression tests for SKILL.md mirror sync, Skill-Library static contract guard, and plugin registry hardening."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import warnings

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_script_module(script_name: str):
    path = SCRIPTS_DIR / script_name
    spec = importlib.util.spec_from_file_location(f"_test_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_minimal_valid_repo(tmp_path: Path) -> Path:
    """Create a minimal synthetic repo layout that passes the static contract guard."""
    (tmp_path / "brainplot").mkdir(parents=True)
    (tmp_path / "brain-plot" / "references").mkdir(parents=True)
    (tmp_path / "brain-plot" / "references" / "spec.md").write_text("# Spec\n", encoding="utf-8")

    (tmp_path / "brainplot" / "__init__.py").write_text('"""Clean library."""\n', encoding="utf-8")
    (tmp_path / "brainplot" / "cli.py").write_text(
        '_SPEC_OPERATIONS = {"plot": "compose"}\n'
        "def _build_parser():\n"
        '    sub.add_parser("version")\n'
        '    sub.add_parser("inspect")\n',
        encoding="utf-8",
    )
    (tmp_path / "brainplot" / "_worker.py").write_text(
        '_PLOTS = {"compose": ("brainplot._spec.compose", "compose_figure", None)}\n',
        encoding="utf-8",
    )
    skill_text = (
        "---\nname: brain-plot\ndescription: test\n---\n"
        "Use `brainplot version`, `brainplot inspect`, and `brainplot plot`.\n"
        "See `references/spec.md`.\n"
    )
    (tmp_path / "SKILL.md").write_text(skill_text, encoding="utf-8")
    (tmp_path / "brain-plot" / "SKILL.md").write_text(skill_text, encoding="utf-8")
    return tmp_path


# ---------------------------------------------------------------------------
# 1. SKILL.md dual-track mirror + progressive disclosure docs
# ---------------------------------------------------------------------------


def test_skill_docs_sync_check_passes_on_repo():
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "sync_skill_docs.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "byte-identical" in proc.stdout

    root_skill = (REPO_ROOT / "SKILL.md").read_text(encoding="utf-8")
    mirror_skill = (REPO_ROOT / "brain-plot" / "SKILL.md").read_text(encoding="utf-8")
    assert root_skill == mirror_skill

    # Key progressive-disclosure sections and reference docs exist
    for keyword in ("Fidelity Mode", "House-Style Mode", "Assembly-Only", "Dual-Mode"):
        assert keyword in root_skill
    for ref_doc in ("customize.md", "assembly_rules.md", "plugins.md"):
        assert (REPO_ROOT / "brain-plot" / "references" / ref_doc).is_file()


def test_sync_skill_docs_detects_drift_and_repairs(tmp_path: Path):
    repo = _make_minimal_valid_repo(tmp_path)
    (repo / "brain-plot" / "SKILL.md").write_text("drifted content\n", encoding="utf-8")

    sync_mod = _load_script_module("sync_skill_docs.py")
    ok, msg = sync_mod.check_skill_docs_synced(repo)
    assert not ok
    assert "DRIFT" in msg

    assert sync_mod.main(["--repo-root", str(repo), "--check"]) == 1
    assert sync_mod.main(["--repo-root", str(repo)]) == 0
    assert sync_mod.main(["--repo-root", str(repo), "--check"]) == 0
    assert (repo / "SKILL.md").read_bytes() == (repo / "brain-plot" / "SKILL.md").read_bytes()


# ---------------------------------------------------------------------------
# 2. Skill-Library static contract guard
# ---------------------------------------------------------------------------


def test_skill_library_contract_passes_on_repo():
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "check_skill_library_contract.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "0 violations" in proc.stdout


def test_skill_library_contract_fails_on_synthetic_reverse_references(tmp_path: Path):
    guard = _load_script_module("check_skill_library_contract.py")
    repo = _make_minimal_valid_repo(tmp_path)
    assert guard.check_contract(repo) == []

    # 1. Reverse reference to SKILL.md in brainplot/
    bad_skill_ref = repo / "brainplot" / "bad_skill_ref.py"
    bad_skill_ref.write_text('GUIDE = "SKILL.md"\n', encoding="utf-8")
    errors = guard.check_contract(repo)
    assert any("SKILL.md reference" in e and "bad_skill_ref.py" in e for e in errors), errors
    bad_skill_ref.unlink()

    # 2. Reverse references to tests/ fixtures in brainplot/ (whitespace, slash, quote, and non-boundary)
    bad_fixture_ref = repo / "brainplot" / "bad_fixture_ref.py"
    for snippet in (
        'FIXTURE = "tests/data/eeglab/sample.set"\n',
        "# see tests/data/eeglab/sub01.set\n",
        'ABS_FIXTURE = "/abs/path/tests/data/eeglab/sub01.set"\n',
        'LEGACY_BASELINE = "tests/baseline_legacy/foo.png"\n',
    ):
        bad_fixture_ref.write_text(snippet, encoding="utf-8")
        errors = guard.check_contract(repo)
        assert any("tests/ fixture reference" in e and "bad_fixture_ref.py" in e for e in errors), (snippet, errors)
    bad_fixture_ref.write_text('SAFE_PATH = "astests/data/foo"\n', encoding="utf-8")
    assert guard.check_contract(repo) == []
    bad_fixture_ref.unlink()

    # 3. Forbidden import from test package
    bad_import = repo / "brainplot" / "bad_import.py"
    bad_import.write_text("import test.helpers\n", encoding="utf-8")
    errors = guard.check_contract(repo)
    assert any("forbidden import" in e and "bad_import.py" in e for e in errors), errors
    bad_import.unlink()

    # 4. Phantom CLI command in SKILL.md
    original_skill = (repo / "SKILL.md").read_text(encoding="utf-8")
    phantom = original_skill + "\nTry `brainplot nonexistent-cmd`.\n"
    (repo / "SKILL.md").write_text(phantom, encoding="utf-8")
    (repo / "brain-plot" / "SKILL.md").write_text(phantom, encoding="utf-8")
    errors = guard.check_contract(repo)
    assert any("nonexistent-cmd" in e for e in errors), errors

    # 5. Underscore subcommand typo in SKILL.md (must not bypass CLI consistency guard)
    underscore_typo = original_skill + "\nTry `brainplot erp_image` or `brainplot neuro_map`.\n"
    (repo / "SKILL.md").write_text(underscore_typo, encoding="utf-8")
    (repo / "brain-plot" / "SKILL.md").write_text(underscore_typo, encoding="utf-8")
    errors = guard.check_contract(repo)
    assert any("erp_image" in e for e in errors), errors
    assert any("neuro_map" in e for e in errors), errors


# ---------------------------------------------------------------------------
# 3. Plugin registry hardening: double-scoring fix, alt_required_fields,
#    isolated external discovery, plugin-tier metadata, and legacy aliases
# ---------------------------------------------------------------------------


def test_plugin_match_double_scoring_bug_fixed():
    from brainplot import plugins

    def _dummy_renderer(data, **kwargs):
        return data

    # Plugin A overlaps its required fields inside optional_fields (previously double-scored!).
    # Plugin B has the same 2 required fields plus 1 genuinely distinct optional field.
    plugin_a = plugins.PlotPlugin(
        name="_test_double_score_a",
        title="Plugin A (overlapping optional)",
        description="Test plugin with overlapping required and optional fields.",
        domain="unit_test",
        data_formats=("dict",),
        required_fields=("shared_x", "shared_y"),
        optional_fields=("shared_x", "shared_y"),
        renderer=_dummy_renderer,
    )
    plugin_b = plugins.PlotPlugin(
        name="_test_double_score_b",
        title="Plugin B (distinct optional)",
        description="Test plugin with a genuinely distinct optional field.",
        domain="unit_test",
        data_formats=("dict",),
        required_fields=("shared_x", "shared_y"),
        optional_fields=("distinct_z",),
        renderer=_dummy_renderer,
    )

    try:
        plugins.register_plugin(plugin_a, overwrite=True)
        plugins.register_plugin(plugin_b, overwrite=True)

        payload = {"shared_x": [1, 2], "shared_y": [3, 4], "distinct_z": [5, 6]}
        assert plugin_a.data_spec.score_match(set(payload.keys()), data_format="dict") == (2, 0)
        assert plugin_b.data_spec.score_match(set(payload.keys()), data_format="dict") == (2, 1)

        matched = [p.name for p in plugins.match_plugins(payload)]
        assert matched.index("_test_double_score_b") < matched.index("_test_double_score_a")

        # Built-in microstate_approach_gfp alt_required_fields=('subjects_data', 'times_ms')
        # must NOT double-count 'subjects_data' from optional_fields.
        gfp_plugin = plugins.get_plugin("microstate_approach_gfp")
        assert gfp_plugin.data_spec.score_match({"subjects_data", "times_ms"}, data_format="dict") == (2, 0)
    finally:
        for name in ("_test_double_score_a", "_test_double_score_b"):
            try:
                plugins.unregister_plugin(name)
            except KeyError:
                pass


def test_plugin_data_spec_alt_required_fields_and_generic_validation():
    from brainplot import plugins

    gfp_spec = plugins.get_plugin("microstate_approach_gfp").data_spec
    share_spec = plugins.get_plugin("microstate_approach_share").data_spec

    # alt_required_fields is restored on PluginDataSpec
    assert gfp_spec.alt_required_fields == (("subjects_data", "times_ms"),)
    assert share_spec.alt_required_fields == (("subjects_data", "times_ms"),)

    # Primary required fields via nested record list pass generic validation
    plugins.validate_plugin_payload(
        "microstate_approach_gfp",
        {"times_ms": [0.0, 10.0], "approaches": [{"gfp": [0.5, 0.6], "templates": [[1.0]]}]},
    )

    # Alternative required fields pass generic validation
    plugins.validate_plugin_payload(
        "microstate_approach_gfp",
        {"subjects_data": [[0.1, 0.2]], "times_ms": [0.0, 10.0]},
    )

    # Missing or None required fields fail cleanly with ValueError
    with pytest.raises(ValueError, match="missing required field"):
        plugins.validate_plugin_payload("microstate_approach_gfp", {"times_ms": [0.0, 10.0], "subjects_data": None})

    # Unsupported format fails cleanly
    with pytest.raises(ValueError, match="does not support format"):
        plugins.validate_plugin_payload(
            "microstate_approach_gfp",
            {"subjects_data": [[0.1]], "times_ms": [0.0, 10.0]},
            data_format=".csv",
        )

    # Generic nested-record-list extraction works for arbitrary non-Slide-14/15 keys
    generic_spec = plugins.PluginDataSpec(
        data_formats=("dict",),
        required_fields=("panels", "metric_alpha"),
        alt_required_fields=(("fallback_matrix",),),
    )
    assert generic_spec.validate({"panels": [{"metric_alpha": 1.0}, {"metric_alpha": 2.0}]}) == []
    assert generic_spec.validate({"fallback_matrix": [[1.0]]}) == []
    assert len(generic_spec.validate({"panels": [{"metric_alpha": 1.0}, {"metric_alpha": None}]})) == 1


def test_broken_external_plugin_is_isolated_and_does_not_crash_inspect(tmp_path: Path, monkeypatch):
    from brainplot import plugins
    from brainplot._readers.tabular import inspect_path

    # Create a real broken third-party plugin module on sys.path that raises on import
    broken_mod_file = tmp_path / "broken_ext_plugin_mod.py"
    broken_mod_file.write_text('raise RuntimeError("third-party plugin exploded on import")\n', encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("BRAINPLOT_PLUGIN_MODULES", "broken_ext_plugin_mod,nonexistent_third_party_plugin_xyz")

    class _BrokenEntryPoint:
        name = "broken_ep_plugin"

        def load(self):
            raise ImportError("missing optional dependency in third-party plugin")

    with (
        patch("importlib.metadata.entry_points", return_value=[_BrokenEntryPoint()]),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always", RuntimeWarning)
        diagnostics = plugins.discover_external_plugins(force=True)

    assert len(diagnostics) == 3
    sources = {d.source for d in diagnostics}
    assert "entry_point:broken_ep_plugin" in sources
    assert "module:broken_ext_plugin_mod" in sources
    assert "module:nonexistent_third_party_plugin_xyz" in sources
    assert any("third-party plugin exploded on import" in d.message for d in diagnostics)
    assert sum(issubclass(w.category, RuntimeWarning) for w in caught) >= 3
    assert plugins.get_plugin_load_diagnostics() == diagnostics

    # Registry queries and brainplot inspect remain completely operational
    assert len(plugins.list_plugins()) >= 2
    sample_json = tmp_path / "sample_inspect.json"
    sample_json.write_text(json.dumps({"subjects_data": [[1.0, 2.0]], "times_ms": [0.0, 10.0]}), encoding="utf-8")
    report = inspect_path(sample_json)
    assert "microstate_approach_gfp" in report["matched_plugins"]

    # Clean up discovery state so subsequent tests start cleanly
    monkeypatch.delenv("BRAINPLOT_PLUGIN_MODULES", raising=False)
    plugins.discover_external_plugins(force=True)


def test_plugin_tier_metadata_and_legacy_aliases_preserved():
    import brainplot as bp
    from brainplot import plugins

    assert plugins.CORE_DOMAINS == ("erp", "topo", "tfr", "microstate")
    for domain in plugins.CORE_DOMAINS:
        assert plugins.get_module_tier(domain) == "core"

    expected_edge_modules = {
        "behavior",
        "grammar",
        "neuro_map",
        "decoding",
        "source",
        "sequence",
        "topo_uncertainty",
        "besa",
    }
    assert set(plugins.PLUGIN_TIER_MODULES.keys()) == expected_edge_modules
    assert len(plugins.list_plugin_tier_modules()) == 8
    for mod_key in expected_edge_modules:
        info = plugins.PLUGIN_TIER_MODULES[mod_key]
        assert info.tier == "plugin-tier"
        assert info.status == "frozen-extension"
        assert plugins.get_module_tier(mod_key) == "plugin-tier"

    # Verify legacy aliases remain completely intact
    assert len(bp._LEGACY_SLIDE_EXPORTS) == 8
    assert len(bp._LEGACY_RENDER_EXPORTS) == 20
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        for alias in ("erp_explore", "plot_erp_waveform", "plot_behavior", "topomap", "segment"):
            assert hasattr(bp, alias), f"Missing legacy alias: {alias}"


def test_discover_external_plugins_force_rerun_is_idempotent_for_valid_entry_points(monkeypatch):
    from brainplot import plugins

    def _dummy_renderer(data, **kwargs):
        return data

    direct_plugin = plugins.PlotPlugin(
        name="_test_ep_direct_plugin",
        title="Direct EntryPoint Plugin",
        description="Valid PlotPlugin exposed directly by an entry point.",
        domain="unit_test",
        data_formats=("dict",),
        required_fields=("direct_field",),
        renderer=_dummy_renderer,
    )
    callable_single_plugin = plugins.PlotPlugin(
        name="_test_ep_callable_single",
        title="Callable Single Plugin",
        description="Valid PlotPlugin returned by a callable entry point.",
        domain="unit_test",
        data_formats=("dict",),
        required_fields=("single_field",),
        renderer=_dummy_renderer,
    )
    callable_seq_plugin = plugins.PlotPlugin(
        name="_test_ep_callable_seq",
        title="Callable Sequence Plugin",
        description="Valid PlotPlugin returned inside a list by a callable entry point.",
        domain="unit_test",
        data_formats=("dict",),
        required_fields=("seq_field",),
        renderer=_dummy_renderer,
    )

    class _ValidEntryPoint:
        def __init__(self, name: str, payload):
            self.name = name
            self._payload = payload

        def load(self):
            return self._payload

    eps = [
        _ValidEntryPoint("direct_ep", direct_plugin),
        _ValidEntryPoint("callable_single_ep", lambda: callable_single_plugin),
        _ValidEntryPoint("callable_seq_ep", lambda: [callable_seq_plugin]),
    ]

    monkeypatch.delenv("BRAINPLOT_PLUGIN_MODULES", raising=False)
    try:
        with (
            patch("importlib.metadata.entry_points", return_value=eps),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always", RuntimeWarning)
            first_diags = plugins.discover_external_plugins(force=True)
            second_diags = plugins.discover_external_plugins(force=True)

        assert first_diags == []
        assert second_diags == []
        assert plugins.get_plugin_load_diagnostics() == []
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
        for name in ("_test_ep_direct_plugin", "_test_ep_callable_single", "_test_ep_callable_seq"):
            assert plugins.get_plugin(name).name == name
    finally:
        for name in ("_test_ep_direct_plugin", "_test_ep_callable_single", "_test_ep_callable_seq"):
            try:
                plugins.unregister_plugin(name)
            except KeyError:
                pass
        plugins.discover_external_plugins(force=True)


def test_plugin_data_spec_score_match_normalizes_mixed_case_fields():
    from brainplot import plugins

    gfp_spec = plugins.get_plugin("microstate_approach_gfp").data_spec
    assert gfp_spec.score_match({"Subjects_Data", "Times_MS"}, data_format="DICT") == (2, 0)
    assert gfp_spec.score_match({"Subjects_Data", "Times_MS", "K_States"}, data_format="dict") == (2, 1)

    custom_spec = plugins.PluginDataSpec(
        data_formats=(".json", "dict"),
        required_fields=("signal_a", "signal_b"),
        optional_fields=("signal_a", "meta_tag"),
    )
    assert custom_spec.score_match({"SIGNAL_A", "Signal_B", "Meta_Tag"}, data_format="Dict") == (2, 1)


def test_extract_fields_mixed_case_nested_records_and_top_level_json_list_none(tmp_path: Path):
    from brainplot import plugins

    # Nested records with mixed-case keys preserve lowercase intersection under ignore_none_values=True
    mixed_nested = {"times_ms": [0.0, 10.0], "approaches": [{"GFP": [1.0]}, {"gfp": [2.0]}]}
    plugins.validate_plugin_payload("microstate_approach_gfp", mixed_nested)

    # Top-level JSON list honors ignore_none_values=True during validate()
    json_list_spec = plugins.PluginDataSpec(
        data_formats=(".json",),
        required_fields=("gfp",),
    )
    valid_json = tmp_path / "valid_list.json"
    valid_json.write_text(json.dumps([{"GFP": [1.0]}, {"gfp": [2.0]}]), encoding="utf-8")
    assert json_list_spec.validate(valid_json) == []

    missing_none_json = tmp_path / "missing_none_list.json"
    missing_none_json.write_text(json.dumps([{"GFP": [1.0]}, {"gfp": None}]), encoding="utf-8")
    errors = json_list_spec.validate(missing_none_json)
    assert len(errors) == 1
    assert "missing required field" in errors[0]
