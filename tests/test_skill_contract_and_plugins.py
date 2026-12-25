"""Regression tests for SKILL.md mirror sync, Skill-Library static contract guard, and plugin registry hardening."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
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
    for keyword in ("Fidelity Mode", "House-Style Mode", "Assembly-Only", "Single-Track"):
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

        # Built-in templates_gfp alt_required_fields=('subjects_data', 'times_ms')
        # must NOT double-count 'subjects_data' from optional_fields.
        gfp_plugin = plugins.get_plugin("templates_gfp")
        assert gfp_plugin.data_spec.score_match({"subjects_data", "times_ms"}, data_format="dict") == (2, 0)
    finally:
        for name in ("_test_double_score_a", "_test_double_score_b"):
            try:
                plugins.unregister_plugin(name)
            except KeyError:
                pass


def test_plugin_data_spec_alt_required_fields_and_generic_validation():
    from brainplot import plugins

    gfp_spec = plugins.get_plugin("templates_gfp").data_spec
    share_spec = plugins.get_plugin("templates_ribbon_share").data_spec

    # alt_required_fields is restored on PluginDataSpec
    assert gfp_spec.alt_required_fields == (("subjects_data", "times_ms"),)
    assert share_spec.alt_required_fields == (("subjects_data", "times_ms"),)

    # Primary required fields via nested record list pass generic validation
    plugins.validate_plugin_payload(
        "templates_gfp",
        {"times_ms": [0.0, 10.0], "approaches": [{"gfp": [0.5, 0.6], "templates": [[1.0]]}]},
    )

    # Alternative required fields pass generic validation
    plugins.validate_plugin_payload(
        "templates_gfp",
        {"subjects_data": [[0.1, 0.2]], "times_ms": [0.0, 10.0]},
    )

    # Missing or None required fields fail cleanly with ValueError
    with pytest.raises(ValueError, match="missing required field"):
        plugins.validate_plugin_payload("templates_gfp", {"times_ms": [0.0, 10.0], "subjects_data": None})

    # Unsupported format fails cleanly
    with pytest.raises(ValueError, match="does not support format"):
        plugins.validate_plugin_payload(
            "templates_gfp",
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
    assert "templates_gfp" in report["matched_plugins"]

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
        assert not info.module.startswith("brainplot._spec."), f"Stale _spec module in {mod_key}: {info.module}"
        assert importlib.import_module(info.module) is not None
        assert info.cli_command == "", f"Expected Python-API-only cli_command for {mod_key}, got {info.cli_command!r}"

    # Verify legacy v4 flat aliases were removed in v5.0
    assert not hasattr(bp, "_LEGACY_SLIDE_EXPORTS")
    assert not hasattr(bp, "_LEGACY_RENDER_EXPORTS")
    for alias in ("erp_explore", "plot_erp_waveform", "plot_behavior", "topomap", "segment"):
        assert not hasattr(bp, alias), f"Legacy alias should be removed in v5.0: {alias}"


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

    gfp_spec = plugins.get_plugin("templates_gfp").data_spec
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
    plugins.validate_plugin_payload("templates_gfp", mixed_nested)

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


# ---------------------------------------------------------------------------
# 4. Adversarial contract guard tests (fenced commands, dynamic imports,
#    constant folding, Windows escaped paths, non-whitespace delimiters,
#    zero allowlist)
# ---------------------------------------------------------------------------


def test_contract_guard_has_no_legacy_allowlist():
    guard = _load_script_module("check_skill_library_contract.py")
    assert not hasattr(guard, "_LEGACY_ADVISORY_ALLOWLIST")
    assert not hasattr(guard, "_is_allowlisted_legacy_line")


def test_contract_guard_fenced_and_reference_doc_commands(tmp_path: Path):
    guard = _load_script_module("check_skill_library_contract.py")
    repo = _make_minimal_valid_repo(tmp_path)
    original_skill = (repo / "SKILL.md").read_text(encoding="utf-8")

    # 1. Legitimate comments, prompts, placeholders, prose, and python blocks must NOT false-positive
    safe_additions = (
        "\nProse mentions brainplot and `import brainplot as bp` and `from brainplot import erp`.\n"
        "Placeholders: `brainplot <subcommand>` and `brainplot <inspect|validate|plot> <spec.json>`.\n"
        "```bash\n"
        "# brainplot fake-in-comment spec.json\n"
        "$ brainplot plot spec.json\n"
        "MPLBACKEND=Agg python -m brainplot.cli inspect data/\n"
        "brainplot --accessible version\n"
        "```\n"
        "```python\n"
        "import brainplot as bp\n"
        "brainplot_var = 'brainplot fake-in-python-fence'\n"
        "```\n"
    )
    (repo / "SKILL.md").write_text(original_skill + safe_additions, encoding="utf-8")
    (repo / "brain-plot" / "SKILL.md").write_text(original_skill + safe_additions, encoding="utf-8")
    assert guard.check_contract(repo) == []

    # 2. Fake commands in fenced code blocks (bash, sh, shell, console, unlabeled) in SKILL.md
    for lang in ("bash", "sh", "shell", "console", ""):
        fenced_fake = f"{original_skill}\n```{lang}\n$ brainplot phantom-{lang or 'unlabeled'} spec.json\n```\n"
        (repo / "SKILL.md").write_text(fenced_fake, encoding="utf-8")
        (repo / "brain-plot" / "SKILL.md").write_text(fenced_fake, encoding="utf-8")
        errors = guard.check_contract(repo)
        expected_cmd = f"phantom-{lang or 'unlabeled'}"
        assert any(expected_cmd in e for e in errors), (lang, errors)

    # 3. Fake `python -m brainplot.cli` subcommand in unlabeled fence
    py_cli_fake = f"{original_skill}\n```\npython -m brainplot.cli ghost-cli-cmd spec.json\n```\n"
    (repo / "SKILL.md").write_text(py_cli_fake, encoding="utf-8")
    (repo / "brain-plot" / "SKILL.md").write_text(py_cli_fake, encoding="utf-8")
    errors = guard.check_contract(repo)
    assert any("ghost-cli-cmd" in e for e in errors), errors

    # Restore clean SKILL.md
    (repo / "SKILL.md").write_text(original_skill, encoding="utf-8")
    (repo / "brain-plot" / "SKILL.md").write_text(original_skill, encoding="utf-8")
    assert guard.check_contract(repo) == []

    # 4. Fake command in brain-plot/references/erp.md (fenced + inline + double-backtick)
    erp_ref = repo / "brain-plot" / "references" / "erp.md"
    erp_ref.write_text(
        "# ERP\n\n```bash\nbrainplot fake-ref-cmd spec.json\n```\n",
        encoding="utf-8",
    )
    errors = guard.check_contract(repo)
    assert any("brain-plot/references/erp.md" in e and "fake-ref-cmd" in e for e in errors), errors

    erp_ref.write_text(
        "# ERP\n\nRun `brainplot fake-inline-ref-cmd spec.json` or ``brainplot fake-double-bt spec.json``.\n",
        encoding="utf-8",
    )
    errors = guard.check_contract(repo)
    assert any("brain-plot/references/erp.md" in e and "fake-inline-ref-cmd" in e for e in errors), errors
    assert any("brain-plot/references/erp.md" in e and "fake-double-bt" in e for e in errors), errors
    erp_ref.unlink()
    assert guard.check_contract(repo) == []

    # 5. Space-separated value-taking global CLI options before <subcommand>
    assert guard.extract_documented_cli_subcommands("`brainplot --style brain-paper plot spec.json`") == {"plot"}
    assert guard.extract_documented_cli_subcommands(
        "`brainplot --tone warm --polarity negative_up plot spec.json`"
    ) == {"plot"}
    assert guard.extract_documented_cli_subcommands("`brainplot --style=brain-paper --accessible plot spec.json`") == {
        "plot"
    }
    assert guard.extract_documented_cli_subcommands("`brainplot --style plot fake-cmd`") == {"fake-cmd"}
    assert guard.extract_documented_cli_subcommands("``brainplot --panel-label-case upper plot spec.json``") == {"plot"}

    valid_global_opt = original_skill + "\nTry `brainplot --style brain-paper plot spec.json`.\n"
    (repo / "SKILL.md").write_text(valid_global_opt, encoding="utf-8")
    (repo / "brain-plot" / "SKILL.md").write_text(valid_global_opt, encoding="utf-8")
    assert guard.check_contract(repo) == []

    bypass_global_opt = original_skill + "\nTry `brainplot --style plot fake-cmd`.\n"
    (repo / "SKILL.md").write_text(bypass_global_opt, encoding="utf-8")
    (repo / "brain-plot" / "SKILL.md").write_text(bypass_global_opt, encoding="utf-8")
    errors = guard.check_contract(repo)
    assert any("fake-cmd" in e for e in errors), errors


def test_contract_guard_dynamic_imports_constant_folding_and_windows_delimiters(tmp_path: Path):
    guard = _load_script_module("check_skill_library_contract.py")
    repo = _make_minimal_valid_repo(tmp_path)
    assert guard.check_contract(repo) == []

    probe = repo / "brainplot" / "adversarial_probe.py"

    # 1. Dynamic imports (including string concatenation, f-strings, join, and aliased imports)
    dynamic_cases = [
        'import importlib\nmod = importlib.import_module("test" + ".fake_fixture")\n',
        'mod = __import__("tests.x")\n',
        'from importlib import import_module as im\nmod = im("".join(["tests", ".helpers"]))\n',
        'import importlib\nmod = importlib.import_module(".sub", package="tests")\n',
        'import importlib.util\nspec = importlib.util.spec_from_file_location("tests.bad", "/tmp/x.py")\n',
        'import importlib.util\nspec = importlib.util.spec_from_file_location("ok_mod", "tests/" + "data/foo.py")\n',
        'import importlib.util\nspec = importlib.util.spec_from_file_location("ok_mod", "tests/conftest.py")\n',
        'import importlib.util\nspec = importlib.util.spec_from_file_location("ok_mod", "test/helpers.py")\n',
        'import importlib.util\nspec = importlib.util.spec_from_file_location("ok_mod", "brain-plot/helper.py")\n',
        'import importlib.util\nspec = importlib.util.spec_from_file_location("ok_mod", "evals/runner.py")\n',
        'import runpy\nrunpy.run_module("tests.runner")\n',
    ]
    for snippet in dynamic_cases:
        probe.write_text(snippet, encoding="utf-8")
        errors = guard.check_contract(repo)
        assert any("forbidden dynamic import" in e and "adversarial_probe.py" in e for e in errors), (snippet, errors)

    # 2. Constant-folded & implicit/escaped string references
    folded_cases = [
        ('GUIDE = "SKILL" + ".md"\n', "SKILL.md reference"),
        ('GUIDE = "SKILL" ".md"\n', "SKILL.md reference"),
        ('GUIDE = "\\x53KILL.md"\n', "SKILL.md reference"),
        ('FIX = (\n    "tests/"\n    "data/foo.set"\n)\n', "tests/ fixture reference"),
        ("GUIDE = f\"{'SKILL'}.md\"\n", "SKILL.md reference"),
        ('GUIDE = "".join(["SKILL", ".md"])\n', "SKILL.md reference"),
        ('EVAL_DIR = "/".join(["brain-plot", "evals"])\n', "evals reference"),
        ('FIX = "tests" + "/data/sample.set"\n', "tests/ fixture reference"),
    ]
    for snippet, expected_label in folded_cases:
        probe.write_text(snippet, encoding="utf-8")
        errors = guard.check_contract(repo)
        assert any(expected_label in e and "adversarial_probe.py" in e for e in errors), (snippet, errors)

    # 3. Escaped double-backslash Windows fixture path and backtick/`=` delimiters
    regex_cases = [
        'WIN_FIXTURE = "tests\\\\data\\\\foo.set"\n',
        "# see `tests/data/foo`\n",
        "# path=tests/data/foo\n",
    ]
    for snippet in regex_cases:
        probe.write_text(snippet, encoding="utf-8")
        errors = guard.check_contract(repo)
        assert any("tests/ fixture reference" in e and "adversarial_probe.py" in e for e in errors), (snippet, errors)

    # 4. Safe non-matching paths & legitimate dynamic variable imports must NOT false-positive
    probe.write_text(
        "import importlib\n"
        'SAFE_PATH = "astests/data/foo"\n'
        "def load_plugin(mod_name: str):\n"
        "    return importlib.import_module(mod_name)\n"
        'MPL = importlib.import_module("matplotlib")\n',
        encoding="utf-8",
    )
    assert guard.check_contract(repo) == []
    probe.unlink()


# ---------------------------------------------------------------------------
# 5. .githooks/pre-commit rule-based routing & coverage guard
# ---------------------------------------------------------------------------


def _load_pre_commit_module():
    hook_path = REPO_ROOT / ".githooks" / "pre-commit"
    loader = importlib.machinery.SourceFileLoader("_test_pre_commit_hook", str(hook_path))
    spec = importlib.util.spec_from_loader("_test_pre_commit_hook", loader)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def test_pre_commit_routes_all_seven_new_suites_and_contract_checks():
    hook = _load_pre_commit_module()

    expected_routes = {
        "SKILL.md": "tests/test_skill_contract_and_plugins.py",
        "brain-plot/SKILL.md": "tests/test_skill_contract_and_plugins.py",
        "brain-plot/references/erp.md": "tests/test_skill_contract_and_plugins.py",
        "scripts/check_skill_library_contract.py": "tests/test_skill_contract_and_plugins.py",
        "scripts/sync_skill_docs.py": "tests/test_skill_contract_and_plugins.py",
        "brainplot/_qa.py": "tests/test_tiered_qa_and_display.py",
        "brainplot/_display.py": "tests/test_tiered_qa_and_display.py",
        "brainplot/_style.py": "tests/test_systematic_breakpoints.py",
        "brainplot/ppt.py": "tests/test_systematic_breakpoints.py",
        "brainplot/compute.py": "tests/test_last_mile_compute.py",
        "brainplot/mosaic.py": "tests/test_canvas_blocks_and_mosaic.py",
        "brainplot/_pipeline.py": "tests/test_api_ergonomics_phase1.py",
        "brainplot/erp.py": "tests/test_erp_joint.py",
        "brainplot/_readers/bids.py": "tests/test_ingest_mne_and_bids.py",
        "brainplot/cli.py": "tests/test_lazy_imports_and_cli.py",
        "brainplot/__init__.py": "tests/test_lazy_imports_and_cli.py",
    }

    for staged_file, expected_suite in expected_routes.items():
        routed = hook.route_tests([staged_file])
        assert expected_suite in routed, (staged_file, expected_suite, routed)
        assert hook.should_run_skill_contract([staged_file]), f"Expected contract guard for {staged_file}"

    # Verify unrelated docs do not unnecessarily trigger Skill contract checks
    assert not hook.should_run_skill_contract(["README.md"])

    # Verify core v5.0 suites are present in the global routed set
    core_v5_suites = {
        "tests/test_skill_contract_and_plugins.py",
        "tests/test_last_mile_compute.py",
        "tests/test_canvas_blocks_and_mosaic.py",
        "tests/test_tiered_qa_and_display.py",
        "tests/test_lazy_imports_and_cli.py",
        "tests/test_erp_joint.py",
        "tests/test_ingest_mne_and_bids.py",
        "tests/test_systematic_breakpoints.py",
        "tests/test_api_ergonomics_phase1.py",
        "tests/test_api_ergonomics_phase2.py",
    }
    assert core_v5_suites.issubset(hook.all_routed_test_targets())


def test_pre_commit_routing_coverage_guard():
    hook = _load_pre_commit_module()
    routed = hook.all_routed_test_targets()
    all_top_level_tests = {f"tests/{p.name}" for p in sorted((REPO_ROOT / "tests").glob("test_*.py"))}

    # 1. Every routed test target must exist on disk
    missing_targets = sorted(routed - all_top_level_tests)
    assert not missing_targets, f".githooks/pre-commit references missing test(s): {missing_targets}"

    # 2. Explicit CI-only / cross-cutting suites; any NEW top-level tests/test_*.py must be routed in pre-commit
    ci_only_suites = {
        "tests/test_audit_2026.py",
        "tests/test_erp_topo_grid.py",
        "tests/test_hard_gate_qa.py",
        "tests/test_layered_api.py",
        "tests/test_layout.py",
        "tests/test_layout_and_regressions.py",
        "tests/test_scientific_ingestion_fixes.py",
        "tests/test_short_segment_merge.py",
        "tests/test_slide_and_unified_entry.py",
        "tests/test_style_context_propagation.py",
        "tests/test_wave2_remediation.py",
        "tests/test_wave3_mne_api.py",
        "tests/test_wave4_polish_and_edge_cases.py",
    }
    unrouted_new = sorted(all_top_level_tests - routed - ci_only_suites)
    assert not unrouted_new, (
        f"Top-level test suite(s) are not routed in .githooks/pre-commit: {unrouted_new}. "
        "Add a routing rule in .githooks/pre-commit (or document as CI-only if genuinely cross-cutting)."
    )

    # 3. A new module names its own tests; these older ones have only the general ones of their folder
    general = {f"brainplot/{m}.py" for m in ("_adapters", "_check_env", "_color", "_house", "_safe_query")}
    general |= {f"brainplot/_render/{m}.py" for m in ("__init__", "_axes", "decoding", "microstate_comparison")}
    readers = ("__init__", "besa", "besa_run", "cartool", "eeglab", "fieldtrip", "schema", "validation")
    general |= {f"brainplot/_readers/{m}.py" for m in readers}
    modules = {p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "brainplot").rglob("*.py")}
    unnamed = sorted(modules - set(hook.EXPLICIT_TEST_MAP) - general)
    assert not unnamed, f"name the tests of these modules in EXPLICIT_TEST_MAP of .githooks/pre-commit: {unnamed}"


def test_pre_commit_deletion_only_staged_changes_trigger_contract_and_routing():
    hook = _load_pre_commit_module()

    # Deletion-only staged changes (empty ACMR, non-empty ACMRD) must still run
    # Skill-Library contract checks and route tests, while skipping .md ctrl scan & ruff.
    deleted_only = ["brain-plot/references/erp.md"]
    assert hook.should_run_skill_contract(deleted_only)
    assert "tests/test_skill_contract_and_plugins.py" in hook.route_tests(deleted_only)

    deleted_skill = ["brain-plot/SKILL.md"]
    assert hook.should_run_skill_contract(deleted_skill)
    assert "tests/test_skill_contract_and_plugins.py" in hook.route_tests(deleted_skill)

    # Verify main() queries ACMR for existing-file checks and ACMRD for contract/test routing
    recorded_cmds: list[list[str]] = []
    git_calls: list[tuple[str, ...]] = []

    def _fake_git(*args: str) -> bytes:
        git_calls.append(args)
        if args == ("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"):
            return b""
        if args == ("diff", "--cached", "--name-only", "--diff-filter=ACMRD", "-z"):
            return b"brain-plot/references/erp.md\x00"
        if args[:2] == ("checkout-index", "-a"):
            prefix = args[2].split("--prefix=", 1)[1]
            snap_tests = Path(prefix) / "tests"
            snap_tests.mkdir(parents=True, exist_ok=True)
            (snap_tests / "test_skill_contract_and_plugins.py").write_text("def test_ok(): pass\n", encoding="utf-8")
            return b""
        raise AssertionError(f"Unexpected git call for deletion-only commit: {args}")

    def _fake_run(cmd: list[str], **kwargs):
        recorded_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    with patch.object(hook, "git", side_effect=_fake_git), patch.object(hook.subprocess, "run", side_effect=_fake_run):
        rc = hook.main()

    assert rc == 0
    assert ("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z") in git_calls
    assert ("diff", "--cached", "--name-only", "--diff-filter=ACMRD", "-z") in git_calls
    assert not any(call[0] == "show" for call in git_calls)
    assert any("scripts/sync_skill_docs.py" in cmd for cmd in recorded_cmds), recorded_cmds
    assert any("scripts/check_skill_library_contract.py" in cmd for cmd in recorded_cmds), recorded_cmds
    assert any("tests/test_skill_contract_and_plugins.py" in cmd for cmd in recorded_cmds), recorded_cmds


def test_commit_tests_leave_out_slow_tests_and_name_what_did_not_fit(tmp_path: Path):
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers = slow: x\n", encoding="utf-8")
    (tmp_path / "test_some.py").write_text(
        "import pytest\n@pytest.mark.slow\ndef test_slow(): assert False\ndef test_quick(): pass\n", encoding="utf-8"
    )
    (tmp_path / "test_wrong.py").write_text("def test_wrong(): assert False\n", encoding="utf-8")

    def run(stop, *files, part=0, parts=1):
        cmd = [
            sys.executable,
            str(REPO_ROOT / ".githooks/commit_tests.py"),
            str(part),
            str(parts),
            str(stop),
            "all",
            *files,
        ]
        done = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
        return done.returncode, done.stdout

    code, out = run(time.time() + 60, "test_some.py")
    assert code == 0 and "1 passed" in out and "NOT RUN" not in out
    code, out = run(0, "test_some.py", "test_wrong.py")
    assert code == 0 and "NOT RUN 1 test_wrong.py" in out
    assert run(time.time() + 60, "test_wrong.py")[0] == 1
    assert run(time.time() + 60, "test_wrong.py", part=1, parts=2)[0] == 0  # an empty share


def test_pre_commit_runs_data_tests_first_and_draws_only_the_pages_concerned():
    hook = _load_pre_commit_module()
    routed = hook.route_tests(["brainplot/tfr.py", "tests/test_eye.py"])
    order = [
        *hook.DATA_TESTS,
        hook.LOOK_TEST,
        hook.SIZE_TEST,
        "tests/test_eye.py",
        "tests/test_wave5_plotting_parity.py",
    ]
    assert routed[: len(order)] == order
    assert hook.picture_domains(["brainplot/tfr.py", "docs/figures/erp/plot_gfp.py", "README.md"]) == "erp,tfr"
    assert hook.picture_domains(["tests/baseline/figures/topo_topomap_0.png"]) == "topo"
    assert hook.picture_domains(["brainplot/tfr.py", "brainplot/_page.py"]) == "all"
    assert hook.picture_domains(["brainplot/_render/spectral.py"]) == "all"


def test_pre_commit_main_exits_1_with_stderr_when_pytest_missing(capsys: pytest.CaptureFixture[str]):
    hook = _load_pre_commit_module()
    recorded_cmds: list[list[str]] = []

    def _fake_git(*args: str) -> bytes:
        if args == ("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"):
            return b""
        if args == ("diff", "--cached", "--name-only", "--diff-filter=ACMRD", "-z"):
            return b"brain-plot/references/erp.md\x00"
        if args[:2] == ("checkout-index", "-a"):
            prefix = args[2].split("--prefix=", 1)[1]
            snap_tests = Path(prefix) / "tests"
            snap_tests.mkdir(parents=True, exist_ok=True)
            (snap_tests / "test_skill_contract_and_plugins.py").write_text("def test_ok(): pass\n", encoding="utf-8")
            return b""
        raise AssertionError(f"Unexpected git call: {args}")

    def _fake_run(cmd: list[str], **kwargs):
        recorded_cmds.append(cmd)
        if cmd == [sys.executable, "-m", "pytest", "--version"]:
            return subprocess.CompletedProcess(cmd, 1)
        return subprocess.CompletedProcess(cmd, 0)

    with patch.object(hook, "git", side_effect=_fake_git), patch.object(hook.subprocess, "run", side_effect=_fake_run):
        rc = hook.main()

    captured = capsys.readouterr()
    assert rc == 1
    assert "pytest" in captured.err
    assert "pip install -e '.[dev]'" in captured.err
    assert not any(".githooks/commit_tests.py" in cmd for cmd in recorded_cmds)


def test_pyproject_dev_extra_includes_pytest():
    import tomllib

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dev_deps = pyproject["project"]["optional-dependencies"]["dev"]
    assert "ruff" in dev_deps
    assert "pytest" in dev_deps


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
