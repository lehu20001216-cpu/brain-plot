# Plugin Registry, External Discovery & Extension Tier (`brainplot.plugins`)

Read after `SKILL.md` when inspecting registered plugins, authoring a custom domain/composite figure plugin, or working with the 8 plugin-tier / frozen-extension edge domains.

## Core Backbone vs Plugin-Tier / Frozen-Extension Modules

`brain-plot` prioritizes an **80/20 core backbone** of 4 primary EEG domains (`erp`, `topo`, `tfr`, `microstate`). Eight specialized edge modules are gently tagged in `brainplot.plugins.PLUGIN_TIER_MODULES` as **`plugin-tier` (`frozen-extension`)** while keeping 100% of their existing code, CLI commands, and all 54 legacy top-level aliases intact:

| Module Key | Tier / Status | Implementation | CLI Subcommand |
|---|---|---|---|
| `behavior` | `plugin-tier` (`frozen-extension`) | `brainplot.behavior` | `bp.behavior.plot(...)` |
| `grammar` | `plugin-tier` (`frozen-extension`) | `brainplot._spec.grammar` | `bp.behavior.plot(..., kind='grammar')` |
| `neuro_map` | `plugin-tier` (`frozen-extension`) | `brainplot._spec.neuro_map` | `bp.source.plot(..., kind='neuro_map')` |
| `decoding` | `plugin-tier` (`frozen-extension`) | `brainplot.decoding` | `bp.decoding.plot(...)` |
| `source` | `plugin-tier` (`frozen-extension`) | `brainplot.source` | `bp.source.plot(...)` |
| `sequence` | `plugin-tier` (`frozen-extension`) | `brainplot._spec.sequence` | `bp.microstate.plot(..., kind='ribbon')` |
| `topo_uncertainty` | `plugin-tier` (`frozen-extension`) | `brainplot._spec.topo_uncertainty` | `bp.topo.plot(..., kind='uncertainty')` |
| `besa` | `plugin-tier` (`frozen-extension`) | `brainplot._readers.besa_run` | `bp.stats.plot(..., kind='cluster')` |

Inspect programmatically via `brainplot.plugins.get_module_tier(name)` and `brainplot.plugins.list_plugin_tier_modules()`.

## Authoring a `PlotPlugin`

```python
from brainplot.plugins import PlotPlugin, PluginQARule, register_plugin

plugin = PlotPlugin(
    name="my_custom_panel",
    title="My Custom Composite Panel",
    description="Renders a domain-specific figure from saved analysis outputs.",
    domain="microstate",
    data_formats=(".npz", ".json", "dict"),
    required_fields=("times_ms", "signal"),
    alt_required_fields=(("subjects_data", "times_ms"),),
    optional_fields=("title", "footnote"),
    renderer=my_renderer_fn,
    qa_checks=(PluginQARule(name="bounds", check=my_qa_check),),
)
register_plugin(plugin)
```

### Generic `PluginDataSpec` Validation & Deterministic Matching

- `plugin.data_spec` returns a `PluginDataSpec` carrying `data_formats`, `required_fields`, `alt_required_fields`, and `optional_fields`.
- Call `plugin.data_spec.validate(payload, data_format=...)` or `validate_plugin_payload(plugin, payload)` to validate any payload generically against either `required_fields` or any set in `alt_required_fields`.
- `match_plugins(data_or_fields, data_format=...)` ranks matching plugins deterministically by `(matched_required_count, distinct_optional_hits, name)` without double-counting fields that appear in both required and optional sets.

## Isolated External Plugin Discovery

Third-party packages can expose plugins via:
1. Python entry points under group `brainplot.plugins` (`pyproject.toml` `[project.entry-points."brainplot.plugins"]`).
2. Comma-separated module names in the `BRAINPLOT_PLUGIN_MODULES` environment variable.

Every external plugin import/registration runs inside an isolated `try/except` block. A broken third-party plugin emits a `RuntimeWarning` and records a `PluginLoadDiagnostic` accessible via `brainplot.plugins.get_plugin_load_diagnostics()`, and **never** crashes `import brainplot.plugins`, `match_plugins()`, or `brainplot inspect`.
