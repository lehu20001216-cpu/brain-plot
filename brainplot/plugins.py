"""Unified Plot Plugin Registry for brainplot.

Provides a lightweight, extensible registry for domain-specific and composite
figure plugins, automatically integrated with ``brainplot.ingest.inspect_path``
and ``brainplot._qa.evaluate_figure``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
from typing import Any
import warnings


def _render_microstate_approach_gfp(*args: Any, **kwargs: Any) -> Any:
    from ._render.microstate_comparison import render_microstate_approach_gfp

    return render_microstate_approach_gfp(*args, **kwargs)


def _render_microstate_approach_share(*args: Any, **kwargs: Any) -> Any:
    from ._render.microstate_comparison import render_microstate_approach_share

    return render_microstate_approach_share(*args, **kwargs)


def _qa_check_topomap_circularity(*args: Any, **kwargs: Any) -> Any:
    from ._render.microstate_comparison import qa_check_topomap_circularity

    return qa_check_topomap_circularity(*args, **kwargs)


def _qa_check_gfp_bounds(*args: Any, **kwargs: Any) -> Any:
    from ._render.microstate_comparison import qa_check_gfp_bounds

    return qa_check_gfp_bounds(*args, **kwargs)


def _qa_check_share_bounds(*args: Any, **kwargs: Any) -> Any:
    from ._render.microstate_comparison import qa_check_share_bounds

    return qa_check_share_bounds(*args, **kwargs)


CORE_DOMAINS: tuple[str, ...] = ("erp", "topo", "tfr", "microstate")


@dataclass(frozen=True)
class ModuleTierInfo:
    """Lifecycle and architectural tier metadata for a brainplot module."""

    name: str
    tier: str
    status: str
    module: str
    cli_command: str
    notes: str = ""


PLUGIN_TIER_MODULES: dict[str, ModuleTierInfo] = {
    "behavior": ModuleTierInfo(
        name="behavior",
        tier="plugin-tier",
        status="frozen-extension",
        module="brainplot.behavior",
        cli_command="",
        notes="Behavioral plots (raincloud, box, bar, correlation, heatmap) via Python API.",
    ),
    "grammar": ModuleTierInfo(
        name="grammar",
        tier="plugin-tier",
        status="frozen-extension",
        module="brainplot.stats",
        cli_command="",
        notes="Statistical and declarative summary plots via brainplot.stats Python API.",
    ),
    "neuro_map": ModuleTierInfo(
        name="neuro_map",
        tier="plugin-tier",
        status="frozen-extension",
        module="brainplot.source",
        cli_command="",
        notes="NIfTI slice and volumetric neuroimaging maps via bp.source.slice().",
    ),
    "decoding": ModuleTierInfo(
        name="decoding",
        tier="plugin-tier",
        status="frozen-extension",
        module="brainplot.decoding",
        cli_command="",
        notes="MVPA decoding time-course and temporal generalization via Python API.",
    ),
    "source": ModuleTierInfo(
        name="source",
        tier="plugin-tier",
        status="frozen-extension",
        module="brainplot.source",
        cli_command="",
        notes="Source-space envelopes, time-courses, and neuroimaging slices via Python API.",
    ),
    "sequence": ModuleTierInfo(
        name="sequence",
        tier="plugin-tier",
        status="frozen-extension",
        module="brainplot.microstate",
        cli_command="",
        notes="Temporal state sequence and transition plots via brainplot.microstate Python API.",
    ),
    "topo_uncertainty": ModuleTierInfo(
        name="topo_uncertainty",
        tier="plugin-tier",
        status="frozen-extension",
        module="brainplot.topo",
        cli_command="",
        notes="Topographic uncertainty encodings via brainplot.topo Python API.",
    ),
    "besa": ModuleTierInfo(
        name="besa",
        tier="plugin-tier",
        status="frozen-extension",
        module="brainplot._readers.besa_run",
        cli_command="",
        notes="BESA Statistics cluster-run reader and converter via Python API.",
    ),
}


def list_plugin_tier_modules() -> tuple[ModuleTierInfo, ...]:
    """Return metadata for the 8 plugin-tier / frozen-extension edge modules."""
    return tuple(PLUGIN_TIER_MODULES[k] for k in sorted(PLUGIN_TIER_MODULES))


def get_module_tier(name: str) -> str:
    """Return the architectural tier (``'core'``, ``'plugin-tier'``, or ``'plugin'``) for ``name``."""
    key = name.strip().lower().replace("-", "_")
    if key in CORE_DOMAINS:
        return "core"
    if key in PLUGIN_TIER_MODULES:
        return PLUGIN_TIER_MODULES[key].tier
    if name in _REGISTRY:
        return _REGISTRY[name].tier
    return "plugin"


@dataclass(frozen=True)
class PluginLoadDiagnostic:
    """Diagnostic record captured when an external plugin fails to discover or import."""

    source: str
    error_type: str
    message: str
    entry_point: str | None = None


@dataclass(frozen=True)
class PluginDataSpec:
    """Declarative input format and required/optional field schema for a plugin."""

    data_formats: tuple[str, ...] = (".npz", ".csv", ".json", "dict")
    required_fields: tuple[str, ...] = ()
    optional_fields: tuple[str, ...] = ()
    alt_required_fields: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_formats", tuple(str(f) for f in self.data_formats))
        object.__setattr__(self, "required_fields", tuple(str(f) for f in self.required_fields))
        object.__setattr__(self, "optional_fields", tuple(str(f) for f in self.optional_fields))
        object.__setattr__(
            self,
            "alt_required_fields",
            tuple(tuple(str(f) for f in alt) for alt in self.alt_required_fields),
        )

    def all_required_sets(self) -> tuple[frozenset[str], ...]:
        """Return normalized lowercase required-field sets (primary + alternatives)."""
        sets: list[frozenset[str]] = []
        primary = frozenset(f.lower() for f in self.required_fields if f)
        if primary:
            sets.append(primary)
        for alt in self.alt_required_fields:
            alt_set = frozenset(f.lower() for f in alt if f)
            if alt_set and alt_set not in sets:
                sets.append(alt_set)
        return tuple(sets)

    def score_match(self, fields: set[str], *, data_format: str | None = None) -> tuple[int, int] | None:
        """Return ``(req_hits, distinct_opt_hits)`` if ``fields`` satisfies this spec, else ``None``.

        Fields already counted in the matched required set are excluded from optional
        hits so overlapping required/optional declarations are never double-scored.
        """
        norm_fields = {str(f).lower() for f in fields}
        if not norm_fields:
            return None
        if data_format is not None and self.data_formats:
            allowed = {f.lower() for f in self.data_formats}
            if data_format.lower() not in allowed:
                return None

        req_sets = self.all_required_sets()
        matched_reqs = [req for req in req_sets if req.issubset(norm_fields)]
        if not matched_reqs:
            return None

        opt = {f.lower() for f in self.optional_fields}
        return max((len(req), len((opt - req) & norm_fields)) for req in matched_reqs)

    def validate(
        self,
        data_or_fields: Any,
        *,
        data_format: str | None = None,
        plugin_name: str | None = None,
    ) -> list[str]:
        """Validate ``data_or_fields`` generically against this :class:`PluginDataSpec`.

        Returns a list of human-readable validation error strings (empty when valid).
        """
        label = f"Plugin {plugin_name!r}" if plugin_name else "Plugin"
        fields, inferred_fmt = _extract_fields_and_format(
            data_or_fields,
            data_format=data_format,
            ignore_none_values=True,
        )
        errors: list[str] = []

        if inferred_fmt is not None and self.data_formats:
            allowed = {f.lower() for f in self.data_formats}
            if inferred_fmt.lower() not in allowed:
                errors.append(f"{label} does not support format {inferred_fmt!r}; expected one of {sorted(allowed)}.")

        req_sets = self.all_required_sets()
        if req_sets and not any(req.issubset(fields) for req in req_sets):
            missing_per_set = [sorted(req - fields) for req in req_sets]
            best_missing = min(missing_per_set, key=lambda m: (len(m), m))
            alt_desc = " or ".join("(" + ", ".join(sorted(req)) + ")" for req in req_sets)
            errors.append(
                f"{label} is missing required field(s): {', '.join(best_missing)} (expected one of: {alt_desc})."
            )

        return errors


@dataclass(frozen=True)
class PluginQARule:
    """Named plugin-specific QA check callable."""

    name: str
    check: Callable[..., dict[str, Any] | list[dict[str, Any]]]
    description: str = ""


@dataclass(frozen=True)
class PlotPlugin:
    """Specification and renderer for a registered brain-plot plugin."""

    name: str
    title: str
    description: str
    domain: str
    data_formats: tuple[str, ...]
    required_fields: tuple[str, ...]
    renderer: Callable[..., Any]
    optional_fields: tuple[str, ...] = ()
    alt_required_fields: tuple[tuple[str, ...], ...] = ()
    qa_checks: tuple[Callable[..., Any] | PluginQARule, ...] = ()
    reference_source: str | None = None
    default_params: dict[str, Any] = field(default_factory=dict)
    tier: str = "plugin"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("PlotPlugin.name must be a non-empty string.")
        if not callable(self.renderer):
            raise TypeError(f"PlotPlugin({self.name!r}).renderer must be callable.")
        object.__setattr__(self, "data_formats", tuple(str(f) for f in self.data_formats))
        object.__setattr__(self, "required_fields", tuple(str(f) for f in self.required_fields))
        object.__setattr__(self, "optional_fields", tuple(str(f) for f in self.optional_fields))
        object.__setattr__(
            self,
            "alt_required_fields",
            tuple(tuple(str(f) for f in alt) for alt in self.alt_required_fields),
        )
        object.__setattr__(self, "qa_checks", tuple(self.qa_checks))
        object.__setattr__(self, "default_params", dict(self.default_params or {}))
        object.__setattr__(self, "tier", str(self.tier or "plugin"))

    @property
    def data_spec(self) -> PluginDataSpec:
        """Return structured :class:`PluginDataSpec` view of this plugin's input contract."""
        return PluginDataSpec(
            data_formats=self.data_formats,
            required_fields=self.required_fields,
            optional_fields=self.optional_fields,
            alt_required_fields=self.alt_required_fields,
        )


_REGISTRY: dict[str, PlotPlugin] = {}
_LOAD_DIAGNOSTICS: list[PluginLoadDiagnostic] = []
_EXTERNAL_DISCOVERED: bool = False


def _record_load_failure(
    source: str,
    exc: BaseException,
    *,
    entry_point: str | None = None,
) -> PluginLoadDiagnostic:
    diag = PluginLoadDiagnostic(
        source=source,
        error_type=type(exc).__name__,
        message=str(exc),
        entry_point=entry_point,
    )
    _LOAD_DIAGNOSTICS.append(diag)
    warnings.warn(
        f"Failed to load external brainplot plugin {source!r} ({diag.error_type}: {diag.message}). "
        "Skipping broken plugin so discovery and inspect remain operational.",
        RuntimeWarning,
        stacklevel=3,
    )
    return diag


def _register_discovered_object(obj: Any) -> None:
    """Register a PlotPlugin, iterable of PlotPlugins, callable hook, or module exposing PLUGIN(S)."""
    if isinstance(obj, PlotPlugin):
        if obj.name not in _REGISTRY:
            register_plugin(obj, overwrite=False)
        return
    if callable(obj):
        returned = obj()
        if isinstance(returned, PlotPlugin):
            if returned.name not in _REGISTRY:
                register_plugin(returned, overwrite=False)
        elif isinstance(returned, Iterable) and not isinstance(returned, (str, bytes, Mapping)):
            for item in returned:
                if isinstance(item, PlotPlugin) and item.name not in _REGISTRY:
                    register_plugin(item, overwrite=False)
        return
    if isinstance(obj, Iterable) and not isinstance(obj, (str, bytes, Mapping)):
        for item in obj:
            if isinstance(item, PlotPlugin) and item.name not in _REGISTRY:
                register_plugin(item, overwrite=False)
        return
    if hasattr(obj, "PLUGIN") and isinstance(obj.PLUGIN, PlotPlugin):
        if obj.PLUGIN.name not in _REGISTRY:
            register_plugin(obj.PLUGIN, overwrite=False)
    if hasattr(obj, "PLUGINS") and isinstance(obj.PLUGINS, Iterable):
        for item in obj.PLUGINS:
            if isinstance(item, PlotPlugin) and item.name not in _REGISTRY:
                register_plugin(item, overwrite=False)


def discover_external_plugins(
    *,
    force: bool = False,
    entry_point_group: str = "brainplot.plugins",
    env_var: str = "BRAINPLOT_PLUGIN_MODULES",
) -> list[PluginLoadDiagnostic]:
    """Discover external plugins from entry points and ``BRAINPLOT_PLUGIN_MODULES``.

    Every external import or registration runs inside an isolated ``try/except``
    so a broken third-party plugin emits a warning and records a
    :class:`PluginLoadDiagnostic` without crashing ``brainplot inspect`` or import.
    """
    global _EXTERNAL_DISCOVERED
    if _EXTERNAL_DISCOVERED and not force:
        return list(_LOAD_DIAGNOSTICS)

    if force:
        _LOAD_DIAGNOSTICS.clear()
    _EXTERNAL_DISCOVERED = True

    # 1. Python package entry points
    try:
        eps = importlib.metadata.entry_points(group=entry_point_group)
    except Exception as exc:
        _record_load_failure(f"entry_point_group:{entry_point_group}", exc)
        eps = ()

    for ep in eps:
        ep_name = getattr(ep, "name", repr(ep))
        try:
            loaded = ep.load()
            _register_discovered_object(loaded)
        except Exception as exc:
            _record_load_failure(f"entry_point:{ep_name}", exc, entry_point=ep_name)

    # 2. Environment-configured plugin modules (comma-separated)
    raw_modules = os.environ.get(env_var, "").strip()
    if raw_modules:
        for mod_name in (part.strip() for part in raw_modules.split(",") if part.strip()):
            try:
                mod = importlib.import_module(mod_name)
                _register_discovered_object(mod)
            except Exception as exc:
                _record_load_failure(f"module:{mod_name}", exc)

    return list(_LOAD_DIAGNOSTICS)


def get_plugin_load_diagnostics() -> list[PluginLoadDiagnostic]:
    """Return a copy of all recorded external plugin load diagnostics."""
    return list(_LOAD_DIAGNOSTICS)


def register_plugin(plugin: PlotPlugin, *, overwrite: bool = False) -> PlotPlugin:
    """Register a :class:`PlotPlugin` in the global registry.

    Raises :class:`ValueError` if a plugin with the same ``name`` is already
    registered and ``overwrite=False``.
    """
    if not isinstance(plugin, PlotPlugin):
        raise TypeError(f"Expected a PlotPlugin instance, got {type(plugin).__name__}.")
    if plugin.name in _REGISTRY and not overwrite:
        raise ValueError(f"Plugin {plugin.name!r} is already registered; pass overwrite=True to replace it.")
    _REGISTRY[plugin.name] = plugin
    return plugin


def unregister_plugin(name: str) -> None:
    """Remove a registered plugin by ``name``. Raises :class:`KeyError` if absent."""
    if name not in _REGISTRY:
        raise KeyError(f"Plugin {name!r} is not registered.")
    del _REGISTRY[name]


_OLD_PLUGINS = {"microstate_approach_gfp": "templates_gfp", "microstate_approach_share": "templates_ribbon_share"}


def get_plugin(name: str) -> PlotPlugin:
    """Retrieve a registered :class:`PlotPlugin` by ``name``."""
    discover_external_plugins()
    if name in _OLD_PLUGINS and name not in _REGISTRY:
        from ._namespace import warn_renamed

        warn_renamed(f"plugin {name!r}", f"{_OLD_PLUGINS[name]!r}")
        name = _OLD_PLUGINS[name]
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"Unknown plugin {name!r}; registered: {sorted(_REGISTRY)}") from exc


def list_plugins(*, domain: str | None = None) -> list[PlotPlugin]:
    """Return registered plugins sorted by name, optionally filtered by ``domain``."""
    discover_external_plugins()
    plugins = list(_REGISTRY.values())
    if domain is not None:
        target = domain.strip().lower()
        plugins = [p for p in plugins if p.domain.strip().lower() == target]
    return sorted(plugins, key=lambda p: p.name)


def _extract_record_list_keys(
    records: list[Any] | tuple[Any, ...],
    *,
    ignore_none_values: bool,
) -> set[str]:
    """Extract normalized lowercase keys from a non-empty sequence of mapping records."""
    if not records or not isinstance(records[0], Mapping):
        return set()
    if ignore_none_values:
        common_keys = {str(rk).lower() for rk, rv in records[0].items() if rv is not None}
        for rec in records[1:]:
            if not isinstance(rec, Mapping):
                return set()
            common_keys &= {str(rk).lower() for rk, rv in rec.items() if rv is not None}
        return common_keys
    return {str(rk).lower() for rk in records[0].keys()}


def _extract_fields_and_format(
    data_or_fields: Any,
    *,
    data_format: str | None = None,
    ignore_none_values: bool = False,
) -> tuple[set[str], str | None]:
    """Extract normalized field/key names and optional format tag from data, file path, or field list."""
    fmt = data_format.lower() if isinstance(data_format, str) else None

    if isinstance(data_or_fields, Mapping):
        fields: set[str] = set()
        for k, v in data_or_fields.items():
            if ignore_none_values and v is None:
                continue
            fields.add(str(k).lower())
            # Generic nested record-list inspection (supports any composite plugin payload
            # such as list[dict] collections without hardcoding plugin-specific key names).
            if isinstance(v, (list, tuple)) and v and isinstance(v[0], Mapping):
                fields.update(_extract_record_list_keys(v, ignore_none_values=ignore_none_values))
        return fields, fmt or "dict"

    if isinstance(data_or_fields, (str, os.PathLike)):
        p = Path(data_or_fields)
        if p.exists() and p.is_file():
            suf = p.suffix.lower()
            fmt = fmt or suf
            if suf == ".npz":
                import numpy as np

                with np.load(p, allow_pickle=False) as z:
                    return {str(k).lower() for k in z.files}, fmt
            if suf == ".json":
                obj = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(obj, Mapping):
                    return _extract_fields_and_format(
                        obj,
                        data_format=fmt,
                        ignore_none_values=ignore_none_values,
                    )
                if isinstance(obj, list) and obj and isinstance(obj[0], Mapping):
                    return _extract_record_list_keys(obj, ignore_none_values=ignore_none_values), fmt
                return set(), fmt
            if suf in (".csv", ".tsv"):
                import pandas as pd

                sep = "\t" if suf == ".tsv" else ","
                df = pd.read_csv(p, sep=sep, nrows=5)
                return {str(c).lower() for c in df.columns}, fmt
            return set(), fmt
        # Treat non-existent string as a single field name
        return {str(data_or_fields).lower()}, fmt

    if hasattr(data_or_fields, "columns"):
        # pandas DataFrame
        return {str(c).lower() for c in data_or_fields.columns}, fmt

    if isinstance(data_or_fields, Iterable):
        return {str(item).lower() for item in data_or_fields}, fmt

    return set(), fmt


def validate_plugin_payload(
    plugin: str | PlotPlugin,
    data_or_fields: Any,
    *,
    data_format: str | None = None,
) -> None:
    """Validate ``data_or_fields`` generically using ``plugin.data_spec``.

    Raises :class:`ValueError` with missing field or format details if validation fails.
    """
    resolved = plugin if isinstance(plugin, PlotPlugin) else get_plugin(plugin)
    errors = resolved.data_spec.validate(
        data_or_fields,
        data_format=data_format,
        plugin_name=resolved.name,
    )
    if errors:
        raise ValueError("; ".join(errors))


def match_plugins(data_or_fields: Any, *, data_format: str | None = None) -> list[PlotPlugin]:
    """Return registered plugins matching the available fields/keys and optional format.

    Results are ordered from most specific (most matched required fields, then most
    distinct optional fields without double-counting required fields) to least specific,
    breaking ties alphabetically by plugin name.
    """
    discover_external_plugins()
    fields, inferred_fmt = _extract_fields_and_format(data_or_fields, data_format=data_format)
    if not fields:
        return []

    scored: list[tuple[int, int, str, PlotPlugin]] = []
    for plugin in _REGISTRY.values():
        score = plugin.data_spec.score_match(fields, data_format=inferred_fmt)
        if score is None:
            continue
        req_hits, opt_hits = score
        scored.append((-req_hits, -opt_hits, plugin.name, plugin))
    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in scored]


def render_plugin(
    name: str,
    data: Any,
    *,
    ax: Any = None,
    fig: Any = None,
    ppt: Any = None,
    validate_qa: bool = True,
    validate_data: bool = False,
    **kwargs: Any,
) -> Any:
    """Render a registered plugin by ``name``, stamp plugin metadata, and run QA checks."""
    plugin = get_plugin(name)
    if validate_data:
        validate_plugin_payload(plugin, data)
    merged = dict(plugin.default_params)
    merged.update(kwargs)
    result = plugin.renderer(data, ax=ax, fig=fig, ppt=ppt, **merged)
    target_fig = getattr(result, "fig", result)
    if target_fig is not None and hasattr(target_fig, "axes"):
        target_fig._brainplot_plugin = plugin.name
        from ._qa import evaluate_figure

        qa = evaluate_figure(target_fig, plugin=plugin.name)
        target_fig._brainplot_qa = qa
        if validate_qa and qa["fail_count"] > 0:
            failed = [f"{c['check_id']}: {c['observed']}" for c in qa["checks"] if c["severity"] == "FAIL"]
            raise ValueError(f"Plugin {plugin.name!r} failed hard-gate QA: {'; '.join(failed)}")
    return result


def _normalize_qa_record(raw: Mapping[str, Any], default_id: str) -> dict[str, Any]:
    severity = str(raw.get("severity", "PASS")).upper()
    if severity not in ("PASS", "WARN", "FAIL"):
        severity = "WARN"
    return {
        "check_id": str(raw.get("check_id", default_id)),
        "panel_id": str(raw.get("panel_id", "figure")),
        "severity": severity,
        "observed": str(raw.get("observed", "")),
        "expected": str(raw.get("expected", "")),
        "fix": str(raw.get("fix", "none")),
        "status": str(raw.get("status", "ok" if severity == "PASS" else "needs_fix")),
        "diagnostics": list(raw.get("diagnostics", [])),
    }


def run_plugin_qa_checks(
    fig: Any,
    *,
    plugin: str | PlotPlugin | None = None,
    spec: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Execute plugin-specific QA checks for ``fig`` and return normalized QA check dicts."""
    resolved: PlotPlugin | None = None
    if isinstance(plugin, PlotPlugin):
        resolved = plugin
    elif isinstance(plugin, str):
        resolved = get_plugin(plugin)
    else:
        stamped = getattr(fig, "_brainplot_plugin", None)
        if isinstance(stamped, str) and stamped in _REGISTRY:
            resolved = _REGISTRY[stamped]

    if resolved is None or not resolved.qa_checks:
        return []

    context = {"spec": dict(spec or {}), "plugin": resolved.name}
    out: list[dict[str, Any]] = []
    for idx, rule in enumerate(resolved.qa_checks):
        if isinstance(rule, PluginQARule):
            fn = rule.check
            default_id = f"plugin_{resolved.name}_{rule.name}"
        else:
            fn = rule
            default_id = f"plugin_{resolved.name}_{getattr(fn, '__name__', idx)}"
        res = fn(fig, context)
        if res is None:
            continue
        if isinstance(res, Mapping):
            out.append(_normalize_qa_record(res, default_id))
        elif isinstance(res, Iterable):
            for sub_idx, item in enumerate(res):
                if isinstance(item, Mapping):
                    out.append(_normalize_qa_record(item, f"{default_id}_{sub_idx}"))
    return out


# ---------------------------------------------------------------------------
# Built-in composite microstate plugins (Slides 14 & 15)
# ---------------------------------------------------------------------------


def _register_builtin_plugins() -> None:
    register_plugin(
        PlotPlugin(
            name="templates_gfp",
            title="Microstate Approach Comparison: Templates & GFP",
            description=(
                "Multi-approach (default 2x4) microstate comparison grid with circular "
                "framed scalp topomaps, spatial correlation labels (warning red below "
                "threshold), back-fitted state-colored GFP curves, GEV annotations, "
                "and shared bottom-left legend."
            ),
            domain="microstate",
            data_formats=(".npz", ".json", "dict"),
            required_fields=("approaches", "times_ms", "gfp"),
            alt_required_fields=(("subjects_data", "times_ms"),),
            optional_fields=(
                "subjects_data",
                "smooth_window",
                "smooth_lambda",
                "min_ms",
                "k_states",
                "state_names",
                "state_colors",
                "info",
                "ch_names",
                "montage",
                "sphere",
                "title",
                "footnote",
                "gev",
                "correlations",
                "segmentation",
                "templates",
            ),
            renderer=_render_microstate_approach_gfp,
            qa_checks=(
                PluginQARule(
                    name="topomap_circularity",
                    check=_qa_check_topomap_circularity,
                    description="All scalp topomap axes maintain 1.000 circularity.",
                ),
                PluginQARule(
                    name="gfp_bounds",
                    check=_qa_check_gfp_bounds,
                    description="GEV in [0, 1] and spatial correlations r in [-1, 1].",
                ),
            ),
            reference_source="progress_2026-12-15.pptx Slide 14 (No-Go Templates and GFP: All Eight Approaches)",
            default_params={"corr_warn_threshold": 0.50},
        ),
        overwrite=True,
    )

    register_plugin(
        PlotPlugin(
            name="templates_ribbon_share",
            title="Microstate Approach Comparison: Templates, Subject Ribbon & Share",
            description=(
                "Multi-approach (default 2x4) microstate comparison grid with shared "
                "top horizontal legend, width-aware wrapped titles, circular framed "
                "scalp topomaps, multi-subject sequence ribbon matrices, and stacked "
                "state share trajectories over time."
            ),
            domain="microstate",
            data_formats=(".npz", ".json", "dict"),
            required_fields=("approaches", "times_ms", "subject_sequences", "share"),
            alt_required_fields=(("subjects_data", "times_ms"),),
            optional_fields=(
                "subjects_data",
                "smooth_window",
                "smooth_lambda",
                "min_ms",
                "subject_order",
                "k_states",
                "state_names",
                "state_colors",
                "info",
                "ch_names",
                "montage",
                "sphere",
                "title",
                "footnote",
                "templates",
            ),
            renderer=_render_microstate_approach_share,
            qa_checks=(
                PluginQARule(
                    name="topomap_circularity",
                    check=_qa_check_topomap_circularity,
                    description="All scalp topomap axes maintain 1.000 circularity.",
                ),
                PluginQARule(
                    name="share_bounds",
                    check=_qa_check_share_bounds,
                    description="Stacked state share values lie in [0, 1] and sum to 1.0.",
                ),
            ),
            reference_source="progress_2026-12-15.pptx Slide 15 (Go Templates and Child Share: Eight Approaches)",
            default_params={},
        ),
        overwrite=True,
    )


_register_builtin_plugins()


__all__ = [
    "CORE_DOMAINS",
    "ModuleTierInfo",
    "PLUGIN_TIER_MODULES",
    "PlotPlugin",
    "PluginDataSpec",
    "PluginLoadDiagnostic",
    "PluginQARule",
    "build_demo_approach_data_from_eegbci",  # noqa: F822 (lazy PEP 562 export)
    "discover_external_plugins",
    "get_module_tier",
    "get_plugin",
    "get_plugin_load_diagnostics",
    "list_plugin_tier_modules",
    "list_plugins",
    "match_plugins",
    "register_plugin",
    "render_plugin",
    "run_plugin_qa_checks",
    "unregister_plugin",
    "validate_plugin_payload",
]


def __getattr__(name: str) -> Any:
    if name == "build_demo_approach_data_from_eegbci":
        from ._render.microstate_comparison import build_demo_approach_data_from_eegbci

        globals()[name] = build_demo_approach_data_from_eegbci
        return build_demo_approach_data_from_eegbci
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
