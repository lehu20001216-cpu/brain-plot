"""Unified Plot Plugin Registry for brainplot.

Provides a lightweight, extensible registry for domain-specific and composite
figure plugins, automatically integrated with ``brainplot.ingest.inspect_path``
and ``brainplot._qa.evaluate_figure``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any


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


@dataclass(frozen=True)
class PluginDataSpec:
    """Declarative input format and required/optional field schema for a plugin."""

    data_formats: tuple[str, ...] = (".npz", ".csv", ".json", "dict")
    required_fields: tuple[str, ...] = ()
    optional_fields: tuple[str, ...] = ()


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

    @property
    def data_spec(self) -> PluginDataSpec:
        """Return structured :class:`PluginDataSpec` view of this plugin's input contract."""
        return PluginDataSpec(
            data_formats=self.data_formats,
            required_fields=self.required_fields,
            optional_fields=self.optional_fields,
        )


_REGISTRY: dict[str, PlotPlugin] = {}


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


def get_plugin(name: str) -> PlotPlugin:
    """Retrieve a registered :class:`PlotPlugin` by ``name``."""
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"Unknown plugin {name!r}; registered: {sorted(_REGISTRY)}") from exc


def list_plugins(*, domain: str | None = None) -> list[PlotPlugin]:
    """Return registered plugins sorted by name, optionally filtered by ``domain``."""
    plugins = list(_REGISTRY.values())
    if domain is not None:
        target = domain.strip().lower()
        plugins = [p for p in plugins if p.domain.strip().lower() == target]
    return sorted(plugins, key=lambda p: p.name)


def _extract_fields_and_format(
    data_or_fields: Any,
    *,
    data_format: str | None = None,
) -> tuple[set[str], str | None]:
    """Extract normalized field/key names and optional format tag from data, file path, or field list."""
    fmt = data_format.lower() if isinstance(data_format, str) else None

    if isinstance(data_or_fields, Mapping):
        fields = {str(k).lower() for k in data_or_fields.keys()}
        approaches = data_or_fields.get("approaches")
        if isinstance(approaches, (list, tuple)) and approaches and isinstance(approaches[0], Mapping):
            fields.update(str(k).lower() for k in approaches[0].keys())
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
                    return _extract_fields_and_format(obj, data_format=fmt)
                if isinstance(obj, list) and obj and isinstance(obj[0], Mapping):
                    return {str(k).lower() for k in obj[0].keys()}, fmt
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


def match_plugins(data_or_fields: Any, *, data_format: str | None = None) -> list[PlotPlugin]:
    """Return registered plugins matching the available fields/keys and optional format.

    Results are ordered from most specific (most matched required + optional
    fields) to least specific, breaking ties alphabetically by plugin name.
    """
    fields, inferred_fmt = _extract_fields_and_format(data_or_fields, data_format=data_format)
    if not fields:
        return []

    scored: list[tuple[int, int, str, PlotPlugin]] = []
    for plugin in _REGISTRY.values():
        candidate_reqs = [
            {f.lower() for f in plugin.required_fields},
            *({f.lower() for f in alt} for alt in plugin.alt_required_fields),
        ]
        matched_reqs = [req for req in candidate_reqs if req and req.issubset(fields)]
        if not matched_reqs:
            continue
        best_req_len = max(len(req) for req in matched_reqs)
        if inferred_fmt is not None and plugin.data_formats:
            allowed = {f.lower() for f in plugin.data_formats}
            if inferred_fmt.lower() not in allowed:
                continue
        opt = {f.lower() for f in plugin.optional_fields}
        opt_hits = len(opt & fields)
        scored.append((-best_req_len, -opt_hits, plugin.name, plugin))
    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in scored]


def render_plugin(
    name: str,
    data: Any,
    *,
    ax: Any = None,
    fig: Any = None,
    ppt: Any = None,
    validate_qa: bool = False,
    **kwargs: Any,
) -> Any:
    """Render a registered plugin by ``name``, stamp plugin metadata, and run QA checks."""
    plugin = get_plugin(name)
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
            name="microstate_approach_gfp",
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
            name="microstate_approach_share",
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
    "PlotPlugin",
    "PluginDataSpec",
    "PluginQARule",
    "build_demo_approach_data_from_eegbci",  # noqa: F822 (lazy PEP 562 export)
    "get_plugin",
    "list_plugins",
    "match_plugins",
    "register_plugin",
    "render_plugin",
    "run_plugin_qa_checks",
    "unregister_plugin",
]


def __getattr__(name: str) -> Any:
    if name == "build_demo_approach_data_from_eegbci":
        from ._render.microstate_comparison import build_demo_approach_data_from_eegbci

        globals()[name] = build_demo_approach_data_from_eegbci
        return build_demo_approach_data_from_eegbci
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
