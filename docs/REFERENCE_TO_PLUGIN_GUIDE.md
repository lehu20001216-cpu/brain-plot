# Reference-to-Plugin Guide

This guide describes the 4-step workflow for turning any reference figure (journal panel or PowerPoint slide) into a reusable, QA-verified `brain-plot` plugin that integrates automatically with `brainplot.ingest.inspect_path` and `brainplot._qa.evaluate_figure`.

---

## 4-Step Workflow

### Step 1 — Decompose the Reference Figure
Break the reference figure into visual primitives and decide whether to:
- **Reuse existing `brain-plot` primitives** (`brainplot.erp`, `brainplot.topo`, `brainplot.tfr`, `brainplot.microstate`, `brainplot.stats`, `brainplot.behavior`), or
- **Create a composite plugin** in a dedicated renderer module (e.g. `brainplot/_render/<my_figure>.py`) when multiple coordinated sub-panels share custom geometry (such as an 8-approach `2 × 4` microstate comparison grid with circular topomaps, sequence ribbons, and stacked shares).

List every visual element:
- Grid layout (`nrows × ncols`) and shared legends/footnotes;
- Axis sharing (e.g., y-labels on left column only, x-labels on bottom row only);
- Annotation rules (e.g., GEV text in upper-right, warning highlight when spatial correlation `r < 0.50`).

### Step 2 — Define the Data Schema (Compute-Connected & Precomputed)
Specify the minimal, self-documenting contract in `PlotPlugin`:
- `data_formats`: supported file/in-memory formats, e.g. `(".npz", ".json", "dict")` or `(".csv", ".tsv", "dict")`.
- `required_fields`: keys or column names for precomputed inputs (e.g. `("approaches", "times_ms", "gfp")`).
- `alt_required_fields`: optional alternative key sets for **preprocessed subject-level compute-to-plot inputs** (e.g. `(("subjects_data", "times_ms"),)`). Inputs to `brain-plot` are assumed to be already preprocessed clean data (no raw band-pass filtering, bad-channel/ICA artifact removal, or epoching). When subject-level data and pre-fitted templates are supplied, the plugin invokes deterministic last-mile derived steps from `brainplot.compute` (e.g. guarded average referencing with provenance, Hungarian template alignment, Cartool full-time-point backfitting with Besag window smoothing + short-segment elimination, and statistical testing) automatically before rendering, while remaining 100% backwards-compatible with precomputed inputs.
- `optional_fields`: optional metadata or compute/override fields (e.g. `("subjects_data", "smooth_window", "smooth_lambda", "min_ms", "subject_order", "k_states", "state_names", "state_colors", "sphere", "title", "footnote")`).
- Every compute-connected renderer stamps an inspectable `fig._brainplot_provenance` dictionary listing each guarded reference/baseline and computation step and whether it was `"applied"` or `"skipped_already_applied"`.

Once registered, `brainplot.plugins.match_plugins(...)` and `brainplot.ingest.inspect_path(...)` match both precomputed and preprocessed subject-level datasets automatically.

### Step 3 — Implement the Renderer & Plugin QA Checks
Follow three non-negotiable engineering rules:
1. **Inherit active `brain-plot` styles & palettes**: resolve colors and typography via `brainplot.ppt.resolve_ppt_ink(...)` / `brainplot._style.resolve_style(...)`. Never invent ad-hoc PPT themes.
2. **Support free-aspect Strategy B PPT mode**:
   - Accept `ppt: bool | Mapping | PPTLayout | None = None` in the renderer signature `(data, *, ax=None, fig=None, ppt=None, **kwargs)`.
   - Compute dynamic scaling via `brainplot.ppt.compute_ppt_layout(...)`, declutter secondary ticks with `declutter_axes(...)`, and apply transparent/dark-slide styling via `apply_ppt_figure(...)`.
3. **Topomap circularity & zero colormap bleed**:
   - Pass explicit `sphere=(0.0, 0.0, 0.0, 0.115)` (or `resolve_topomap_sphere(info, sphere)`), `extrapolate="head"`, and `outlines="head"` to MNE `plot_topomap`.
   - Allocate square sub-axes in physical inches and call `brainplot.ppt.lock_topomap_aspect(ax)` so every topomap maintains **1.000 circularity** (`width / height` in `[0.99, 1.01]`).
4. **Add plugin-specific QA checks** (`PluginQARule`) to verify domain invariants (e.g. topomap circularity, GEV in `[0, 1]`, stacked shares summing to `1.0`).

### Step 4 — Register the Plugin
Call `brainplot.plugins.register_plugin(PlotPlugin(...))`.
- `brainplot.ingest.inspect_path(path)` will automatically list matching plugins under `"matched_plugins"` and `"recommended_modules"`.
- `brainplot.plugins.render_plugin(name, data, ppt=...)` stamps `fig._brainplot_plugin = name` onto the returned figure.
- `brainplot._qa.evaluate_figure(fig)` automatically detects `fig._brainplot_plugin` (or an explicit `plugin=name` argument) and executes your plugin's `qa_checks`, merging them into the unified QA report.

---

## Minimal Plugin Template

```python
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from brainplot.plugins import PlotPlugin, PluginQARule, register_plugin
from brainplot.ppt import (
    PPTLayout,
    apply_ppt_figure,
    compute_ppt_layout,
    declutter_axes,
    resolve_ppt_ink,
)


def render_my_composite(
    data: Mapping[str, Any],
    *,
    ax: Any = None,
    fig: Figure | None = None,
    ppt: bool | Mapping[str, Any] | PPTLayout | None = None,
    style: str | None = None,
    palette: str | None = None,
    **kwargs: Any,
) -> Figure:
    layout = (
        ppt
        if isinstance(ppt, PPTLayout)
        else compute_ppt_layout(**(dict(ppt) if isinstance(ppt, Mapping) else {"size": "16:9"}))
    )
    ink, muted, _, active = resolve_ppt_ink(
        dark_slide=layout.dark_slide,
        style=style,
        palette=palette,
    )
    if fig is None:
        fig = Figure(figsize=layout.figsize, dpi=150)
        FigureCanvasAgg(fig)

    target_ax = ax if ax is not None else fig.add_subplot(111)
    target_ax.plot(data["times_ms"], data["metric"], color=active.colors[0], lw=layout.linewidth)
    target_ax.set_xlabel("Time (ms)", fontsize=layout.label_pt, color=ink)
    target_ax.set_ylabel("Metric", fontsize=layout.label_pt, color=ink)
    declutter_axes(target_ax, layout)

    if ppt:
        apply_ppt_figure(fig, layout, style=style, palette=palette)
    return fig


def qa_check_metric_finite(fig: Figure, context: dict[str, Any]) -> dict[str, Any]:
    return {
        "check_id": "plugin_my_composite_finite",
        "panel_id": "figure",
        "severity": "PASS",
        "observed": "all values finite",
        "expected": "finite metric values",
        "fix": "none",
        "status": "ok",
    }


register_plugin(
    PlotPlugin(
        name="my_composite_metric",
        title="My Composite Metric",
        description="Example composite plugin following the 4-step workflow.",
        domain="composite",
        data_formats=(".npz", ".json", "dict"),
        required_fields=("times_ms", "metric"),
        optional_fields=("title", "footnote"),
        renderer=render_my_composite,
        qa_checks=(PluginQARule(name="finite", check=qa_check_metric_finite),),
        reference_source="Paper Fig. 3 / Deck Slide 10",
        default_params={},
    )
)
```

---

## Built-in Reference Plugins

| Plugin Name | Domain | Reference Source | Required Fields |
| :--- | :--- | :--- | :--- |
| `microstate_approach_gfp` | `microstate` | `progress_2026-12-15.pptx` Slide 14 | `approaches`, `times_ms`, `gfp` |
| `microstate_approach_share` | `microstate` | `progress_2026-12-15.pptx` Slide 15 | `approaches`, `times_ms`, `subject_sequences`, `share` |
