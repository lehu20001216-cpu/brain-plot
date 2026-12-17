---
name: brain-plot
description: Paper-ready EEG & neuroscience figures (ERP waveforms + scalp topographies, time-frequency power/ITC, microstate templates/GFP/ribbons, saved cluster-permutation maps, multi-panel compositions, and reference-to-figure customization) from Cartool, FieldTrip, EEGLAB, BESA, MNE Epochs/Evoked .fif files, or tidy tables. Dual-mode architecture: headless Python library (`brainplot/`) + Agent Skill shell (multi-turn interview, caching, audit trails, visual QA). Use for ERP 波形图、地形图、ERP+地形图组合图、论文 ERP 配图、微状态图、微状态模板对比图、microstate figure、时频图、ITC 图、time-frequency plot、cluster-permutation result figure、cluster 图、源定位图、source plot、参考图复刻、customize figure、brain plot.
---

# brain-plot

## Dual-Mode Positioning

`brain-plot` separates two strictly layered tracks with a **one-way dependency (Skill -> Library)**:

1. **Headless Python Library (`brainplot/`)**: Pure plotting, ingestion, styling, and QA API (`import brainplot as bp`, `brainplot <subcommand>`). Zero dependency on `SKILL.md`, chat loops, or agent state—safe for scripts, notebooks, and CI.
2. **Agent Skill Shell (`SKILL.md` + `brain-plot/references/`)**: Interactive workflow wrapper where multi-turn user interviews (grilling), `.cache/` management, `_run.json` audit trails, caption-fact handoff, and visual PNG QA checklists live.

> **Reference location**: Read the matching guide under `brain-plot/references/` (or `references/` when installed from `brain-plot/`). Keep `SKILL.md` and `brain-plot/SKILL.md` in sync with `python scripts/sync_skill_docs.py`.

## 80/20 Backbone & Plugin Tier

- **Core Backbone (4 primary EEG domains + composer/cluster/stats)**: **ERP**, **Topomap**, **TFR**, and **Microstate** (`bp.erp`, `bp.topo`, `bp.tfr`, `bp.microstate`, plus `brainplot plot`/`compose`, `brainplot cluster`, `brainplot stats`, `brainplot psd`).
- **Plugin / Frozen-Extension Tier (8 edge domains + custom plugins)**: `behavior`, `grammar`, `neuro_map`, `decoding` (`mvpa`), `source`, `sequence`, `topo_uncertainty`, and `besa`, plus user-defined `PlotPlugin`s via `brainplot.plugins`. See `references/plugins.md`.

## Reference-to-Figure (`customize`) Dual Modes

When the user provides a reference figure to match or adapt, choose one of two explicit modes (details in `references/customize.md`):

- **Fidelity Mode**: Extract local style tokens (palette, typography, line weights, proportions, annotations) from the reference figure into a **local style box** (`bp.theme(...)` / per-figure overrides) without polluting global house style. Tier-1 structural/data-integrity checks remain hard `FAIL`; Tier-2 aesthetic/size checks become advisory `WARN`.
- **House-Style Mode**: Borrow the reference figure's layout structure and panel hierarchy, then render with default publication house standards (`brain-paper`).

## Assembly-Only Rule (Non-Recomputation)

`brain-plot` and `customize` **only assemble existing data and plotting blocks** (plus lightweight last-mile helpers in `brainplot.compute` such as difference waves, window means, ROI averages, and GFP/back-fitting). When upstream statistics (permutation tests, ANOVA, decoding models) or signal features (raw EEG preprocessing, ICA, artifact rejection, from-scratch clustering/TFR/PSD estimation) are missing, **instruct the user to compute them in their analysis tool first** (MNE, FieldTrip, EEGLAB, Cartool, BESA, R)—never fabricate or silently recompute stats. See `references/assembly_rules.md`.

## Command Routing (Unified CLI)

Route first, then read the corresponding reference doc before running:

| Request | CLI Subcommand | Reference |
|---|---|---|
| Check environment, version, supported types, or validate a spec | `brainplot check-env` / `brainplot version` / `brainplot list-types` / `brainplot validate` | `references/spec.md` |
| Inspect a data file or folder (auto-matches registered plugins) | `brainplot inspect` | `references/spec.md` |
| Multi-panel / composite figure (any mix of modalities) | `brainplot plot` / `brainplot compose` | `references/spec.md` |
| ERP waveforms, topomaps (incl. uncertainty), combo, or overview | `brainplot erp` | `references/erp.md` |
| RT-sorted ERPimage (single-trial / decile / subject + optional ERP) | `brainplot erp-image` | `references/spec.md` |
| Microstate templates, butterfly, GFP, segmentation ribbon, approach grids | `brainplot microstate` | `references/microstate.md` |
| Time-frequency figures (power, ITC; epochs or precomputed `-tfr.h5`/`.npz`) | `brainplot tfr` | `references/tfr.md` |
| Saved cluster-permutation results (raster + µV topomaps; incl. BESA runs) | `brainplot cluster` | `references/cluster.md` |
| Power spectral density (PSD curves + band topomaps) | `brainplot psd` | `references/spec.md` |
| Behavioral–brain & stats summary (paired, scatter, forest) | `brainplot stats` | `references/spec.md` |
| Connectivity matrix & circular/graph plots | `brainplot conn` | `references/spec.md` |
| Source reconstruction maps (dSPM/sLORETA/eLORETA on fsaverage or `.stc`) | `brainplot source` | `references/source.md` |
| Behavioral experiment plots (raincloud, box, bar, line, density, heatmap) | `brainplot behavior` / `brainplot distribution` | `references/spec.md` |
| Universal Grammar-of-Graphics (facets, psychometric, ROC, overlays) | `brainplot grammar` | `references/spec.md` |
| Neuroimaging NIfTI slices, glass brain, cortical surface & connectome | `brainplot neuro-map` | `references/spec.md` |
| Temporal state sequence / transition plots | `brainplot sequence` | `references/spec.md` |
| MVPA decoding (time-course + temporal generalization) | `brainplot mvpa` | `references/spec.md` |
| Reference-to-Figure customization (Fidelity vs House-Style) | `brainplot plot` / Python `bp.theme(...)` | `references/customize.md` |
| Authoring or inspecting domain/composite plugins | `brainplot inspect` / `brainplot.plugins` | `references/plugins.md` |

Worked specs (when running from the source repo): `examples/specs/`. Unified CLI: `brainplot <subcommand> <spec.json>`.

## Before the First Run

- Verify the environment with `brainplot check-env` (stdlib-only; requires Python >= 3.10, `mne >= 1.7`, `matplotlib >= 3.8`, `scipy`). Source maps also require `pyvista` and `fsaverage`.
- Inform the user of side effects: scripts read input files read-only, cache into `brain_plot_<data folder>/.cache/` (LRU 6 entries; mind synced folders), write outputs to `brain_plot_<data folder>/`, and archive re-renders into `_history/` without overwriting.
- Never restyle or patch a figure by hand with ad-hoc matplotlib when a spec or `bp.theme(...)` local style box handles it. SVGs remain editable for final manual tweaks.

## Canvas: Paper or Slides (All Modules)

Ask once in round 1 whether the figure is for a **paper** or a **slide** (never ask for a journal or width):

- **Paper** — draw at printed size: 180 mm wide (double column); 88 mm (single column) for `erp` or `topo` only (never `combo` or `cluster`); at most 230 mm tall.
- **Slides (16:9)** — 180 x 100 mm (full slide) or 90 x 100 mm (half slide, `erp`/`topo` only). Content that does not fit 100 mm splits into separate slides.
- Explicit user dimensions are honored as given; above 183 mm wide, note once that house text will print small.

## Workflow (All Modules)

1. **Inspect** — Run `brainplot inspect` and read study notes/scripts first; never ask for facts already on disk.
2. **Interview in rounds** — Ask only unsettled questions, numbered, each with a recommended default and one-line rationale. Never invent caption values.
3. **Confirm** — Write the spec JSON under `brain_plot_<data folder>/specs/`, summarize it concisely, and wait for explicit approval before rendering (re-confirm scientific changes; layout tweaks need no re-confirmation).
4. **Draw** — Run `brainplot <subcommand> <spec.json>`. Fix root causes on validation stops—never work around them. Outputs: `.png`, `.svg`, `_caption.md` (except source maps), `_run.json` (`_vNN` versioned).
5. **Visual QA & Report** — Open each PNG, describe every region objectively, verify `layout_issues` and `layout_notes`, record QA into `_run.json`, list `open_items`, and hand over caption facts under `## Whole figure` and `## Panels`.

Agent-level eval cases: `brain-plot/evals/cases.md` (or `evals/cases.md` when inside `brain-plot/`).
