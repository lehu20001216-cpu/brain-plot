---
name: brain-plot
description: Paper-ready EEG & neuroscience figures (ERP waveforms + joint butterfly/topomap panels, scalp topographies, time-frequency power/ITC/PSD, microstate templates/GFP/ribbons, cluster-permutation maps, multi-panel mosaics, and reference-to-figure customization) from BIDS-EEG, MNE (.fif/.vhdr/.edf/.bdf/.stc/*-tfr.h5/*-psd.h5), Cartool, FieldTrip, EEGLAB, BESA, or tidy/wide tables. Single-track Python-first library (`brainplot/`) + Agent Skill shell. Use for ERP 波形图、地形图、ERP+地形图组合图、论文 ERP 配图、微状态图、微状态模板对比图、microstate figure、时频图、ITC 图、time-frequency plot、cluster-permutation result figure、cluster 图、源定位图、source plot、参考图复刻、customize figure、brain plot.
---

# brain-plot

## Architecture Positioning (v5.0 Single-Track Core)

`brain-plot` separates two strictly layered tracks with a **one-way dependency (Skill -> Library)**:

1. **Headless Python Library (`brainplot/`)**: Pure in-process plotting, universal ingestion, styling, mosaic composition, and QA API (`import brainplot as bp`, plus the 4-command inspection CLI: `brainplot version`, `brainplot check-env`, `brainplot list-types`, `brainplot inspect`). Zero dependency on `SKILL.md`, chat loops, or agent state—safe for scripts, notebooks, and CI.
2. **Agent Skill Shell (`SKILL.md` + `brain-plot/references/`)**: Interactive workflow wrapper where the interview, the caption and the look at the finished picture live.

> **Reference location**: Read the matching guide under `brain-plot/references/` (or `references/` when installed from `brain-plot/`). Keep `SKILL.md` and `brain-plot/SKILL.md` in sync with `python scripts/sync_skill_docs.py`.

## Domain Namespaces & Plugin Tier

- **Core Backbone (4 primary EEG domains + mosaic/stats)**: **ERP** (`bp.erp.plot`, `bp.erp.butterfly_topomap`), **Topomap** (`bp.topo.plot`), **TFR/PSD** (`bp.tfr.plot`), and **Microstate** (`bp.microstate.plot`), plus `bp.stats.plot`, `bp.mosaic(...)`, `bp.load(...)`, and `bp.plot(...)`.
- **Extended Domains & Plugins**: `bp.decoding`, `bp.source`, `bp.behavior`, plus user-defined `PlotPlugin`s via `brainplot.plugins` (including built-in Slide 14 / Slide 15 microstate comparison plugins). See `references/plugins.md`.

## Reference-to-Figure (`customize`) Dual Modes

When the user provides a reference figure to match or adapt, choose one of two explicit modes (details in `references/customize.md`):

- **Fidelity Mode**: Measure the reference figure with `bp.look.read(image)` and draw inside `look.apply()` or `look.mosaic(...)`. By hand: extract local style tokens (palette, typography, line weights, proportions, annotations) into a **local style box** (`bp.theme(..., style_mode="fidelity")`) without polluting global house style. Tier-1 structural/data-integrity checks remain hard `FAIL`; Tier-2 aesthetic/size checks become advisory `WARN`.
- **House-Style Mode**: Borrow the reference figure's layout structure and panel hierarchy, then render with default publication house standards (`brain-paper`).

## Assembly-Only Rule (Non-Recomputation)

`brain-plot` **only assembles existing data and plotting blocks** (plus lightweight last-mile helpers in `brainplot.compute` such as difference waves, window means, ROI averages, and GFP/back-fitting). When upstream statistics (permutation tests, ANOVA, decoding models) or signal features (raw EEG preprocessing, ICA, artifact rejection, from-scratch clustering/TFR/PSD estimation) are missing, **instruct the user to compute them in their analysis tool first** (MNE, FieldTrip, EEGLAB, Cartool, BESA, R)—never fabricate or silently recompute stats. See `references/assembly_rules.md`.

## Command & Python API Routing

Route first, then read the corresponding reference doc before running:

| Request | Entrypoint (CLI / Python API) | Reference |
|---|---|---|
| Check environment, version, or supported plot types | `brainplot check-env` / `brainplot version` / `brainplot list-types` | `references/spec.md` |
| Inspect a data file or folder (BIDS, MNE, Cartool, FieldTrip, EEGLAB, BESA, CSV) | `brainplot inspect` / `bp.inspect(path)` / `bp.load(path)` | `references/spec.md` |
| Multi-panel / composite figure (any mix of modalities) | `bp.compose([panel, ...], [...])`; exact placement: `bp.mosaic.compose_mosaic(...)`; own axes: `bp.mosaic(...)` | `references/compose.md` |
| ERP waveforms, joint butterfly + peak topomaps, ERP images | `bp.erp.waveform(...)` / `bp.erp.butterfly_topomap(...)` / `bp.erp.erpimage(...)` | `references/erp.md` |
| Scalp topomaps (single, row, PSD band, uncertainty) | `bp.topo.plot(...)` | `references/erp.md` |
| Microstate templates, butterfly, GFP, segmentation ribbon, methods side by side | `bp.microstate.templates_butterfly_ribbon(...)` / `bp.microstate.templates_gfp(...)` | `references/microstate.md` |
| Time-frequency figures (power, ITC, PSD spectra) | `bp.tfr.tfr(...)` / `bp.tfr.tfr_topomap(...)` / `bp.tfr.psd(...)` | `references/tfr.md` |
| Saved cluster-permutation results (raster + topomaps; incl. BESA runs) | `bp.stats.raster(...)` / `bp.stats.raster_topomap(...)` | `references/cluster.md` |
| Behaviour, statistical summaries, connectivity, eye movements | `bp.behavior.*` / `bp.stats.*` / `bp.eye.*` | `references/spec.md` |
| Source maps, time courses and slices | `bp.source.cortex(...)` / `bp.source.envelope(...)` / `bp.source.ortho(...)` | `references/source.md` |
| MVPA decoding (time-course + temporal generalization) | `bp.decoding.decoding(...)` / `bp.decoding.generalization(...)` | `references/spec.md` |
| Reference-to-Figure customization (Fidelity vs House-Style) | `bp.look.read(...)` / `bp.theme(...)` / `bp.ppt_context(...)` | `references/customize.md` |
| Authoring or inspecting domain/composite plugins | `brainplot inspect` / `brainplot.plugins` | `references/plugins.md` |

## Before the First Run

- Verify the environment with `brainplot check-env` (stdlib-only; requires Python >= 3.10, `mne >= 1.7`, `matplotlib >= 3.8`, `scipy`).
- `import brainplot` has zero import-time side effects (never mutates `matplotlib.rcParams` or imports `pyplot`/`pyvista`/`nilearn`/`nibabel`).
- Use `bp.theme(...)`, `bp.house_context(...)`, or `bp.ppt_context(dark=True)` for scoped styling—never patch figures with ad-hoc global `rcParams` mutations.

## Canvas: Paper or Slides (All Modules)

Ask once in round 1 whether the figure is for a **paper** or a **slide** (never ask for a journal or width):

- **Paper** — draw at printed size: 180 mm wide (double column); 88 mm (single column) for single-panel waveforms/topomaps; at most 230 mm tall.
- **Slides (16:9)** — use `bp.ppt_context(dark=True/False)` or `brainplot.ppt.ppt_context(size="16:9", ...)`.
- Explicit user dimensions are honored as given; above 183 mm wide, note once that house text will print small.

## Workflow (All Modules)

1. **Inspect** — Run `brainplot inspect` (or `bp.inspect(path)`) and read study notes/scripts first; never ask for facts already on disk.
2. **Interview in rounds** — Ask only unsettled questions, numbered, each with a recommended default and one-line rationale. Never invent caption values.
3. **Render** — Read with `bp.read_evokeds(...)` (a file per person) or `bp.load(...)` (one file), then draw with `bp.<domain>.<figure>(...)` or `bp.compose(...)`.
4. **Save** — `disp.save("figure.png", formats=["png", "svg"])` checks the figure first and refuses to write one that fails; `disp.qa()` says why.
5. **Look** — Open each PNG and go through "Look at the picture" of the reference guide. Report what is still open, and give the caption: `disp.caption()` plus what the study notes say.

What a figure must look like is in `docs/rules.md` of the repository (`U1`–`U21`; `../docs/rules.md` from a linked skill folder). The defaults follow it, so do not ask about style.

Agent-level eval cases: `brain-plot/evals/cases.md` (or `evals/cases.md` when inside `brain-plot/`).
