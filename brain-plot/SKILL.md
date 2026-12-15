---
name: brain-plot
description: Paper-ready ERP figures (waveforms + scalp topographies) from per-subject MNE Epochs/Evoked .fif files or epoched EEGLAB .set files, in one fixed house style. First interviews the user in rounds (claim, key comparison, groups, components and windows, layout), gets explicit confirmation of a written spec, then draws with erp_plot.py and checks the render. Also draws microstate figures (templates, butterfly, GFP, segmentation ribbon; across-K template rows; same-K multi-row template comparison) from saved templates, time-frequency figures (power, ITC), saved cluster-permutation results (raster + µV topomaps), and source reconstruction maps (dSPM on fsaverage). Draws only — not for ERP statistics, EEG preprocessing, or microstate clustering. Use for ERP 波形图、地形图、ERP+地形图组合图、论文 ERP 配图、微状态图、微状态模板对比图、microstate figure、时频图、ITC 图、time-frequency plot、cluster-permutation result figure、cluster 图、源定位图、source plot、brain plot.
---

# brain-plot

Route first, then read that module's file (next to this one, in `references/`):

| Request | Script | Read |
|---|---|---|
| Multi-panel / composite figure (any mix of modalities), or `inspect`/`validate` | `brain_plot.py` | `references/spec.md` |
| ERP waveforms / topomaps (uncertainty: adjacent, bivariate_corners, bivariate_range, marker_size, bounds, hops; see references/spec.md) / combo / overview (FIF / EEGLAB `.set` / tidy CSV) | `erp_plot.py` / `brain_plot.py` | `references/erp.md` |
| RT-sorted ERPimage (single-trial / decile / subject + optional bottom ERP) | `erp_image_plot.py` / `brain_plot.py` | `references/spec.md` |
| Microstate figures from saved templates (incl. 3-in-1 & cross-group identity) | `microstate_plot.py` / `brain_plot.py` | `references/microstate.md` |
| Time-frequency figures (power, ITC; epochs or precomputed `-tfr.h5`/`.npz`) | `tfr_plot.py` / `brain_plot.py` | `references/tfr.md` |
| Saved cluster-permutation results (raster + topomaps) | `cluster_plot.py` | `references/cluster.md` |
| Source maps (dSPM/sLORETA/eLORETA on fsaverage or precomputed `.stc`) | `source_plot.py` | `references/source.md` |
| Behavioral–brain & stats summary (paired, scatter, forest) | `stats_plot.py` / `brain_plot.py` | `references/spec.md` |
| Behavioral experiment & brain-behavior plots (raincloud, box, bar, line, density, correlation, heatmap) | `behavior_plot.py` / `brain_plot.py` | `references/spec.md` |
| Connectivity matrix & circular/graph plots | `conn_plot.py` / `brain_plot.py` | `references/spec.md` |
| Universal Grammar-of-Graphics (facets, psychometric, ROC, pupil/timeseries, overlays) | `grammar_plot.py` / `brain_plot.py` | `references/spec.md` |
| Neuroimaging NIfTI slices, glass brain, cortical surface & glass connectome | `neuro_map_plot.py` / `brain_plot.py` | `references/spec.md` |
| Power spectral density (PSD curves + band topomaps) | `psd_plot.py` / `brain_plot.py` | `references/spec.md` |
| MVPA decoding (time-course + temporal generalization) | `mvpa_plot.py` / `brain_plot.py` | `references/spec.md` |

Spec keys: `references/spec.md`. Worked specs (when running from the source repo): `examples/specs/` in the repository root. Unified CLI: `brainplot <subcommand> <spec.json>` (or `python <script> plot <spec.json>`). Statistics, preprocessing, and clustering are out of scope:
say "not supported".

## Before the first run

- Check the interpreter: `python check_env.py` (standard library only) prints Python, package versions and fonts, and
  "OK" or what to install; use the interpreter that passes (Python ≥ 3.10, mne ≥ 1.7, matplotlib ≥ 3.8, scipy). Source maps also need
  pyvista and the fsaverage template (spec `subjects_dir`, or `mne.datasets.fetch_fsaverage()` once).
- Tell the user the side effects: the scripts read every input file, write a cache (`brain_plot_<data folder name>/.cache/`, the 6 most
  recently used, each can be tens of MB — mind synced folders like Dropbox) and all figures to `brain_plot_<data folder name>/` next to
  the data folder, and move older versions of a re-drawn figure to `_history/` (never delete or overwrite). Run them
  on a trusted local copy of the data.
- The style is fixed in code. You (the agent) never restyle or edit a figure by hand or with
  ad-hoc matplotlib — change the spec. The SVG is editable so that the user can make final manual adjustments.

## Canvas: paper or slides (all modules)

Ask once, in round 1, whether the figure is for a paper or a slide; never ask for a journal or a width. Then
(user decision, 2026-10-12):
- **Paper** — draw at the printed size, never scaled: 180 mm wide (double column); 88 mm (single column) only for
  `erp` or `topo` figures, never `combo` or cluster figures; at most 230 mm tall. ERP heights by figure type:
  `references/erp.md`.
- **Slides (16:9)** — 180 × 100 mm for a full slide, 90 × 100 mm for half a slide next to text (`erp`/`topo` only).
  The user scales the PNG/SVG about × 1.8 in PowerPoint, so the 6–7.5-pt house text reads 11–13 pt. Content that
  does not fit 100 mm (e.g. 3 stacked panels) → split into one figure per slide, never a taller slide figure.
- Modules whose height follows the content (tfr, cluster, source): paper sets only the width; slides set
  `height_mm` 100 where the module takes it, and split when the script says it does not fit.
- A size the user gives is used as given; above 183 mm wide, say once that the text will print small (the house
  fonts are sized for the final print).

## Workflow (all modules)

1. **Inspect — facts are your job, not the user's.** Read the data (`inspect`) and the study's own notes and
   scripts. Never ask the user for something you can read.
2. **Interview in rounds (grilling).** Ask only what the data and notes cannot settle. Each round: every question
   whose prerequisites are settled, numbered, each with your recommended answer and one line of why. Wait for
   answers, then the next round. What to ask and what never to ask: the module file. Where something is unknown and
   only feeds the caption, leave it out of the spec — never invent a value just so the user can say "ok".
3. **Confirm.** Write the spec JSON (in `brain_plot_<data folder name>/specs/` next to the data folder; relative `data`/`templates`
   paths are taken from the spec's folder), show it as a short list, and wait for an explicit yes. Re-confirm when
   anything scientific changes (groups, exclusions, channels, windows, display range, overlay, K, conditions). Layout
   fixes need no re-confirmation.
4. **Draw.** `python <script> plot <spec.json>`. The script validates the spec and every input file and stops with a
   message on any problem — fix the cause, never work around it (the module file lists the usual stops). Outputs per
   figure: `.png .svg` (editable SVG text),
   `_caption.md` (facts for the caption; not for source maps, by user decision), `_run.json`
   (spec, subjects, versions, checks), named by content and versioned `_vNN`. Later runs use a cache that is
   invalidated when any input file changes.
5. **Check the PNG, then report.** Open each PNG and go through the module's QA list. Two layers: the script checks
   what can be measured (`layout_issues`: overlaps, text off the canvas — errors to fix), and you look at what only
   the eye can judge. Before judging, describe the figure in one sentence per region (what fills it, how much is
   empty), then ask the reader's question: does anything look odd — proportions, empty bands, crowding, maps or
   text too small for the canvas? `layout_notes` (and `NOTE:` lines) are the script's hints for this look: open the
   region each names and decide — fix it, or say in `qa` why it is fine. The house rules are defaults, not walls:
   when a rule produces an obviously odd figure, a layout key (size, `map_placement`, `grid`, `axes`) may change
   without re-confirmation; tell the user what you changed and why. Report every `layout_issues`
   entry and fix what the spec can fix; write the QA result into the `qa` field of each `_run.json`; list every
   `open_items` field to the user as still open. Tell the user what you checked, what is still open, and where the
   files are. Hand the caption facts over as facts to write a caption from, not as a finished caption:
   `## Whole figure`, then `## Panels` by the letters (or titles) on the figure.

Agent-level eval cases (trigger and behaviour): `evals/cases.md`.
