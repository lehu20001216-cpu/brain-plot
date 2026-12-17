# Assembly-Only & Non-Recomputation Rules

Read after `SKILL.md` whenever a request involves derived quantities, statistical markers, or Reference-to-Figure (`customize`) assembly.

## Core Principle

`brain-plot` is a **visualization and figure-assembly system**, not an EEG preprocessing or statistical inference engine. Both the headless library and the `customize` workflow **only assemble existing data and plotting blocks** plus explicitly bounded last-mile helpers.

## Allowed (Assembly + Last-Mile Helpers)

- **Assembling existing data & plotting blocks**: Loading saved MNE `.fif`, EEGLAB `.set`, FieldTrip/Cartool/BESA exports, precomputed `-tfr.h5`, `.stc`, `.npz`, or tidy `.csv`/`.tsv`/`.json` tables and composing them into panels or plugins.
- **Lightweight last-mile derived helpers (`brainplot.compute`)**:
  - Within-subject condition difference waves (`differences`) and ROI channel averaging.
  - Window means for scalp topographies, GFP, and template back-fitting/segmentation from **already-saved** microstate templates.
  - Descriptive dispersion summaries for plotting (between-subject SD, SEM, pointwise 95% CI bands).

## Forbidden (Never Fabricate or Silently Recompute)

Do **not** silently run or fabricate any of the following inside a plotting or `customize` step:

1. **Upstream EEG preprocessing**: Filtering, re-referencing, ICA, epoch rejection, bad-channel interpolation, or baseline correction from raw continuous recordings.
2. **Statistical hypothesis testing**: Cluster-based permutation tests, repeated-measures ANOVA, mixed-effects models, FDR/Bonferroni p-values, or significance stars/brackets not backed by a saved statistical result file.
3. **From-scratch modeling**: Fitting new microstate k-means/AAHC templates from raw data when none exist, training MVPA decoders, or computing source inverse solutions without user-supplied saved results or explicit supported spec inputs.
4. **Synthetic stand-ins**: Never substitute fabricated arrays, placeholder p-values, or "approximate" significance masks to make a figure resemble a reference image.

## Required Agent Handoff When Inputs Are Missing

When a requested panel or reference figure requires missing upstream features or statistics:

1. **Stop before drawing** the unsupported panel (or draw only the supported panels after user confirmation).
2. **Name the exact missing artifact** (e.g., `significant_cluster_union_mask.npy`, precomputed `-tfr.h5`, or saved decoding scores `.npz`).
3. **Instruct the user to compute it upstream** in their analysis tool (MNE-Python, FieldTrip, EEGLAB, Cartool, BESA Statistics, or R) and export the result so `brain-plot` can assemble it losslessly with full provenance.
