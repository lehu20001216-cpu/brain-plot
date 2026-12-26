---
name: brain-plot
description: Draw or adapt EEG and neuroscience figures from existing data or saved results with brainplot. Use for ERP 波形图, scalp maps 地形图, microstates 微状态图, time–frequency 时频图, ITC, PSD, cluster plots, source maps, decoding, ICA diagnostics, behaviour, eye movements, multi-panel figures and reference styling. Skip preprocessing, fitting, inference and unrelated image editing.
---

# brain-plot

## Who does what

The library draws, chooses defaults and makes every check code can decide. Interpret the request, choose the function,
explain its choices and check what needs human judgement. Use the public API. Never rewrite plotting code or duplicate
library rules. Record recurring fixes as library defects with a minimal reproducer.

## Route

Use `import brainplot as bp`; if it is missing, run `python -m pip install brainplot` (Python 3.10 or newer) in the
environment of the study. Read the matching guide relative to this skill.
Use `brainplot list-types` for the installed catalogue and `help(bp.erp.waveform)` or help on the chosen function
for inputs, arguments and defaults. Diagnose installation issues with `brainplot version` and `brainplot check-env`.

| Request | Start here | Guide |
|---|---|---|
| ERP, single trials, lateralisation, scalp maps | `bp.erp.waveform`, `bp.topo.topomap` | `references/erp.md` |
| Microstates | `bp.microstate.templates` | `references/microstate.md` |
| Power, ITC, spectra | `bp.tfr.tfr`, `bp.tfr.psd` | `references/tfr.md` |
| Saved clusters | `bp.stats.raster` | `references/cluster.md` |
| Sources and volumes | `bp.source.cortex`, `bp.source.ortho` | `references/source.md` |
| Input, behaviour, decoding, statistics, connectivity, eye movements, ICA | `bp.inspect`, `bp.plot` | `references/spec.md` |
| Combined figure | `bp.compose` | `references/compose.md` |
| Match appearance (Fidelity Mode) or borrow layout (House-Style Mode) | `bp.look.read` | `references/customize.md` |
| Extensions | `brainplot.plugins` | `references/plugins.md` |
| Missing inputs or derived measures | Assembly-Only | `references/assembly_rules.md` |

## Draw

1. Read the study notes and scripts. Inspect inputs with `brainplot inspect <path>` or `bp.inspect(path)`.
   Ask only about unresolved intent that changes the science or deliverable. Never silently exclude data.
2. Honour explicit choices. Leave unspecified options to the library, including `"auto"`. Relay “Chosen for you”
   and “Not shown, averaged over” messages, warnings and relevant caption details. Distinguish exploratory choices
   from the study protocol. Use `bp.ppt_context` for requested slides.
3. Keep inputs read-only. Save to a fresh name in `brain_plot_<data folder>/` beside the data, increasing the
   version suffix on reruns. Include PNG for review. Keep sample sizes off figures.

## Check the result

- **Layout** — Require `disp.qa()` to pass the hard checks. Review warnings and keep save validation on.
- **Request** — Open each saved PNG. Compare every requested item with the picture. For each discrepancy give
  its panel and location, what was requested and what is visible. Flag only evidenced mismatches.
- **Numbers** — Export with `disp.save("figure.csv")`. Independently calculate the same quantities from the
  source data, matching subjects, conditions, channels, time points and units. Compare corresponding rows and
  report differences with values and tolerance. Mark unsupported or incomplete exports as unverified.

After a correction repeat all three checks. Stop after at most two repair rounds. Deliver the files, a caption
based on `disp.caption()` and documented study facts, and any remaining failures or unverified items.

Evaluation cases are in `evals/cases.md`.
