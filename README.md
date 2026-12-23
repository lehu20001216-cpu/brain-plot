<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/manual/_static/logo/brainplot-on-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/manual/_static/logo/brainplot.svg">
  <img alt="brainplot" src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/manual/_static/logo/brainplot.svg" width="320">
</picture>

> **v5.0.0 Single-Track Python Core:** Converged onto a clean in-process Python API (`bp.plot`, `bp.erp.butterfly_topomap`, `bp.mosaic`, `bp.load`, `bp.inspect`, `bp.theme`, `bp.ppt_context`) with zero import-time side effects, native MNE formats (`.vhdr`/`.edf`/`.bdf`/`.stc`/`*-psd.h5`), zero-dependency BIDS-EEG ingestion, and a 4-command inspection CLI (`version`, `check-env`, `list-types`, `inspect`).

Paper-ready **ERP** (including joint butterfly + peak topomaps via `bp.erp.butterfly_topomap`), **EEG microstate**, **time-frequency**, **cluster-permutation result**, and **source** figures
from BIDS-EEG, MNE, Cartool, FieldTrip, EEGLAB, BESA, and tidy/wide tables — in one clean `brainplot` Python library, inspection CLI, and optional Agent Skill.

[中文说明](README.zh-CN.md) · [EEG plotting guide](docs/README.md)

![Four ERP components: both conditions, each condition on the head, and their difference](docs/images/example-erp.png)

![Microstate templates, butterfly plot and segmentation for two conditions](docs/images/example-microstate.png)

![Time-frequency power, decoding over time and temporal generalization](docs/images/example-decoding.png)

| ERP and scalp maps over time (`bp.erp.waveform_topomap(..., gif=...)`) |
|---|
| ![Animation](docs/images/example-animation.gif) |

**Copy the look of a published figure.** `bp.look.read("figure.png")` measures its layout, colours, frame and map positions; `look.mosaic({...})` draws your data in them.

| A figure from a paper | The same look, other data |
|---|---|
| ![Original](docs/images/look-original.png) | ![Redrawn](docs/images/example-look.png) |

*Every figure is drawn from [ERP CORE](https://doi.org/10.1016/j.neuroimage.2020.117465) (Kappenman et al., 2021; 40 participants; CC BY 4.0) with `python examples/build_readme_figures.py`. The original on the left is Fig. 1 of [doi 10.1038/s42003-022-03091-8](https://www.nature.com/articles/s42003-022-03091-8) (CC BY 4.0).*

---

## 60-Second Offline Quickstart

Zero network downloads required — runs completely offline with synthetic waveforms.

### Python (in-process `Display` + last-mile ERP compute)

```python
import numpy as np
import brainplot as bp

times = np.linspace(-0.2, 0.8, 251)
standard = 1.2 * np.exp(-((times - 0.36) / 0.08) ** 2) + 0.15 * np.sin(2 * np.pi * 6 * times)
target = 3.8 * np.exp(-((times - 0.38) / 0.09) ** 2) - 0.8 * np.exp(-((times - 0.18) / 0.04) ** 2)

# Pure last-mile ERP helpers in brainplot.compute (never mutate inputs)
std_bl = bp.compute.apply_erp_baseline(standard, times=times, baseline=(-0.2, 0.0))
tgt_bl = bp.compute.apply_erp_baseline(target, times=times, baseline=(-0.2, 0.0))
diff = bp.compute.compute_difference_wave(tgt_bl, std_bl, times=times)
p3_mean = bp.compute.extract_window_amplitude(diff, times=times, window=(0.30, 0.46), method="mean")
print(f"P3 difference mean: {p3_mean:.2f} uV")

waves = np.vstack([std_bl, tgt_bl, diff])
disp = bp.plot(waves, times=times, labels=["Standard", "Target", "Target - Standard"], unit="uV")
disp.add_window(0.30, 0.46, label="P3").caption("Offline synthetic P3 ERP").save("quickstart_p3.png", dpi=300)
```

### CLI (4-command inspection utility)

```bash
brainplot version                                   # print installed version
brainplot check-env                                 # stdlib-only environment & font check
brainplot list-types                                # list every figure by domain
python examples/make_demo_data.py                   # 2 groups x 12 subjects, standard/target
brainplot inspect examples/demo_data                # structured summary of groups/conditions/channels
```

---

## Dual-Mode Architecture (One-Way Dependency: Skill → Library)

`brain-plot` separates two strictly layered tracks verified by CI (`scripts/check_skill_library_contract.py` and `scripts/sync_skill_docs.py --check`):

1. **Headless Python Library (`brainplot/` + `brainplot` CLI)**: Pure plotting, universal ingestion (`bp.load`, `bp.inspect`), scoped styling (`bp.house_context`, `bp.ppt_context`, `bp.theme`), composable canvas (`bp.mosaic`, `ax=` / `cax=` / `subfig=`), last-mile compute (`brainplot.compute`), and hard-gate QA (`Display.qa`). Zero dependency on `SKILL.md`, chat loops, or agent state — safe for scripts, notebooks, and CI.
2. **Agent Skill Shell (`SKILL.md` + `brain-plot/references/`)**: Interactive [Claude Code](https://claude.com/claude-code) workflow wrapper that inspects data via `brainplot inspect`, interviews the researcher in rounds, generates and runs clean v5.0 Python plotting calls (`bp.erp.butterfly_topomap`, `bp.mosaic`, etc.), and performs visual PNG QA.

> **Visualization + Last-Mile Derived Compute (Assembly-Only).** Upstream continuous EEG preprocessing and from-scratch clustering/TFR/PSD estimation belong in MNE, FieldTrip, EEGLAB, Cartool, or BESA. `brainplot.compute` provides only deterministic, idempotent last-mile steps (ERP baseline/difference/window amplitude, reference/polarity alignment, TFR baseline normalization, GFP & peaks, Cartool full-time-point microstate backfitting, and pre-plot summary stats).

---

## Install

Requires Python ≥ 3.10. On Windows with conda, install into the same environment used by your notebook kernel.

```bash
conda create -n brainplot python=3.12
conda activate brainplot
python -m pip install git+https://github.com/lehu20001216-cpu/brain-plot
```

For editable development:

```bash
git clone https://github.com/lehu20001216-cpu/brain-plot.git
cd brain-plot
python -m pip install -e .
```

Optional extras: `.[eeglab]` (`pymatreader`), `.[source]` (`pyvista`; also run `mne.datasets.fetch_fsaverage()`), `.[neuro]` (`nibabel`, `nilearn`), `.[excel]` (`openpyxl`, `xlrd`), `.[dev]` (`ruff`).

To enable the Claude Code skill, link `brain-plot/` into `~/.claude/skills/`:

```bash
# macOS / Linux
ln -s "$PWD/brain-plot" ~/.claude/skills/brain-plot
```
```bat
:: Windows (cmd)
mklink /J "%USERPROFILE%\.claude\skills\brain-plot" "%CD%\brain-plot"
```

---

## Core Python API & Reference-to-Figure (`customize`)

### 1. Universal inspection & polymorphic `bp.plot(...)`

```python
import brainplot as bp

summary = bp.inspect("examples/demo_data")          # BIDS-EEG, MNE (.fif/.vhdr/.edf/.bdf/.stc/*-psd.h5), Cartool, FieldTrip, EEGLAB, BESA, CSV
bundle = bp.load("path/to/file_or_bids_folder")     # AnalysisBundle with provenance (supports subject/session/task/run filters)
disp = bp.plot(bundle)                              # returns in-process Display handle
disp.add_window(0.30, 0.46, label="P3").save("figure.png", dpi=600, validate_qa=True)

# Joint butterfly + peak topomaps (auto GFP peaks or explicit times in seconds)
bp.erp.butterfly_topomap(evoked, times=[0.12, 0.30, 0.45]).save("erp_joint.png", dpi=600, validate_qa=True)
```

One word is a single figure (`bp.erp.waveform`, `bp.topo.topomap`); a combined figure is named by the single figures it holds, main panel first (`bp.erp.waveform_topomap`, `bp.tfr.waveform_tfr`). `brainplot list-types` prints them all, and names from earlier versions still work with a warning. Every figure is also a `kind=` of its domain: `bp.erp.plot`, `bp.topo.plot`, `bp.tfr.plot`, `bp.microstate.plot`, `bp.decoding.plot`, `bp.stats.plot`, `bp.source.plot`, `bp.behavior.plot`, `bp.eye.plot`, and multi-panel composition via `bp.mosaic(...)`.

### 2. Copy the look of a published figure: `bp.look`

```python
look = bp.look.read("paper_fig1.png", width_mm=180)   # measures colours, colour bar, frame, strokes and layout
print(look.describe())                                # check against the picture first
look = look.change(font="Arial", font_size=7)         # correct what pixels cannot tell
look.mosaic({"a": draw_waves, "b": draw_maps}).save("figure.png")   # same layout, your data

with look.apply():                                    # works for a single figure too
    bp.erp.plot(evokeds, picks=["Pz"])
```

Only the style is taken over, never the data in the picture. Details: `brain-plot/references/customize.md`.

### 3. Local non-global styling: House vs. Fidelity & PPT contexts

All style overrides use thread-safe `ContextVar` + `matplotlib.rc_context` — global `mpl.rcParams` is never permanently mutated:

```python
import brainplot as bp

pair = np.vstack([std_bl, tgt_bl])

# House-Style Mode: borrow a reference layout, render with publication house defaults
with bp.house_context("brain-paper", palette="lancet") as st:
    disp_house = bp.plot(pair, times=times, labels=["Standard", "Target"], unit="uV")
    qa_house = disp_house.qa()                      # Tier-1 + Tier-2 both enforced (house profile)

# Fidelity Mode (Reference-to-Figure customize): local style box without polluting global defaults
with bp.house_context(style_mode="fidelity", facecolor="#FAFAFA", spines=("bottom", "left"), grid=False):
    disp_ref = bp.plot(pair, times=times, labels=["Standard", "Target"], unit="uV")
    qa_fid = disp_ref.qa(style_mode="fidelity")     # Tier-1 structural = FAIL; Tier-2 aesthetic = WARN

# Dark/Light presentation slides (100% reversible on exit)
with bp.ppt_context(dark=True):
    disp_slide = bp.plot(pair, times=times, labels=["Standard", "Target"], unit="uV")
```

### 3. Non-invasive slot rendering (`ax=` / `cax=` / `subfig=`) & top-level `bp.mosaic(...)`

Pass your own Matplotlib `Axes`, colorbar `cax`, or `SubFigure` into any domain renderer, or compose multi-panel figures with top-level `bp.mosaic(...)`:

```python
import brainplot as bp

# Non-invasive slot rendering onto caller-owned Axes / SubFigure
with bp.mosaic([["erp", "diff"], ["summary", "summary"]], figsize=(7.1, 4.2), subfigure_keys={"summary"}) as m:
    bp.erp.plot(pair, times=times, labels=["Standard", "Target"], unit="uV", ax=m["erp"])
    bp.erp.plot(diff, times=times, labels=["Target - Standard"], unit="uV", ax=m["diff"])
    ax_bar = m["summary"].subplots()
    ax_bar.bar(["Standard", "Target"], [float(std_bl.max()), float(tgt_bl.max())])
    m.label_panels()
    disp = m.to_display()
    disp.save("mosaic_figure.png", dpi=600)
```

For heatmaps and topomaps that include colorbars (e.g., `bp.tfr.plot(..., ax=ax, cax=cax)` or `bp.topo.topomap(..., times=[...], subfig=sf)`), supplying `cax=` or `subfig=` keeps layout geometry under the caller's control without stealing neighboring axes.

For paper figures, `bp.compose` takes one list of panels per row. Every figure has a `.panel(...)` with the same arguments as the figure. Sizes, alignment, shared colour scale, keys, axis names and shaded windows follow from the panels; to place everything yourself, use `compose_mosaic` (`brain-plot/references/compose.md`):

```python
wave, maps = bp.erp.waveform.panel, bp.topo.topomap.panel        # conditions = {"Faces": Evoked, "Cars": Evoked}

fig = bp.compose(
    [wave(conditions, picks="PO8"), maps(conditions, windows=(0.11, 0.15), difference=True)],
    [wave(conditions, picks="Cz"), maps(conditions, windows=(0.20, 0.30), difference=True)],
)
fig.save("figure.png")
```

### 4. Two-tier QA gate (`house` vs. `fidelity`) & `Display.save(..., validate_qa=True)`

- **Tier 1 (Hard structural & truthfulness checks)**: text/axis overlap, clipping, non-finite values, WCAG contrast (< 3.0), data-integrity checks — **always `FAIL`** in both `house` and `fidelity` modes.
- **Tier 2 (House-style aesthetic & physical size checks)**: house palette/CVD rules, preset physical sizing — **`FAIL` in `house` mode**, downgraded to advisory **`WARN` in `fidelity` mode** so reference-matching figures pass cleanly while preserving structural safety.

```python
report = disp.qa(style_mode="house")                # or style_mode="fidelity"
disp.save("checked.png", dpi=600, validate_qa=True) # raises ValueError if fail_count > 0
```

---

## What It Draws (v5.0 Single-Track Python API & 4-Command CLI)

| Domain / Entry Point | Primary Calls | What you get |
|---|---|---|
| Universal ingest & auto-dispatch | `bp.inspect(path)`, `bp.load(path)`, `bp.plot(data)` | Native MNE (`.fif`, `.vhdr`, `.edf`, `.bdf`, `.stc`, `*-psd.h5`), zero-dependency BIDS-EEG, Cartool, FieldTrip, EEGLAB, BESA, and tidy/wide CSV/TSV/Excel ingestion with automatic plotting |
| ERP & joint butterfly + topomaps | `bp.erp.waveform(...)`, `bp.erp.erpimage(...)`, `bp.erp.waveform_topomap(...)`, `bp.erp.butterfly_topomap(evoked)` | Grand-average / multi-condition waveforms (`dict[str, np.ndarray]` or MNE), single-trial ERP images, 2-D scalp topo grids, and joint butterfly + peak topomaps with callout lines |
| Scalp topographies | `bp.topo.plot(...)` | Single scalp maps, time-series topomap rows, PSD band maps, and uncertainty encodings |
| Time-frequency & PSD | `bp.tfr.tfr(...)`, `bp.tfr.psd(...)`, `bp.tfr.tfr_topomap(...)`, `bp.tfr.waveform_tfr(...)` | Time-frequency power (dB), ITC, and PSD curves with automatic calibrated colorbars |
| Microstate analysis | `bp.microstate.plot(...)` | Template maps, butterfly or GFP segmentation ribbons, transition matrices, and approach comparisons |
| MVPA decoding | `bp.decoding.plot(...)` | Decoding time-courses and 2-D temporal generalization matrices with chance reference |
| Statistics & connectivity | `bp.stats.raster(...)`, `bp.stats.connectivity(...)`, `bp.stats.connectogram(...)` | Cluster-permutation channel × time rasters, connectivity matrices/circles, scatter, and forest plots |
| Source & neuroimaging | `bp.source.envelope(...)`, `bp.source.slice(...)` | In-process source envelopes/time-courses (`.stc` / `mne.SourceEstimate`) and volumetric NIfTI slices |
| Eye movements | `bp.eye.scanpath(...)`, `bp.eye.fixations(...)`, `bp.eye.pupil(...)` | Scanpath, viewing-time map, gaze position, main sequence, pupil size, proportion of looks, dwell time and reading measures from fixation and saccade tables |
| Behavior & distributions | `bp.behavior.plot(...)` | Raincloud, box, bar, correlation, and heatmap figures for behavioral or subject-level metrics |
| Multi-panel composition | `bp.mosaic(layout, subfigure_keys=...)` | Composable multi-panel Matplotlib figures with automatic `SubFigure` style inheritance and `label_panels()` |

Every plotting call executes directly in-process, returns a fluent `Display` handle (`.add_window(...)`, `.caption(...)`, `.qa(...)`, `.save(path, dpi=600, validate_qa=True)`), and accepts shared ergonomic options (`title`, `xlabel`, `ylabel`, `xlim`, `ylim`, `caption`, `save`, `style`, `palette`, `tone`, `style_mode`, `ax`, `subfig`, `cax`).

The lightweight `brainplot` CLI intentionally exposes only 4 inspection/diagnostic commands: `brainplot version`, `brainplot check-env`, `brainplot list-types`, and `brainplot inspect <path>`. Legacy v4 flat top-level aliases, JSON spec workers (`brainplot._worker`), and plotting CLI subcommands were removed in v5.0. Reference-to-Figure guide: [`brain-plot/references/customize.md`](brain-plot/references/customize.md).

---

## Use with Claude Code (Agent Skill)

In a Claude Code session, run `/brain-plot path/to/your/epochs` or ask *"draw the P3 of both groups with topographies"*. The agent:

1. **inspects** the data (`brainplot inspect`) and reads study notes;
2. **asks in rounds** with recommended defaults (paper vs. slide canvas, key comparison, groups, components, windows);
3. confirms the **v5.0 Python plotting script** (`bp.erp.butterfly_topomap`, `bp.mosaic`, etc.);
4. **renders** with `validate_qa=True`, opens the PNG, verifies the visual QA checklist, and delivers the files and caption facts.

---

## Rules, Testing & Pre-Commit

- [`docs/rules.md`](docs/rules.md): complete science, layout, style, and output rules enforced in code.
- Full test suite lives under [`tests/`](tests/):
  - Full v5.0 regression suite: `MPLBACKEND=Agg python -m pytest -q`
  - Installed API smoke test: `python examples/make_demo_data.py && python tests/test_brainplot_api.py`
  - Skill sync & static contract guards: `python scripts/sync_skill_docs.py --check && python scripts/check_skill_library_contract.py`
- Enable the local pre-commit hook (runs Ruff, Skill sync & contract checks, and mapped module tests on the staged snapshot):
  `git config core.hooksPath .githooks`

## License

MIT — see [LICENSE](LICENSE).
