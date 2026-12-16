# brain-plot

> **v4.0.0 Unified House Style:** Default rendering across both `brainplot` primitives and spec scripts now uses the unified journal L-shaped axes, bundled `Arimo` metric-compatible font fallback, translucent time windows, and reordered microstate colors. Pass `style="legacy"` (or `bp.set_style("legacy")`) to reproduce the v3.1.0 appearance. See [before/after comparisons](docs/house-style-v4/CHANGES.md) · [visual upgrade ledger](docs/visual-upgrade-20261203.md).

Paper-ready **ERP**, **EEG microstate**, **time-frequency**, **cluster-permutation result** and **source** figures
from Cartool, FieldTrip, EEGLAB, BESA, MNE, and tidy tables — in one converged `brainplot` Python package and unified CLI.

### 3-line researcher workflow

```python
import brainplot as bp

bundle = bp.load("path/to/cartool_or_fieldtrip_or_eeglab_or_besa_or_mne_or_csv")
# Optional last-mile derived compute (idempotent with provenance):
# templates = bp.load("path/to/templates.eph")
# res = bp.compute.backfit_microstates(bundle.waveforms, templates.data, sfreq=bundle.sfreq)
bp.plot(bundle).save("figure.png", dpi=600)
```

brain-plot is also available as a [Claude Code](https://claude.com/claude-code) skill backed by the unified `brainplot` CLI. The agent inspects
your data, asks a short series of questions (what the reader should see, which comparison, which components),
writes the answers into a JSON spec, gets your confirmation, draws the figure and checks the rendered PNG.

[中文说明](README.zh-CN.md)

[EEG plotting guide and build commands](docs/README.md) · [PDF](docs/brain-plot-eeg-guide.pdf)

| ERP waveforms + topographies (`bp.erp` + `bp.topo`) | Microstate templates + GFP segmentation (`bp.microstate`) |
|---|---|
| ![ERP](docs/images/example-erp.png) | ![microstate](docs/images/example-microstate.png) |

![Microstate templates + 64-channel butterfly + segmentation ribbon](docs/images/example-microstate-butterfly.png)

![Resting Alpha PSD, Motor Imagery ERD, and Temporal Generalization Decoding](docs/images/example-tfr-decoding.png)

*All showcase figures are rendered from real open-source 64-channel human EEG data from the [PhysioNet EEG Motor Movement/Imagery Dataset (EEGBCI v1.0.0)](https://physionet.org/content/eegmmidb/1.0.0/) (Schalk et al., 2004; ODC-By 1.0 license) via the compact offline fixture `examples/data/eegbci_real_fixture.npz` (`python examples/build_readme_figures.py`).*

## What it draws

| Figure | Command / spec | What you get |
|---|---|---|
| ERP + topography | `brainplot erp`, `kind: "combo"` (default) | One figure per component: stacked waveform panels (ROI mean) with the window as a gray band, one scalp map per line to the right, shared colour scale |
| Topographies only | `kind: "topo"` | Map blocks per panel, one colour bar |
| Waveforms by channel | `kind: "erp"`, `layout: "roi"` / `"single"` / `"grid"` | ROI mean, one figure per channel (`channels: "all"`), or a channel grid |
| Overview | `bp.erp.explore(...)` | 3 × 3 waveform grid and a condition × component map table, for choosing windows |
| Candidate windows | `bp.erp.find_windows(...)` | Heuristic suggestions only; you decide |
| Microstate states | `brainplot microstate`, `figure: "states"` | Template maps, butterfly or GFP panel, segmentation ribbon per condition (from your saved templates) |
| Microstate across K | `figure: "by-K"` | One row of templates per K, coloured by template identity |
| Time-frequency | `brainplot tfr` | Power (dB, log-ratio baseline) or ITC per condition over an ROI, optional window boxes with topomap rows |
| Cluster-permutation results | `brainplot cluster`, `layout: "columns"` / `"waves"` | From a saved cluster run (or BESA Statistics): channel × time t/F raster with µV topomaps, or per cluster a peak topomap beside the two conditions' waveforms (95 % CI) |
| Source maps | `brainplot source`, `figure: "windows"` / `"timeline"` | dSPM (or sLORETA / eLORETA) cortical maps on fsaverage per window or time point |

Every figure is written as PNG (600 dpi) and SVG with editable text, plus `_caption.md` (the facts to write a caption
from, per panel) and `_run.json` (spec, subject IDs, sample bounds, versions — everything needed to reproduce it).

**Visualization + Last-Mile Derived Compute.** Upstream continuous EEG preprocessing and from-scratch clustering/TFR/PSD estimation belong in MNE, FieldTrip, EEGLAB, Cartool, or BESA. `brainplot.compute` focuses strictly on idempotent, provenance-tracked last-mile steps (group summary stats, reference/polarity alignment, TFR baseline normalization, GFP & peaks, Cartool full-time-point microstate backfitting with zero `-1` gaps, and pre-plot significance testing).

## Install

Requires Python ≥ 3.10. On Windows with conda, use the same environment for
installation and your notebook kernel.

```powershell
conda create -n brainplot python=3.12
conda activate brainplot
python -m pip install git+https://github.com/lehu20001216-cpu/brain-plot
```

For editable development instead:

```sh
git clone https://github.com/lehu20001216-cpu/brain-plot.git
cd brain-plot
python -m pip install -e .
```

After installation, the unified `brainplot` CLI is available (`brainplot --help`, `brainplot check-env`, `brainplot erp <spec.json>`, `brainplot psd <spec.json>`, `brainplot mvpa <spec.json>`, `brainplot plot <spec.json>`).

For the regression suite and headless 3D setup, see [Testing](docs/testing.md).

Source maps also need `pyvista` (3D rendering) and the fsaverage template (`mne.datasets.fetch_fsaverage()`).

Check the environment (works even before MNE is installed): `brainplot check-env` → versions, bundled Arimo / system fonts, "OK".

To use it as a Claude Code skill, make the `brain-plot/` folder available under `~/.claude/skills/`:

```bash
# macOS / Linux
ln -s "$PWD/brain-plot" ~/.claude/skills/brain-plot
```
```bat
:: Windows (cmd)
mklink /J "%USERPROFILE%\.claude\skills\brain-plot" "%CD%\brain-plot"
```

## Check the install (synthetic data)

```bash
python examples/make_demo_data.py                                   # 2 groups × 12 subjects, standard/target
brainplot inspect examples/demo_data
brainplot erp examples/specs/p3_combo.json
brainplot erp examples/specs/grid_by_condition.json
brainplot erp examples/specs/p3_combo_inset.json                    # maps inside the waveforms
brainplot microstate examples/specs/microstate_k4.json
```

Figures appear in `examples/brain_plot_demo_data/` (`ERP_topo/`, `ERP/`, `microstate/`). The data are made up and only show that everything runs.

## Use it with Claude Code

In a Claude Code session:

```
/brain-plot path/to/your/epochs
```

or just ask, e.g. *"draw the P3 of both groups with topographies"*. The agent will

1. **inspect** the files (groups, conditions, trials, channels, time range, filter, reference) and read your
   analysis notes if there are any;
2. **ask in rounds**, each question with a recommended answer: the figure type and width, what the reader must see
   first, the key comparison (which variable is overlaid in a panel), groups and exclusions, components, channels
   and windows;
3. show the **spec** and wait for your yes;
4. **draw**, open the PNG and go through the QA list (overlaps, window consistency, colour scale, open items), then
   hand you the files and the caption facts.

Style (colours, polarity, fonts, colour map) follows the house defaults unless you ask for something else.

## Use it without an agent

```bash
brainplot inspect     path/to/data          # universal multi-software inspection
brainplot erp         spec.json             # ERP waveform + topography figure
brainplot microstate  microstate.json       # microstate templates / GFP / ribbon
brainplot tfr         tfr.json              # time-frequency power / ITC
brainplot cluster     cluster.json          # cluster-permutation results
brainplot source      source.json           # 3-D cortical source maps (requires brainplot[source])
brainplot plot        figure.json           # Figure Contract v2.0 multi-panel compositor
```

A minimal ERP spec:

```json
{
 "data": "../epochs",
 "conditions": {"standard": "Standard", "target": "Target"},
 "components": [{"name": "P3", "channels": ["CPz", "Pz"], "tmin_ms": 300, "tmax_ms": 460,
                 "window_source": "a priori"}]
}
```

Relative `data` and `templates` paths are taken from the spec file's folder. All keys:
[`brain-plot/references/spec.md`](brain-plot/references/spec.md); per-module guides in
[`brain-plot/references/`](brain-plot/references/) (`tfr.md`, `cluster.md`, `source.md`, …).

## Use it as a Python package (`import brainplot`)

Install once into the environment your notebooks use (editable: Python edits are live; reinstall after dependency changes):

```bash
cd brain-plot                       # the repository root
pip install -e .                    # + pymatreader for EEGLAB .set: pip install -e ".[eeglab]"
                                    # + pyvista for source maps:     pip install -e ".[source]"
```

Then, use the layered domain-namespace API (`bp.erp`, `bp.tfr`, `bp.topo`, `bp.microstate`, `bp.decoding`, `bp.stats`, `bp.source`, `bp.behavior`) or top-level polymorphic `bp.plot()`:

```python
import brainplot as bp

# Polymorphic auto-dispatch (in-process Display handle or declarative spec)
disp = bp.plot(evoked, picks=["Cz", "Pz"])
disp.add_window(0.30, 0.45, label="P3").caption("Cue-evoked P3").save("p3.png")

# Explicit domain namespaces with kind= consolidation
disp = bp.erp.plot(evoked, kind="waveform", picks=["Cz", "Pz"])
disp = bp.erp.plot(epochs, kind="image", picks=["Pz"])
disp = bp.tfr.plot(tfr_obj, kind="power", unit="dB")
disp = bp.tfr.plot(spectrum, kind="psd", bands=True)
disp = bp.topo.plot(evoked, times=[0.10, 0.22, 0.36, 0.50], kind="row")
disp = bp.microstate.plot(evoked, kind="butterfly", show_gfp=True)
disp = bp.decoding.plot(times, gen_matrix, kind="generalization", chance=0.5)
disp = bp.stats.plot(tvals, kind="cluster", times=times, channels=ch_names)
disp = bp.source.plot(stc, kind="timecourse")
disp = bp.behavior.plot(df, x="Condition", y="Alpha_dB", kind="raincloud")

# Declarative publication specs & shared verbs
bp.inspect("derivatives/epochs")                 # what is in the files (dict)
bp.erp.explore("explore.json")                   # overview figures
bp.erp.find_windows("spec.json")                 # candidate windows (list of dicts)
pngs = bp.erp.plot("spec.json")                  # full publication spec pipeline
bp.compose("figure.json")                        # Figure Contract v2.0 compositor
```

All 54 legacy flat top-level names remain available as backward-compatible aliases emitting `DeprecationWarning` (see the migration table in [docs/manual/migration.rst](docs/manual/migration.rst) and the [PDF guide](docs/brain-plot-eeg-guide.pdf)).

Plot functions take a JSON path (relative paths are resolved as in the corresponding CLI) or a
JSON-compatible dict (relative to the current working directory). They write the usual output files,
return absolute PNG paths, and preview them in Jupyter / VS Code (`show=False` disables the preview;
`show=600` sets its width). Use `python -m pip` from the conda or other environment chosen as the kernel.

Each declarative spec call runs in an isolated worker subprocess (`brainplot._worker`), so the notebook's backend, rcParams,
and open figures stay untouched. Input, dependency, and rendering errors raise `bp.BrainPlotError`;
a user interrupt still interrupts execution.

Optional installs: `.[eeglab]` for epoched EEGLAB, `.[source]` for PyVista (provide local fsaverage
separately), `.[neuro]` for NIfTI/surface panels and `.[excel]` for Excel tables. A source FIF can be
passed by path; in-memory MNE source inputs are round-tripped through temporary FIF files. Use the
original forward solution, since MNE FIF stores the original orientations. Only pass trusted specs,
data and cache files. The original CLI and skill usage are unchanged.

### Local plotting helpers and slide receipts

Use the installed `brainplot` package for the old `brainplot_api` helpers:
`state_colour`, `to_info_order`, `shared_vmax`, `topomap` (the framed template
map), `segment`, `common_sphere`, `STATE_COLOURS`, and `TOPO` keep their names
and signatures. For example, use `from brainplot import segment`. The old module
only forwards imports and emits `DeprecationWarning`; install the root package
in the same Python environment even when calling through that older skill import.

`slot` with `deck_policy` and direct `slide_in: [width, height]` are alternatives.
Relative deck-policy paths in JSON are resolved from that spec's directory.
Existing microstate specs keep chronological merging of short state runs. Set
`segment_merge: "shortest_first"` to use the local workflow's merge order.
Figure provenance receipts can contain local paths and content hashes so the
deck tooling can re-verify the inputs. Share the rendered image, not its receipt
or run record, unless the recipients should see those paths and identifiers.

## Input data

- One MNE file per subject: `*-epo.fif` (Epochs; conditions are event names) or `*-ave.fif` (Evoked; conditions are
  comments), or an epoched EEGLAB `*.set` (+ `.fdt`; conditions are the time-locking event types, the event at latency 0;
  a `.set` records no baseline or filter, so captions say "not recorded"). Subject ID = file name up to the first `_`, `-`
  or `.` (BIDS: `sub-01_…` → `sub-01`).
- Groups: sub-folders (`data/<group>/<subject>…`), a metadata column (`group_by`), or
  `data/<condition>/<group>/<subject>…-ave.fif`. A flat folder is one group.
- EEG in volts with channel positions (montage set). All subjects must share channels, sampling rate, time grid,
  baseline and filter; the scripts never re-reference, resample or interpolate — they stop and tell you what differs.
  Marked bad channels and flat channels also stop the run (a reference electrode kept at 0 µV can be allowed with
  `flat_channels`).

## Outputs

Everything goes to `brain_plot_<data folder name>/` **next to the data folder**, one sub-folder per kind, with names that say what the
figure is, e.g. `ERP_topo/ERP-topo_P3_CPz-Pz_300-460ms_groups-by-condition_v01.png`; a figure of only some groups or
conditions adds `_grp-…` / `_cond-…`. Nothing is overwritten: a re-render becomes `_v02` and older versions move to
`_history/`. Every figure's layout is checked in code (overlapping texts, text or legend on a line, text off the
canvas): warnings are printed and listed in `_run.json` (`layout_issues`). A cache (`brain_plot_<data folder name>/.cache/`, the 6 most
recently used, each can be tens of MB) makes later runs fast and is rebuilt when an input file changes.

## Rules and tests

- [`docs/rules.md`](docs/rules.md): the complete rule list (science, layout, style, outputs, microstate), a developer
  reference enforced by the scripts. What the agent itself follows (interview, stops, QA checklists) is in
  [`brain-plot/references/erp.md`](brain-plot/references/erp.md) and
  [`brain-plot/references/microstate.md`](brain-plot/references/microstate.md).
- Tests on synthetic data, one per module: `python brain-plot/test/test_<module>.py` (`erp_plot`, `layout`,
  `microstate`, `tfr`, `cluster`, `source`; `test_layout` uses realistic density: 64 channels, 7 conditions, 3 groups;
  each prints `OK`; tested with MNE 1.13 and matplotlib 3.10/3.11). `test_brainplot_api.py` checks the
  installed API; run it after `python examples/make_demo_data.py` (drawing tests are not silently skipped).
- A pre-commit hook runs the tests of the modules a commit touches: `git config core.hooksPath .githooks`.
- `docs/`, `HANDOFF.md` and `research/` are the project's development notes and review history.

## License

MIT — see [LICENSE](LICENSE).
