# Spec format (erp_plot.py v1)

A JSON object. Unknown keys stop the script (an old spec with `out` stops too: delete the key). Examples:
`examples/specs/` (synthetic data: `python examples/make_demo_data.py`). Relative `data` and `templates` paths are taken from the spec file's folder. Keep specs in `brain_plot_<data folder name>/specs/`.

Outputs go to `brain_plot_<data folder name>/` next to the data folder (rules O1–O3): `ERP_topo/ERP-topo_<component>_<channels>_<window>_<comparison>_vNN`,
`topo/topo_<component>_<window>_<comparison>_vNN`, `ERP/ERP-ROI_<channels>[_<band>-<window>]_<comparison>_vNN`, `ERP/ERP_<channel>_…` (single), `ERP/ERP-all-channels_<comparison>_vNN/` (single, all), `ERP/ERP-grid-<rows>x<cols>_<channels>_<lines>_<facet level>_vNN` (grid); a figure of only some groups or conditions, or with a `query`, adds `_grp-…`, `_cond-…` or `_query-<hash>` before `_vNN` (rule O3); each as
`.png .svg`, `_caption.md`, `_run.json`. `<comparison>` is `groups-by-condition` (`overlay: "groups"`) or
`conditions-by-group`.

## Required

| Key | Meaning |
|---|---|
| `data` | Folder with one `*-epo.fif` or `*-ave.fif` per subject; sub-folders are groups. Subject ID = file name up to the first `_`, `-` or `.`; BIDS names keep their label (`sub-01_task-x-ave.fif` → `sub-01`). |
| `conditions` | `{file_key: label}`; file_key is the event name (epochs) or comment (evoked). Order = panel/line order. |
| `components` | combo/topo: list of `{name, channels, tmin_ms, tmax_ms}` (+ optional `window_source`); one figure each. erp: optional gray bands `{name, tmin_ms, tmax_ms}` (+ optional `window_source`) (no channels), default none. `name`: letters/digits/`_`/`-`, unique ignoring case (it becomes a file name). `channels`: non-empty, no repeats. The window must lie inside `xlim_ms`. `window_source` (optional, caption only): where the window comes from, if the author wants it in the caption. |

## Optional

| Key | Default | Meaning |
|---|---|---|
| `kind` | `"combo"` | `"combo"`: waveforms + topomaps. `"erp"`: waveforms by channel (rule K1; needs `channels`, optional `layout`). `"topo"`: topomaps only, each panel a block of maps whose shape adapts to line and panel count (rule K2; e.g. 6 lines × 2 panels → 2 × 3, × 4 panels → 1 × 6), one shared colour scale. |
| `channels` | — | erp only: list of names (`roi`, `single`), `"all"` (`single`), or rows of names (`grid`, e.g. `[["F3","Fz","F4"],["C3","Cz","C4"],["P3","Pz","P4"]]`). |
| `layout` | `"roi"` | erp only: `"roi"` (mean of the channels), `"single"` (one figure per channel), `"grid"` (one figure per facet level, a panel per channel). |
| `map_placement` | `"side"` | kind `combo` only. `"side"`: stacked waveform panels, maps in a column right of each; the head size follows the panel height (at most 40 mm, map column at most 45 % of the width) and the block is centred on its panel. `"inset"` (rule L12): the panels in a grid in one figure, each with its maps (in one row) at its lower right; no gray band, no window text, one colour bar at the figure's right edge; nothing overlaps (rule L13, self-checked); when the maps do not fit, the spacing between the panels tightens, else the script stops. Output `ERP-topo-inset_…`. |
| `grid` | none | `map_placement: "inset"` only: rows × columns of the panel keys (condition keys, or group names with `overlay: "conditions"`), each once, rows of equal length, e.g. `[["c1","c2","c3"],["c4","c5","c6"]]`. Default: up to 3 panels in a row, 4 as 2 × 2, up to 8 in two rows. |
| `groups` | all sub-folders (or `group_by` values), alphabetical | Which groups, in order (colours follow this order). |
| `group_by` | none | Metadata column holding a between-subject group (e.g. `"WM"`), for a flat folder of epochs files; must be constant within each file. Groups are its values. |
| `exclude` | none | List of subject IDs, or `{subject_id: reason}` (reason optional, caption only); every ID must exist. |
| `query` | none | Pandas-style metadata query, epochs only (stops on `-ave.fif`). |
| `overlay` | `"groups"` | `"groups"`: one panel per condition, groups overlaid. `"conditions"`: one panel per group, conditions overlaid. |
| `ordered` | false | Conditions are ordered levels (viridis colours). |
| `linestyles` | all solid | One of `-`, `--`, `:`, `-.` per line, for a second factor in the same panel (rule T3). |
| `colors` | rule T3 | List of colours, one per overlaid line, in order (at most 7 lines). |
| `xlim_ms` | whole epoch | Display range; must include 0 and lie inside the data. |
| `polarity` | `"negative_up"` | or `"positive_up"` (every waveform panel, both axis styles; names get `_pos-up`, rule O3). |
| `axes` | `"box"` | v4 including grids; legacy defaults to cross. `"cross"`: spines through origin (0 µV, 0 ms), labels next to lines (rule T1). `"box"`: left + bottom axes with outside ticks, "Time (ms)" / "Amplitude (µV)" titles, thin 0-µV and dotted 0-ms lines; every ERP waveform figure (combo side/inset, erp roi/single/grid, explore) supports it. In a grid of channel panels the axis titles sit on the outer panels only. Also an explore key. |
| `claim` | none | Caption only: what the figure is meant to show (one sentence). Omitted → no caption line. |
| `key_comparison` | none | Caption only: the comparison the layout serves (e.g. "groups within each condition"). |
| `time_locked_to` | none | Event at 0 ms, as it should read in the caption; also appended to every output name as `_lock-<event>` (rule O3), so datasets locked to different events never share a name. ERP, explore and TFR specs. |
| `reference` | none | Caption only: reference scheme (files often don't store it). |
| `width_mm` / `height_mm` | 180 / 120 | Fixed final canvas (rule T6); content is fitted inside. Stacked waveform panels (and erp grid cells) need ≥ 15 mm each; the script stops and names the `height_mm` that works (rule L3). Sizes for paper and slides: `SKILL.md`, Canvas; ERP sizes by figure type: `erp.md`. |
| `cmap` | `"RdBu_r"` | Topomap colour map (a diverging map). |
| `error` | `"none"` | `"sem"` adds a between-subject ± SEM band. |
| `stats_note` | none | The author's statistical statement, copied into the caption facts. |
| `flat_channels` | none | Channels allowed to be constant over the epoch (rule S10), e.g. `["FCz"]` for a reference electrode kept at 0 µV; any other flat channel stops the script. Also in explore and microstate specs. |
| `differences` | none | Example: `[["A","B"]]`. Supported for `combo`, `topo`, and `erp`: subtract within subject before averaging. No group inference. See explore separately. |
| `ylim_uv` / `vlim_uv` | auto | Explicit amplitude y-limits (`[lo, hi]`, `lo < hi`) or symmetric topomap scale (`> 0` or `[lo, hi]`). Invalid/inverted limits fail closed. |
| `formats` | preset default (`["png", "svg"]`) | Output export formats: any non-empty subset of `"png"`, `"svg"`, `"pdf"`, `"eps"`, `"tiff"` (600 dpi LZW). |
| `style` | `"brain-paper"` | Style preset validated against `TOKEN_PRESETS` (including `"legacy"`). |
| `uncertainty` | none | Example: `{"encoding":"hops"}`. HOPs shows subject-resampled mean maps and rejects any metric. All encodings require ≥2 subjects per cell; values are in µV. Static metrics: sample SD, SEM = SD/√n or pointwise Student-t 95% half-width, not tests of significance. `kind: "topo"` only: orthogonal uncertainty encoding object `{encoding, ...}`. `encoding`: `"adjacent"`, `"bivariate_corners"`, `"bivariate_range"`, `"marker_size"`, `"bounds"`, or `"hops"`; except for HOPs, `metric`: `"sem"` (default), `"ci95"`, or `"sd"`. Optional encoding-specific keys: `bins` (2–9, bivariate), `max_marker_pt` (`marker_size`, Rule L11 exception), `k` (`bounds` with `metric: "sem"`), `n_boot`/`n_thumb`/`fps`/`seed`/`formats` (`hops`). |

## Not supported in v1 (stop, don't approximate)

Lateralised components (N2pc, LRP), CSD, response-locked data with no 0 in range, more than 7 overlaid lines. (Time–frequency is supported via `tfr_plot.py`, PSD via `psd_plot.py`, and MVPA decoding via `mvpa_plot.py`.)

## Time–frequency spec (`python tfr_plot.py plot <spec.json>`)

Required: `data` (folder of `*-epo.fif` files), `conditions` (`{key: label}`), `channels` (ROI list, e.g. `["Fz", "Cz"]`), `measure` (`"power"` or `"itc"`).

| Key | Default | Meaning |
|---|---|---|
| `measure` | — | `"power"` (total Morlet power relative to baseline, displayed in dB) or `"itc"` (inter-trial phase coherence, 0–1). |
| `channels` | — | List of channel names to average over for the ROI panels. |
| `grid` | up to 3 per row | Rows × columns of condition keys, e.g. `[["Hmet","Hlit","Hrep"],["Lmet","Llit","Lrep"]]`. |
| `groups` | all discovered | List of groups to draw (one figure per group). |
| `group_by` | none | Metadata column holding between-subject group (e.g. `"WM"`). |
| `exclude` | none | List of subject IDs to exclude. |
| `query` | none | Pandas-style query applied to epochs metadata (e.g. `"acc == 1"`). |
| `freqs` | `{"fmin": 3, "fmax": 40, "n": 30}` | Log-spaced frequencies dict or list of frequencies. |
| `n_cycles` | `"freqs/2"` | Number of cycles per wavelet, or `"freqs/2"` (~0.5 s wavelets). |
| `decim` | to ~100 Hz | Decimation factor for time points. |
| `baseline_ms` | `[-500, -200]` | Baseline interval in ms (measure `"power"` only). Omit both baseline keys for ITC. |
| `baseline_mode` | `"logratio"` | `"logratio"` (dB), `"percent"` (% change), `"zscore"` (z), `"ratio"` (ratio centered at 1.0), `"mean"` (mean-subtracted), or `"zlogratio"` (z-log). Measure `"power"` only. |
| `differences` | none | List of paired `[cond_a, cond_b]` contrasts drawn in a dedicated bottom row with its own symmetric color scale. |
| `sig_masks` | none | Path to `.npz` or mapping of condition/contrast key to boolean `(n_freqs, n_times)` significance mask drawn as stepped outlines. |
| `formats` | preset default | Output formats subset of `["png", "svg", "pdf", "eps", "tiff"]`. |
| `xlim_ms` | `[-500, 1500]` | Time range to display in ms. Must not reach into edge zone. |
| `windows` | none | List of `{name, fmin, fmax, tmin_ms, tmax_ms}`. Adds dashed rectangle in panels and a topomap row per window. |
| `cmap` | `"RdBu_r"` (power) / `"Reds"` (itc) | Colormap for TF panels and topomaps. |
| `width_mm` | 180 | Figure width in mm. |
| `height_mm` | auto | Figure height in mm (~1.4 : 1 per panel plus 26 mm per topomap row). |

Outputs go to `TFR/` under the output root: `TFR-<measure>_<channels>_<group>[_<windows>]_vNN.png/.svg`, `_run.json`, `_caption.md`.


## Cluster spec (`python cluster_plot.py plot <spec.json>`)

Reads a saved MNE spatio-temporal cluster run: a folder with `time_axis.csv`, `channel_order.csv`, `run_metadata.json`,
`input_manifest.csv` and one sub-folder per test, each with `observed_statistic.npy`, `significant_cluster_union_mask.npy`,
`test_metadata.json` and `cluster_summary_significant.csv`. Never computes a test; the only computed number is the µV
mean difference.

Required: `data` (the run folder), `tests` (non-empty list of test folder names, each once).

| Key | Default | Meaning |
|---|---|---|
| `labels` | test's `name` | `{test folder: column title}`. |
| `color` | `"stat"` | `"stat"`: the test statistic (t/F) in the raster; `"uv"`: the µV mean difference. |
| `display` | `"masked"` | `"masked"`: only significant samples coloured; `"contour"`: full map, significant samples outlined. |
| `topo` | `"bins"` | `"bins"`: µV maps averaged in `topo_bin_ms` bins; `"clusters"`: one map per significant cluster window. |
| `topo_bin_ms` | 100 | Bin width in ms (`topo: "bins"`). |
| `channel_order` | `"lmr"` | Raster row order: `"lmr"` groups left / midline / right by the channel name as MNE `make_1020_channel_selections(midline="12z")` reads it (names ending in 1, 2 or z are Midline, other odd digits Left, other even digits Right; anterior first, blank row and group name between groups); `"file"` keeps the result-file order. |
| `layout` | `"columns"` | `"columns"`: ONE figure for all tests — a column per test (three stacked Left / Midline / Right raster sub-panels at equal height, one shared raster colour bar) with a row of topomaps per test below (one shared map colour bar). `"columns"` needs `channel_order: "lmr"`, at most 3 tests and, under `color: "stat"`, one statistic across the tests; the name gets `_columns_t<NN>[-t<NN>…]`. `"waves"`: ONE figure per drawable test, one block per significant cluster — a µV-difference topomap at the cluster peak window beside the two compared conditions' grand-average waveforms over `waves_channels` (95 % CI bands, cluster window shaded); 1 block in one column, 2–6 in two (three clusters = 2 + 1), more than 6 split into `_part1`, `_part2` of 6; one small µV colour bar right of every topomap (shared scale across the figure); needs `waves_channels`, works on the kinds with a single difference wave and ≥ 1 significant cluster, and skips the rest (one terminal line, `waves_skipped` in `_run.json`); the name gets `waves_t<NN>[_partN]`. |
| `sig_marker` | `"dots"` | cluster: the mark on significant channels in every topomap. `"dots"`: white dots (default). `"stars"`: yellow stars (MNE / paper style). Changes the shape only; the name gets `_marker-<value>` (none for dots). |
| `polarity` | `"negative_up"` | cluster `layout: "waves"` only: `"negative_up"` or `"positive_up"` for every waveform panel. |
| `waves_channels` | none | cluster `layout: "waves"` only: the channels the waveforms average — a non-empty list of channel names (used for every cluster), or a `{"<test slug>/<cluster id>": [names]}` mapping (non-empty lists of non-empty names; the id is written as digits). A cluster without a list stops the render before any figure and the message lists the recommended channels (the six with the largest summed \|t\| in the cluster window). |
| `peak_window_ms` | none | cluster `layout: "waves"` only: `[lo, hi]` two numbers with `lo < hi` (ms), replaces the computed peak window (peak ± 25 ms clipped to the cluster window) for every cluster; the map label reads `<lo>–<hi> ms`. |
| `waves_xlim` | `"epoch"` | cluster `layout: "waves"` only: `"epoch"` (the whole evoked time axis) or `"window"` (only the tested range `times_ms[0]`..`times_ms[-1]`). |
| `width_mm` | 180 | Figure width in mm. |
| `height_mm` | auto | Figure height in mm. |
| `time_locked_to` | none | Event at 0 ms; also appended to the file name as `_lock-<event>`. |
| `claim` | none | Caption only: what the figure is meant to show. |

Outputs go to `cluster/` under the output root: with `layout: "columns"` (default) one figure, `cluster_<color>-<display>_columns_t<NN>[-t<NN>…]_topo-<bins<step>ms|clusters>[_lock-<event>]_vNN.png/.svg`, whose `_run.json` holds every test's record; with `layout: "waves"` one figure per drawable test (plus `_partN` when a test has more than 6 clusters), `cluster_waves_t<NN>[_partN][_lock-<event>]_vNN.png/.svg` (`NN` = the test's leading number).

## Source reconstruction spec (`python source_plot.py plot <spec.json>`)

Required: `data` (folder of `*-epo.fif` files), `conditions` (`{key: label}`).

| Key | Default | Meaning |
|---|---|---|
| `figure` | `"windows"` | `"windows"`: discrete component windows; `"timeline"`: timecourses across time points. |
| `windows` | none | Required for `figure: "windows"`. List of `{name, tmin_ms, tmax_ms}`. |
| `times_ms` | `[100, 200, 300, 400, 500, 600, 700, 800]` | Time points in ms (`figure: "timeline"` only). |
| `half_width_ms` | 50 | Time window half-width in ms around each time point (`figure: "timeline"` only). |
| `method` | `"dSPM"` | Minimum-norm inverse method (`"dSPM"`, `"sLORETA"`, or `"eLORETA"`). |
| `lambda2` | `1/9` (~0.111) | Regularization parameter. |
| `loose` | 0.2 | Orientation constraint on cortical surface (0: fixed, 1: free). |
| `depth` | 0.8 | Depth weighting exponent. |
| `noise_cov_ms` | `[-200, 0]` | Pre-stimulus noise covariance window in ms. Must not end after 0 ms. |
| `baseline_ms` | `[-200, 0]` | Baseline interval in ms applied to epochs. |
| `threshold_pct` | 90.0 | Percentile for `fmin`, below which the cortex is transparent grey. |
| `max_pct` | 99.5 | Percentile for `fmax`, upper limit of hot colormap. |
| `subjects` | all found | Optional subset of subject IDs to include. |
| `exclude` | none | List of subject IDs to exclude or `{id: reason}` dict. |
| `query` | none | Pandas-style query applied to epochs metadata (e.g. `"acc == 1"`). |
| `width_mm` | 180 | Maximum figure width in mm; the canvas fits the content and may be narrower. |
| `time_locked_to` | none | Caption fact and file name part. |

Outputs go to `source/` under the output root: `source-<figure>_<method>[_<windows>]_vNN.png/.svg`, `_run.json`.


## Microstate spec (`python microstate_plot.py plot <spec.json>`)

Required: `data` (any loader layout, including `<condition>/<group>/<subject>*-ave.fif`), `conditions`, `templates`
(path; `{k}` is replaced, e.g. `…/centers_k{k:02d}.npz`), `k` (integer for `figure: "states"`, list for `"by-K"`).

| Key | Default | Meaning |
|---|---|---|
| `figure` | `"states"` | `"states"`: one K, templates + time panels; `"by-K"`: template rows for several K; `"compare"`: multiple rows at one K matched 1-to-1 against a reference row (`rows`, optional `state_labels`, `compare_name`, `match_threshold`, `divider_after`; `conditions`/`templates` not required). |
| `blocks` | `["topo", "butterfly", "ribbon"]` | Any of `topo`, `butterfly`, `gfp`, `ribbon`, with `butterfly` and/or `gfp`; order sets the file name. |
| `window_ms` | `[0, 800]` | Segmented and drawn range (as in the analysis). |
| `min_segment_ms` | 30 | Shorter runs merge into the better-fitting neighbour. |
| `polarity` | `"sensitive"` | `"insensitive"` if the analysis ignored map polarity (pycrostates' default): identity across K uses \|r\|, and maps are shown with a consistent sign (rule MS5). |
| `per_group` | false | One row per condition × group instead of per condition (at most 2 rows without a grid). |
| `grid` | none | Rows × columns of condition keys (or `"<cond>/<group>"` with `per_group`), e.g. `[["Hmet","Hlit","Hrep"],["Lmet","Llit","Lrep"]]`; required for more than 2 conditions (rule MS9). |
| `vlines_ms` | none | Optional list of times (ms) inside `window_ms`; draws dashed vertical lines on every time panel. |
| `order` | none | Template indices in display order (a permutation of `range(k)`), used instead of the per-figure latency order (rule MS4). Use it to give several group figures one shared numbering and colour per template. |
| `hatch` | false | true: hatch samples whose GFP is below the pre-stimulus 95th percentile (rule MS3); needs pre-stimulus samples. |
| `templates_source` | none | Caption only: which analysis made the templates. |
| `identity_threshold` | 0.9 | by-K: signed r at which two templates count as the same map. |
| `groups`, `exclude`, `flat_channels`, `width_mm`/`height_mm` (180 × default by layout, rule MS10: 1 row 62 with maps / 80 without; 2 rows 110 / 140, with both panel types 70 / 90; grid 100), `cmap`, `reference`, `time_locked_to` | | As above; the last two only feed the caption facts. |

## Explore spec (`python erp_plot.py explore <spec.json>`)

Overview figures for choosing components and windows — not paper figures, no window bands, no interview needed.
Required: `data`, `conditions`. Also accepted from above: `groups`, `group_by`, `exclude`, `query`, `colors`,
`linestyles`, `ordered`, `xlim_ms`, `polarity`, `width_mm`/`height_mm`, `cmap`, `flat_channels`.

| Key | Default | Meaning |
|---|---|---|
| `channels` | `[["F3","Fz","F4"],["C3","Cz","C4"],["P3","Pz","P4"]]` | Waveform grid, rows front to back, each row left to right; every name must exist. |
| `components` | none | `[{name, tmin_ms, tmax_ms}]`; topomap table columns (tentative windows). No components → no table. |
| `differences` | none | `[[A, B], …]` condition keys; adds A − B difference-map rows (within subject, then averaged; own colour scale). |
| `topo_scale` | `"global"` | One colour scale for all condition maps; `"component"` = one per column (horizontal µV bar under it). |

Outputs per group: `ERP/ERP-grid-<rows>x<cols>_conditions_<group>_vNN` (all conditions overlaid per channel, shared
y-range, legend centred under the grid) and `topo/topo-table_<components>_<group>_vNN` (rows = conditions +
differences, columns = components), `.png/.svg`.

## Universal Figure Contract v2.0 (`python brain_plot.py <inspect|validate|plot> <spec.json>`)

Composes heterogeneous panels into a single publication figure with shared `IdentityRegistry` colours/scales and structured `brain_qa` auto-repair:

| Key | Default | Meaning |
|---|---|---|
| `spec_version` | `"2.0"` | Contract version. |
| `preset` | `"brain-paper"` | `"brain-paper"`, `"brain-slide"`, `"nature"`, `"neuroimage"`, or `"elife"`. |
| `palette` | `"lancet"` | `"psy_eeg"`, `"okabe_ito"`, `"lancet"`, `"npg"`. |
| `width_mm` / `height_mm` | preset / `130` | Fixed physical canvas size in mm. |
| `layout` | `{"rows": ..., "cols": 2}` | Grid dimensions; each panel may set `row`, `col`, `rowspan`, `colspan`. |
| `datasets` | `{}` | Named dataset paths (`{id: {"path": "..."}}`). |
| `panels` | required | List of panel objects (`type`: `"erp_table"`, `"erp_image"`, `"tfr"`, `"microstate_3in1"`, `"stats_paired"`, `"stats_scatter"`, `"stats_forest"`, `"behavior_raincloud"`, `"behavior_box"`, `"behavior_bar"`, `"behavior_line"`, `"behavior_density"`, `"behavior_corr"`, `"behavior_heatmap"`, `"conn_matrix"`, `"conn_circle"`). |
| `out_dir` / `name` | `"brain_plot_out"` / `"figure"` | Versioned `_vNN` outputs (`.png`, `.svg`, optional `formats: ["pdf"]`, `_run.json`, `_caption.md`); prior versions move to `_history/`. |


### Precomputed TFR panels (universal composer)

Provide one real channel × frequency × time array. MNE HDF5 must identify a single power or ITC object; generic power is labelled Power, never assumed to be dB. NPZ power is already in dB and ITC is dimensionless in [0,1]. Use `measure` when both are present. No unit conversion is performed.
