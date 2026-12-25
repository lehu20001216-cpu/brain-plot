# Changelog

## 5.0.0 (unreleased)

- **Fixed:** with matplotlib before 3.11 no figure could be saved: every letter was reported as missing from the font.
- **Changed:** two bars are as wide as four (6 mm instead of 14).
- **Fixed:** time-frequency figures no longer label power that was not corrected as corrected. `baseline=` stops with
  advice when the power already has a baseline, or when a logarithm meets values that are not above 0.
- **Fixed:** `baseline=..., mode="logratio", unit="dB"` drew log10 values under the name dB, ten times too small.
- **Fixed:** `subject=["site", "id"]` took two people as one when their joined names were equal.
- **Fixed:** `behavior.paired(annotate_stats=True)` tested the first two of three conditions without saying so, and did not
  follow `order=`. It now tests the two conditions drawn and refuses more.
- **Fixed:** `alpha=` of `erp.waveform` had no effect on the clusters of an MNE test given as `mask=`.
- **Added:** the help of `erp.waveform` explains every argument, with examples; tutorial "Plotting ERP waveforms".
- **Added:** `erp.waveform_topomap_bar` puts waveform, maps and the mean amplitude of each component in one figure, the
  value of every person as a dot. Component windows can have names: `windows={"N170": (0.11, 0.15)}`.
- **Added:** `stats.topomap_waveform` draws one block per significant cluster: the map at its peak and the waveforms of
  six electrodes in it. `stats.raster_topomap` takes `{contrast: result}` and puts the contrasts side by side.
- **Added:** `bp.contra_ipsi` makes contralateral and ipsilateral averages (N2pc, CDA, LRP) that ERP figures take.
- **Added:** less typing in ERP figures. `picks={"Left": ["P7", "PO7"], "Right": ["P8", "PO8"]}` draws a panel per region;
  `colors=` and `linestyles=` take one level of a factor (`{"met": "#12A594"}`); `labels={"met": "Metaphor"}` renames
  conditions or levels everywhere in the figure; `order=["rep", "met", "lit"]` puts them in order.
- **Added:** `size_mm="single"` (85 mm wide) and `size_mm="double"` (180 mm); the figure chooses its height.
- **Changed:** a misspelt electrode is answered with the right name: `no electrode "po8"; did you mean "PO8"?`
- **Fixed:** `labels=` was dropped without a word by `stats.scatter`, `stats.paired` and source time courses.
- **Added:** Chinese, Japanese and Korean text is drawn with a font of the computer (Microsoft YaHei, PingFang, Noto);
  Latin text stays in Arial. A character that no font has stops the save instead of becoming an empty box.
- **Added:** every ERP, map and cluster figure writes its caption: electrodes, conditions, windows, baseline, filter and
  reference as far as the data know them. `caption=` replaces it.
- **Added:** `d.save("figure.csv")` writes the numbers behind a figure as a long table; people are numbered, not named.
- **Fixed:** `bp.compose` drew a map given as an array in V or mV with a colour bar in µV that was 1e6 or 1e3 times too
  small, so the map was saturated. The numbers are now converted.
- **Fixed:** in `bp.compose` waveforms of different units could share a y axis, and `vlim=` of one map changed its neighbours.
- **Fixed:** `bp.compose` stops with advice where panels that cannot get narrower used to overlap; `stats.qq` panels share a
  key; long names, many conditions and two-line titles are no longer cut off or drawn over each other.
- **Changed:** in `bp.compose` maps beside a plot are as high as the plot: one map grows to its height, a table of maps
  gets smaller heads (12 mm at least) and ends level with the tick labels, or with the name of the axis where the key of
  the figure stands below. Plots in equal columns keep 1.6 times their height while the page has room;
  waveforms under three linked maps are about twice as wide as high.
- **Changed:** `erp.butterfly_topomap` and `tfr.tfr_topomap` are laid out like `bp.compose`: two conditions stand side by
  side. They make their own figure and refuse `ax=`, `cax=` and `subfig=`.
- **Changed:** `bp.compose(..., size_mm=(width, height))` is about seven times faster.
- **Fixed:** a map of `AverageTFR` was labelled µV and, in V², drawn almost blank; it says "Power" and has its own scale.
- **Fixed:** the maps of `butterfly_topomap` and `tfr_topomap` were saturated where the field peaks between electrodes.
- **Fixed:** `tfr_topomap` of several conditions with `mode="logratio"` could not be saved: the bar label was cut off.
- **Fixed:** on small pages (`size_mm="single"`, 88 mm) heads shrank to 7 mm and the names of windows ran together.
- **Changed:** in `bp.compose` rows of equally many panels have the same columns, all of one width; a panel alone below
  several is as wide as one of them and stands in the middle.
- **Fixed:** crowded names below categories and matrices are turned; numbers in a heatmap keep enough contrast.
- **Added:** `p_values=` draws your own p values as brackets in the behaviour figures, from `{("met", "lit"): 0.003}` or from
  the pairs table of `emmeans` as R writes it; `stars=True` writes stars. No test is computed.
- **Added:** `y=["RT", "ACC"]` draws a panel per measure in every figure that takes `y=`.
- **Added:** `stats.sweep` draws the predictions of a mixed model from the tables of `emmeans`, `ggeffects` and `predict`,
  `raw=` with the data below them; a further factor becomes panels, and rows that share a place are refused.
- **Added:** `stats.forest` reads the table of `broom.mixed::tidy`. The intercept is left out and the caption says so;
  `reference=1` puts the dashed line at 1 for odds ratios.
- **Added:** ERP figures and maps warn when averages differ in filter, baseline or reference, and when a drawn channel is
  flat, and name the person and condition.
- **Changed:** `unit=` of maps and waveforms may be any text: with `"a.u."` the values are drawn as they are.
- **Fixed:** every scalp map drew the electrodes about 2 cm too far forward when their positions came from a real head
  (their origin lies between the ears, behind Cz). The head is now centred on the 10-10 names, as with MNE's
  `sphere=(0, y, 0, r)`; values and positions in the data do not change. Nets with other names (EGI `E1`…) stay as
  they were.
- **Added:** `topo.electrodes` shows where the electrodes are, each name inside its circle, and regions in colour
  (`rois=`).
- **Fixed:** `erp.waveform` and `erp.waveform_topomap` of a 3 x 2 design in two groups could not be saved, though their
  key named every level.
- **Changed:** behaviour figures are wider than high (54 x 42 mm for two conditions), with `split=` as well.
- **Added:** `behavior.bar` and `behavior.box` take `hue=`: its levels stand side by side in one panel.
- **Fixed:** `behavior.box` ignored `show_points=True`; every observation is drawn now, and `show_points=False` leaves
  those beyond the whiskers.
- **Fixed:** in `bp.compose` and `erp.waveform_topomap` the letters and names of one row stand on one line, and the name
  of a waveform always stands above its electrode name.
- **Changed:** a level that all conditions share is not written: `Metaphor/High` and `Metaphor/Low` are `High` and `Low`
  and repeated `butterfly_topomap` and `tfr_topomap` have bold names on the left like every other panel.
- **Changed:** time-frequency images, single-trial images and spectra are lower (48 mm) with short colour bars.
  `tfr.tfr_topomap` is 88 mm wide and gives the maps and the image a scale each, so the image is no longer pale; its
  leaders run straight down to the marks. `tfr.waveform_tfr` puts up to three conditions on one time axis.
- **Changed:** `erp.butterfly` draws the global field power unless `show_gfp=False`.
- **Changed:** `erp.erpimage` smooths neighbouring trials by an amount that grows with their number, up to 3 trials, and
  the caption says so; `sigma=0` draws the raw trials.
- **Changed:** the lines of `behavior.interaction` join the means at the category itself, so they cross only where the
  means do.
- **Fixed:** a factor written in numbers, such as 0 and 1, is named when a behaviour figure averages over it.
- **Fixed:** `ylim=` of one panel of `bp.compose` no longer counts the values of the other panels as outside.
- **Fixed:** `topo.topomap(..., difference=True)` left the difference out when crossed conditions had several windows; it
  says now that crossed factors need `bp.difference`.
- **Changed:** every row of scalp maps in a composed figure has its own short colour bar, all on one scale. Heads above
  or below a waveform are as large as beside it.

- **Changed:** every figure draws from its data alone; only data (`times=` of an array, `observed=` of `stats.null`,
  `screen=` of gaze) are asked for. Tables of values get their columns, single trials, power and differences the
  electrode Pz or Fz, Cz and Pz, `microstate.tanova_gfp_topomap` its window. `erp.difference` of a plain table is the
  first of two conditions, or of the factor with two levels, minus the second.
- **Changed:** `erp.butterfly_topomap`, `tfr.tfr_topomap`, `erp.erpimage_waveform` and `tfr.waveform_tfr` take several
  conditions: one drawing each, the same moments and one scale. `erp.butterfly` takes three factors, `tfr.psd`
  `{condition: Spectrum}`. The maps of `butterfly_topomap` stand at the most prominent peaks, not the highest.
- **Changed:** `tfr.psd` of an `EpochsSpectrum` has no band unless `ci=` asks for it.
- **Changed:** `windows=` that only shaded is `mask_window=`, with `mask_title=`, in `difference`, `gfp`, `timecourse`,
  `raster`, `tanova`, `quantiles`, `pupil`, `waveform_tfr` and `envelope_waveform`; the old name works with
  `FutureWarning`. `stats.raster_topomap` no longer marks its window in the raster.
- **Changed:** `erp.waveform_topomap` shows one window left to itself, the higher of the two most prominent peaks, and
  puts up to six maps beside the waveform.
- **Fixed:** `tfr.waveform_tfr` without `picks=` drew Pz above and the mean of all channels below; both show Pz.
- **Fixed:** `behavior.quantiles` refuses a table with one value per person, whose curves would be flat.
- **Changed:** `erp.waveform`, `topo.topomap`, `erp.waveform_topomap` and `behavior.points` draw from the data alone.
  Conditions get colours, a second factor dashes, the `group` of people a panel each; `waveform` shows Fz, Cz and Pz in
  a panel each, `waveform_topomap` Pz; `topomap` shows 50 ms around the two most prominent peaks of the global field power
  of the overall mean. What was chosen is printed, with columns averaged over. `"auto"` is the default in `help()`.
- **Changed:** time windows are shaded only with `mask_window=`, and named with `mask_title=`. `windows=` of
  `erp.waveform` still works with `FutureWarning`; `bp.compose` and `waveform_topomap` no longer shade the windows of
  their maps.
- **Changed:** maps of two crossed factors stand in columns and rows, one block per window; the key below such figures
  has one entry per level. No figure writes `n =` any more; the caption still does.
- **Fixed:** `behavior.paired` refuses conditions of unequal length and a single condition, and a missing value
  (`np.nan`) no longer joins the values of different people; `stats.topomap`/`stats.raster` refuse a window without
  samples and suggest seconds; `behavior.quantiles` refuses `times=` that are not percentiles; an unknown argument is
  answered only with names the figure takes; `microstate.templates_gfp` and `templates_butterfly_ribbon` say so when the
  templates fit badly only because of `polarity="sensitive"`.
- **Fixed:** figure clarity, labels, and captions: `raincloud`/`box`/`violin` caption their marks and counts and
  correct `behavior` help text; `points`/`interaction` with `hue=` caption `Colours: <col>.`; `histogram`/`ecdf`/`qq`
  use a named `pandas.Series` name as axis label; `stats.heatmap` writes numbers only when they fit and shows a
  colour key when it does not;
  `source.cortex(signed=True)` uses one shared exponent and non-overlapping ticks on the colorbar; `source.slice` of a
  NIfTI volume labels `L`/`R` and world coordinate; `source.envelope_waveform` shares the overlapping time span or
  refuses disjoint spans; `tfr.tfr_topomap` excludes the outer 5% border during auto peak search and never clips point
  circles; ICA properties captions both colour scales; `decoding.decoding` help matches `(data, scores=None)`;
  `stats.forest` accepts `labels`/`label` and reminds on unused columns; `behavior.quantiles` labels ready arrays as
  `Value`; `source.glassbrain` warns and captions when negative maps are drawn as absolute values.
- **Fixed:** clearer errors and reminders across figures: `_nearest` never suggests the rejected keyword itself;
  nested `{group: {condition: ...}}` dicts explain `split=` and flat labels; `erpimage` suggests `.T` when `times`
  matches axis 0; `topomap(windows=...)` empty-window errors include the seconds hint; `microstate` reminds on
  `(times, people)` label arrays; `microstate.transitions` accepts `(K, K)` / `(people, K, K)` probability matrices,
  validates row sums, notes the diagonal in the caption, and adds `self_transitions=True`; `behavior.*` refuses text
  `y=` with a swap hint; `palette={...}` names `colors=`; `ylim=` reminds when behavior points lie outside;
  `paired(subject=...)` reminds when another subject-named column has more values; `ecdf`/`histogram`/`qq` refuse tall
  2-D arrays; `colors=` matches plain `-` to `−`; `waveform_tfr` names swapped arguments; ICA properties refuses
  non-Epochs/Raw inputs clearly; `tfr.tfr` averages named `picks=[...]` and names them in the caption; `connectogram`
  no longer warns about `subplots_adjust`; `read_evokeds` prints `1 file` / `N files` when filenames do not name
  participants.
- **Changed:** `microstate.templates_gfp`, `templates_butterfly_ribbon`, and `tanova_gfp_topomap` now take
  `(templates, evoked)` and `(dissimilarity, evokeds)` in the order of their names. The old positional order and old
  keyword names (`centers=`, `templates_by_method=`, `data=`) keep working with `FutureWarning`. Transposed or
  mismatched template matrices report both channel counts and suggest `templates.T` when transposing fits.
- **Changed:** `histogram`, `ecdf`, and `qq` now use `x=` for values and `hue=` for groups (`value=`/`group=` keep
  working with `FutureWarning`). Raincloud-style `x="condition", y="rt"` calls are refused. Without `hue=`, a table
  is drawn as one group instead of splitting by its first text column.
- **Changed:** `min_segment_ms` is now `min_ms` on `templates_gfp` and `templates_butterfly_ribbon`, and
  `min_peak_distance_s` is now `min_peak_distance_ms` on `butterfly_topomap` (old names keep working with
  `FutureWarning`).
- **New:** `behavior.quantiles` accepts a long trial table (`x=`, `y=`, `subject=`, `hue=`, `order=`) and computes
  within-subject percentile differences, refusing missing subjects or incomplete pairs.
- **Fixed:** `stats.topomap`, `source.cortex`, `source.ortho`, and `source.glassbrain` now expose real signatures,
  help text, and `.pyi` stubs (along with `ica.topomap` stubs). `stats.topomap` refuses misspelt keyword arguments.
- **Fixed:** reminders warn and note in the caption when `raincloud`/`box`/`violin` receive repeated rows per person,
  when `bar` has `ylim=` excluding 0, when `scatter` drops rows without finite x or y, and when `microstate.tanova`
  (or `tanova_gfp_topomap`) receives p-value-like curves. `bar(..., ci="se")` / `ci=0.9` captions now match the drawn
  interval instead of always saying 95% CI.
- **Fixed:** `stats.raster_topomap` (and `topo_animate`) validate `times=` with `seconds()` and refuse windows with
  no samples by name. `hue=` errors on figures without `hue=` now suggest `split=`. `bp.read_evokeds` accepts a single
  file path.
- **New:** `size_mm=(width, height)` works on every figure that has a page of its own, combined figures, map rows, ICA and
  source figures included: the panels stretch to exactly that page, maps and brains stay round, letters keep their size.
  A page too small for the content is refused and the message gives the least it needs. `bp.compose` takes it too.
- **Fixed:** a microstate has one colour in every figure. `share` and the rows of `ribbon` gave `S3` the colour of `S2`
  when `S2` was missing; other names followed the order of the data in `coverage`, `ribbon` and `gfp`; `gfp` coloured
  samples labelled `"Unassigned"`; some style presets coloured `ribbon` and `coverage` unlike the template maps.
- **Changed:** `colors=` is the name in all microstate figures, in order or by state (`colors={"S3": "#c8321e"}`);
  `state_colors=` still works and warns.
- **New:** `colors=` works on every figure that shows conditions in colour, in order or by name
  (`colors={"met": "#1f4e9c"}`): also `raincloud`, `box`, `violin`, `bar`, `paired`, `histogram`, `ecdf`, `qq`, `psd`,
  `decoding`, `sweep`, `scatter`, `saccades`, `position`, `traces`, `waveform(by="electrode")`, `erpimage_waveform`,
  `waveform_tfr` and `envelope_waveform`; `difference`, `gfp`, `timecourse`, `tanova`, `quantiles`, `pupil`, `looks`,
  `waveform_topomap` and `tanova_gfp_topomap` take names too.
- **Changed:** a list of `colors=` shorter than the conditions is refused instead of used again from the start.
- **Fixed:** `plt.savefig` right after a figure saves that figure; without a pyplot figure of its own it wrote an empty page.
- **Changed:** calls that drew a wrong figure without a word are refused, and the message says what to write instead:
  `source.cortex(time=)` outside the data; `source.ortho`/`glassbrain` of an array without `affine=`; `tfr.psd` of an
  array that does not say what it holds (`unit=` or `db=`); a `behavior.paired` table without a column for the people;
  `histogram`/`ecdf`/`qq` of a table with several number columns and no `value=`; a `decoding.confusion` whose rows do
  not add up to 1; several rows of `decoding.decoding` scores without `ci=` or `labels=`; several `picks=` or a `ylim=`
  in the ICA sheet; `erp.gfp` of one channel; `unit="V"` on microvolts.
- **Fixed:** `tfr.psd` labels converted power `dB re 1 <unit>` and no longer guesses from the sign whether values are dB;
  loaded EEGLAB spectra (dB) and spectra in µV² keep their scale.
- **Fixed:** `stats.topomap` without a test no longer states that no cluster is significant; `stats.null` has `tail=`, a
  neutral axis name, and says when it shows absolute values; `stats.forest` reads `ci_low` and `ci_high`;
  `source.glassbrain` of negative values is not blank; `xlim=` of the ICA sheet moves the trials, not the scalp map.
- **Fixed:** microstate samples without a state (`-1`, `None`, `"Unassigned"`) are no state of their own in `coverage`,
  `transitions`, `share` and `ribbon`; the caption says how many there are.
- **Fixed:** `bp.tfr.waveform_tfr` no longer hardcodes the colorbar label to `dB` (defaults to `Power` unless `unit=` or
  baseline correction is given), and now accepts `baseline=` and `mode=` reusing `bp.tfr.tfr`.
- **Changed:** When `bp.tfr.tfr` (or `waveform_tfr`) applies baseline correction itself and neither `unit=` nor
  `quantity=` is supplied, the colorbar label reflects the mode (`log10 ratio`, `Change (fraction)`, `z`, `Ratio`,
  or `Power change`) instead of generic `Power`.
- **Fixed:** `bp.tfr.tfr(..., by="electrode")` rounds millisecond tick labels in its corner scale axis to integers
  (e.g. `−199` / `797 ms` instead of `−199.219` / `796.875 ms`).
- **Fixed:** `bp.tfr.psd(spectrum, aperiodic=True)` now accepts MNE `Spectrum` and `EpochsSpectrum` objects directly,
  averaging across epochs and channels and inferring the linear unit via `extract_spectrum`.

- **Changed:** `bp.tfr.tfr` and `bp.tfr.tfr_topomap` now raise `ValueError` when `baseline=` or `mode=` is passed with
  `measure="itc"` (unless `None`), instead of ignoring it silently. ITC is drawn as raw 0 to 1 values without baseline
  correction; to baseline-correct it, compute it in MNE first and plot it as a power map.
- **Fixed:** `bp.source.cortex` now ramps alpha from 0 at `fmin` to 1 at `fmid` (and symmetrically for `signed=True`)
  matching MNE's `_linearize_map(..., transparent=True)` so low-threshold edges blend smoothly into grey cortex instead
  of drawing dark opaque borders. Colorbars share the same colormap.
- **Fixed:** `bp.stats.topomap(..., show_waveform=True)` now takes a 2-key dict
  `{"Face": list_a, "Car": list_b}` and puts those names in the legend; a bare tuple keeps `Condition A` / `Condition B`.
- **Fixed:** `bp.stats.heatmap` (and `bp.decoding.confusion`) automatically wraps overflowing space-separated column
  labels onto two lines to avoid horizontal tick overlap.
- **Added:** `bp.source.slice(..., colorbar_label=)`, as the other source maps have it; the default stays `Intensity`.
- **Fixed:** `bp.stats.connectogram` now renders radial node labels at `active.tick_size` (6 pt by default) instead of
  shrinking to 4.6 pt or 3.8 pt on larger graphs.
- **Changed:** Example pages for `decoding`, `stats`, `source`, `erp` and `quickstart` use the ERP CORE N170 window
  (110–150 ms, Kappenman et al. 2021, Table 2) and P2 window (200–280 ms). `bp.datasets.n170_decoding` provides
  200-permutation max-statistic significance masks, and `bp.datasets.n170_source` provides a 7 mm volumetric grid
  interpolated to 2 mm on load along with stored `fsaverage` `aparc` ROI vertex indices.

- **Changed:** Figure signatures and `help()` list the data, statistics, axis and layout arguments only
  (`bp.erp.waveform`: 93 to about 40). Part styling is documented as `parts={"line": {"width": 1.2}}`; flat names such
  as `line_width=` and the other style overrides still work, without a warning, through `**style_kwargs`.
- **New:** Type hints. The package ships `py.typed` and real parameter types, so editors and pyright check `bp.*` calls.
- **Changed:** `dir(bp)` and `dir(bp.<domain>)` list public names only. `STATE_COLOURS`, `match_state_colours`, `TOPO`,
  `bp.erp.joint` and `bp.ica.properties` can still be reached but are no longer listed.
- **Fixed:** `bp.tfr.psd` (and `extract_spectrum` callers including band-power topomaps) now scales MNE `Spectrum` /
  `EpochsSpectrum` values by channel type before plotting or converting to dB (EEG by `1e12` to `µV²/Hz`, MEG/other
  types from `mne.defaults`, rejecting mixed or unsupported channel types). Default y-axis labels are
  `PSD (dB re 1 µV²/Hz)` / `PSD (µV²/Hz)` for MNE EEG spectra, `PSD (dB)` / `PSD` for unlabelled raw arrays (no longer
  assuming `µV²/Hz`), and respect explicit `unit=`.
- **Fixed:** `bp.datasets` falls back from `colin27_1005` to `standard_1005` so all four N170 example loaders work on
  MNE 1.7.0 as well as MNE 1.11+.
- **Fixed:** `bp.microstate.templates_gfp` and `bp.microstate.templates_butterfly_ribbon` now strip `info["bads"]`
  before `number_states` and template back-fitting so bad channels cannot change state numbering or segmentation.
- **Changed:** `mode=` now matches MNE-Python on time-frequency maps (`bp.tfr.tfr`, `bp.tfr.tfr_topomap`): it selects
  the baseline correction mode (`"mean"`, `"ratio"`, `"logratio"` default, `"percent"`, `"zscore"`, `"zlogratio"`),
  replacing `baseline_mode=` (kept as a `FutureWarning` alias). `apply_tfr_baseline` now also supports `"zlogratio"`
  matching `mne.baseline.rescale`. Passing `mode=` on a TFR map without `baseline=` raises `ValueError`; passing
  `mode="logratio"` (or another baseline mode) on a non-TFR figure raises `ValueError`.
- **Changed:** The style mode parameter (`"house"`, `"fidelity"`, `"ppt"`) is now named `style_mode=` across plot
  functions, style helpers (`set_style`, `theme`, `house_context`, `ppt_context`, `resolve_style`,
  `resolve_active_style`), `Display.qa`, and `Display.save`. `Style.mode` is unchanged. Passing old
  `mode="house" | "fidelity" | "ppt"` still works with a `FutureWarning` and identical pixels; passing old and new
  names together raises `TypeError`.
- **Fixed:** `bp.stats.topomap`, `bp.stats.raster`, and `bp.stats.raster_topomap` now drop channels marked bad in
  `info["bads"]` (including their `mask=` rows and condition traces) via `without_bads` before computing color limits
  or drawing; calling with `ch_names=` alone keeps prior behavior.
- **Fixed:** `bp.topo.topomap` now accepts MNE's `(n_channels, n_times)` boolean `mask=` shape for `mne.Evoked`
  inputs, slicing at the nearest sample index (matching `mne/viz/topomap.py:3529-3536`, including when `average=` is
  given). Ambiguous shapes that match both `(n_maps, n_channels)` and `(n_channels, n_times)` raise `ValueError`.
- **Fixed:** Replaced matplotlib 3.10-only `get_figure(root=True)` calls in `_render/_axes.py` and
  `_render/spectral.py` with `root_figure(...)` so `tfr.psd`, `microstate.tanova_gfp_topomap`, and
  `source.envelope_waveform` run on matplotlib 3.8.4. Also stopped `_parts.py` and `_aliases.py` from rewriting
  internal `TypeError` keyword errors into misleading `"<fig> does not take '<key>'"` messages when `<key>` was not
  passed by the user.
- **Improved:** `bp.tfr.psd(..., dB=True)` now hints `use db=` in its `TypeError` message (no alias added).
- **New:** Added `tests/test_mne_parity.py` covering signature/exception parity and ERP CORE numerical parity against
  MNE-Python (`rtol=1e-7`), wired into `.githooks/pre-commit` and the MNE 1.7.0 CI matrix job.

- **Changed:** Unified parameter names across figure families to follow MNE-Python conventions: `mask` (replaces
  `sig_mask` and `significance_mask`), `ci` (replaces semantic `band`, `sem`, `auto_sem`, and `show_ci`; accepts
  `False`/`None`, `True`/float confidence level, `"se"`, or precomputed bounds), `times` (replaces `time` on
  `bp.topo.topomap` and accepts a single float as well as a sequence), `windows` (replaces `window`,
  `highlight_window`, and `window_ms`, always in seconds, accepting one tuple or a list), `ax` (replaces `axes` on
  `topomap` and `microstate.templates`), `size_mm` (replaces `figsize`), `vlim` (replaces `vmax` and `clim`),
  `ch_names` (replaces `channels` on stats figures), `invert_y` (replaces `polarity` on ERP/curve figures; theme
  `polarity` and microstate `polarity="sensitive"/"insensitive"` stay), and `combine` (replaces `reduce` and
  `average_channels`; `combine="gfp"` points to `bp.erp.gfp`). Old parameter names still work with a `FutureWarning`
  and draw identical figures; passing old and new together raises `TypeError`.
- **Changed:** `bp.erp.waveform` (and `waveform_topomap`, `difference`, `erpimage`, `erpimage_waveform`) now requires
  explicit `picks=` on multi-channel MNE EEG data instead of silently averaging all electrodes (unless `by="electrode"`
  or `combine="mean"` is requested).
- **Changed:** `bp.erp.difference` and `bp.erp.gfp` reject volt-scale raw arrays (`max|x| < 1e-3`) when `unit=` is
  omitted, and convert volts to µV when `unit="V"` is given.
- **Changed:** Time-in-seconds figures raise `ValueError` with the converted limits when `xlim=` is clearly given in
  milliseconds (> 20× the data span).
- **Changed:** `Display.save()` now defaults to `bbox_inches=None` so exported files match `size_mm` exactly; pass
  `bbox_inches="tight"` explicitly if tight cropping is wanted. Export QA blocks text or legends clipped outside the
  canvas and states how to fix them.
- **New:** `bp.erp.difference` accepts an `mne.Evoked`, a 2-condition `{name: Evoked}` dict (drawing first minus second
  in the legend), or a grouped table from `bp.difference(...)` (with `hue=`, `split=`, `ci=`), and works in `.panel()`
  and `bp.compose()`.
- **New:** `mask=` accepts MNE permutation cluster outputs `(clusters, p_values)` and
  `(t_obs, clusters, p_values, h0)` directly (both `out_type="mask"` and `out_type="indices"`) with threshold `alpha=`
  (default `0.05`) recorded in the caption.
- **New:** `bp.stats.raster`, `bp.stats.raster_topomap`, and `bp.stats.topomap` accept `info=` without `ch_names=` and
  auto-transpose MNE `(n_times, n_channels)` arrays when `n_times != n_channels`.
- **Improved:** Error messages name the user-called function (never internal helpers like `plot_timecourse` or
  `plot_cluster_summary`), give targeted brainplot equivalents for common MNE keywords (`tmin`, `tmax`, `show`,
  `styles`, `linestyles`, `vlines`, `axes`, `contours`, `show_names`, `figsize`, `ci`, `combine`), reject lists of
  `Evoked` and dict `ylim`/`xlim` clearly, and remove mixed-language strings.
- **New:** `bp.datasets.n170()`, `n170_average()`, `n170_speeds()` and `n170_trials()`: real recordings of the ERP CORE to
  try the figures on.
- **Fixed:** the values of a channel in `info["bads"]` no longer reach a figure. They were drawn by
  `bp.erp.butterfly_topomap` and by `picks="eeg"`, averaged into `bp.tfr.tfr`, and set the colour scale of maps of a
  window, of insets, of microstate templates and of uncertainty maps. As in MNE, a bad channel named in `picks` stays.
- **New:** colour theme `lagoon`: blue and green lines, blue-green-yellow scalp maps. There are eleven themes now.
- The documentation is a page per function and a page per figure. Every call in an example leads to its function, and
  every function lists the examples that use it.
- **New:** what `bp.load` returns goes straight into every figure and into `bp.compose`, alone or as one file per condition,
  whatever the format of each file.
- **Changed:** `bp.plot(bp.load(file))` draws more than eight unnamed channels as a butterfly, not a colour and dash each.
- **Fixed:** butterfly and GFP figures of recordings longer than 2.4 s have time labels that keep apart.
- **New:** `bp.erp.waveform.panel(data, picks="Pz", inset=(0.3, 0.6))` puts the scalp maps of every condition inside the
  frame of the waveform, where the curves leave it empty; a list of windows gives one group each. The curves keep the
  frame: what does not fit beside them is refused.
- **Fixed:** a waveform with `xlim=` beyond its samples now has ticks up to those limits.
- **New:** `bp.read_evokeds(folder, groups=...)` reads everybody's averages into one table; groups are given in the code,
  in the path (`"data/{group}/{subject}-ave.fif"`) or by a file. ERP and scalp-map figures and `bp.compose` take the table
  with the names of its columns: `hue="condition"`, `split="group"`, `condition="Target"`. `bp.difference(t,
  condition=(a, b))` gives the differences within people. Captions give n; who has other channels or samples is named.
- **Changed:** `bp.load` refuses a folder of several people; it read the first one without a word. `subject="sub-1"` no
  longer finds `sub-10`.
- **Fixed:** tables whose subject numbers start again in each `group` took different people for one: error bars, n and
  the lines of `paired` were wrong. `subject=["group", "id"]` names people by several columns.
- Scalp maps take a list of `Evoked` per condition and show the mean. `difference=True` with more than two conditions
  shows each minus the first.
- **New:** `bp.compose([panel, panel], [panel])` puts single figures together, one list per row. Every figure has a
  `.panel(...)` with the arguments it takes alone. Sizes, alignment, the shared scale of the scalp maps, voltage axes, keys,
  bars, axis names and shaded windows follow from the panels. `compose_mosaic` and `bp.mosaic` work as before.
- `bp.topo.topomap(conditions, window=(0.11, 0.15), difference=True)` draws the mean maps of a window and their difference.
- Tick labels stand 2.5 points from the axis in every figure, so neighbours in a combined figure line up.
- Figures are named by what they show: one word is a single figure, a combined figure joins the names of its single
  figures (`bp.erp.combo` is now `bp.erp.waveform_topomap`). Old names still work with a `FutureWarning` that gives the
  new one, except `kind="psd_topomap"`, which raises.
- New entries `bp.erp.difference`, `bp.erp.gfp`, `bp.microstate.tanova` and `bp.behavior.quantiles`; every figure is also a function.
- Single figures share one set of rules: a dashed event line and thin zero line, GFP from 0, colour
  bars 2 mm wide with their real limits on the ends. Power-spectrum bands are thin named rules instead of grey blocks.
- Rows of scalp maps on one scale cover every value on show (98 % of the scalp before, which cut the strongest patches).
- **Changed:** `bp.erp.waveform_topomap`, `bp.tfr.waveform_tfr`, `bp.stats.raster_topomap` and
  `bp.source.envelope_waveform` are laid out by `bp.compose`, and a spectrogram is exactly as wide as the waveform above it.
- `bp.compose` takes `bp.microstate.templates.panel(centers, info)`; the named maps are the key of the states.
- Microstate figures: `templates_gfp` can be saved again (its key was reported missing), conditions keep their names
  without the ribbon, and maps and plots share both edges.
- **New:** `bp.microstate.tanova_gfp_topomap` (map dissimilarity, GFP, and the maps of the windows of interest).
  `bp.microstate.templates({3: k3, 4: k4}, info)` draws a row per number of states, the same map with the same number and
  colour. `templates_butterfly_ribbon` takes templates per condition, such as averages of 1, 2, 4 and 8 trials;
  `layout="stacked"` puts the maps of a row above its GFP.
- `templates_gfp` writes the explained variance in every cell. `reference=` orders and numbers the states like those
  templates, and `correlation=True` writes the correlation with them below each map. `bp.microstate.gfp` takes `gev=`.
- `bp.erp.gfp({name: Evoked})` works; it asked for `times=`.
- The fifth house colour is a little darker (`#9A7FDF`): figures with five states or conditions named in it can be saved.
- `bp.compose` copes with more: values that differ more than tenfold keep their own scale (with a warning), rows without
  a panel that can stretch reach both edges, too many time windows go on in the next row, a long title wraps clear of the
  electrode name, conditions in figures of different kinds have one key, and a figure higher than a page says where to
  split it.
- **Changed:** `bp.topo.topomap(components=...)` and the four-panel ICA sheet are laid out by `bp.compose`; differences
  share the colour scale of the conditions. `bp.erp.erpimage_waveform` shows no error band unless `show_ci=True`. It and
  the ICA sheet make their own figure and no longer take `subfig=`.
- `figsize=` on a combined figure is refused; it had no effect, since the panels set the size.
- Data that cannot be drawn is refused by name: a function, `None`, only NaN, states of the wrong type, NaN electrodes.
- `bp.erp.waveform(by="electrode")` and `bp.tfr.tfr(by="electrode")` fill the head: electrodes stand in level,
  symmetric rows, every row is as tall as its waveforms need at one common scale, and the scale and the key take the
  bottom corners. `title`, `xlim` and `ylim` now reach the panels, and a flat reference electrode can be saved.
- `bp.microstate.templates` gives the same map the same number and colour in every row, also without `reference=`.
- `bp.microstate.tanova_gfp_topomap` with more than two conditions draws one row of maps per window.
- The manual has a page per figure (ERP and microstates so far), drawn by the code on the page.
- Scalp maps of one row stand close together; below plots they are as wide as these, and gaps stay below half a head.
- **Removed:** the old look with axes crossing at zero: `style="legacy"`, `Style.legacy` and `axes_style=`. Every style now
  draws the same way and differs only in values.
- **Removed:** `bp.microstate.templates_ribbon` (`subject_ribbons`). `bp.microstate.ribbon(labels, by="subject")` draws a
  row per subject.
- `bp.compose`: beside a lone waveform scalp maps stand in a block as high as it. `topomap.panel(..., window=[...])` with
  several windows is a table, a row per condition and a column per window.
- **Changed:** `bp.erp.waveform_topomap(..., windows=[...])` draws the maps of every window: a column per window in time
  order, a row per condition, one scale. It used to draw the first window only. `map_placement="inset"` takes one window.
- A window of `bp.topo.topomap(window=)` can have a name, `(0.11, 0.15, "N170")`; it stands above the maps and in the waveform.
- Names of windows that lie close together (P1, N170) move apart instead of overlapping, in every waveform.
- `image_steps=10` draws a scalp map and its colour bar in flat colours with dotted contours, the look before ADR 0002;
  `bp.theme(parts={"image": {"steps": 10}})` does it for a whole paper.
- **Fixed:** figures that could be drawn but not saved. `save()` refused crossed conditions (their lighter tints), five or
  more conditions, most colour themes, `ecdf` with crossed names and `map_placement="inset"`. Pale colours now give a
  warning; `save()` still refuses colours that vanish on the page or that colour-blind readers cannot tell apart.
- **Fixed:** `bp.microstate.share` names its states; it had no key. Panels of `bp.eye.scanpath` for several
  conditions no longer stand upside down, and numbers of close fixations move apart. `bp.stats.null` breaks its axis name and its p value in narrow panels. `bp.stats.connectivity` names fewer nodes
  when they would touch. `save()` no longer refuses slanted names that only their upright boxes make overlap.
- **Fixed:** `polarity="negative_up"` holds with `ylim=`, `split=` and in `bp.compose`; the limits used to turn the axis back.
- **Fixed:** a figure called by its own name (`bp.decoding.decoding`) works as a panel of `compose_mosaic` again.
- **Fixed:** `ecdf`, `histogram` and `qq` colour crossed conditions like every other figure, and the axis of `ecdf` ends at 1.
  Categories with crossed names have a line per factor.
- `bp.erp.erpimage(..., sigma=...)` no longer repeats the first and last trial into a coloured band at each edge.
- The key of a figure with one panel sits in a free corner of that panel (upper right, upper left, lower right, lower
  left, whichever holds no curve, band, name or mark). With no corner free the vertical axis grows by up to 30 %; if that
  is not enough, or with a fixed `ylim`, the key stays outside. The same holds for the waveform of `waveform_topomap`,
  `waveform_tfr` and `envelope_waveform` when it is the only one. `legend="above"` brings the old place back. Figures with
  several panels keep one shared key outside. In combined figures the electrode names stand centred above the waveform. A waveform's axis also leaves room for the names of its windows, and
  `legend_ncol=` no longer changes the order of the names.
- Behaviour figures: every error bar is the 95 % CI (`bar` drew the standard error), `bar` shows the subjects, `box` shows
  values past the whiskers, `violin` shows the quartiles. `paired` is one drawing for any number of conditions, with mean
  and CI unless `ci=False`; `annotate_stats=True` now matches people by the subject column instead of by row.
- Condition maps of `bp.erp.waveform_topomap` never leave an empty cell: 1, 2 (one above the other) or 4 stand beside the waveform, any other
  number below it in full rows with the same left and right edge (`map_placement="below"`). Heads keep their size.
- Every visible part of every single figure (all but `cortex`, `ortho`, `glassbrain` and the maps of `stats` and `ica`) can be styled or left out with
  flat arguments named `part_setting`, such as `band_alpha=0.4` or `line_width=[2, 1]`, and `legend=False`;
  a name without effect raises and suggests the nearest right one. `parts={"band": {"alpha": 0.4}}` says the same and is
  for one panel of a combined figure or a whole paper. One word means one thing (`width`, `size`, `name`); older names
  such as `label_size` keep working. `help()` and the editor list every argument.
  Order: library default, `bp.theme(parts=...)`, style arguments, flat arguments, `parts=`. In a combined figure name the panel
  (`parts={"topomap.2": {...}}`). `d.parts["band"]` gives the drawn objects.
- New `bp.eye`: `scanpath`, `fixations` (viewing-time map), `position`, `saccades` (main sequence), `pupil`, `looks`,
  `dwell` and `regions` (reading measures). Column names of EyeLink, Tobii and SMI reports are recognised.
- Single panels share one size (88 × 60 mm) and put the unit on top of the colour bar. `forest` lists the first effect on
  top and is as high as its rows need; `transitions` and `confusion` are square with the value in each cell; a key wider
  than its panel wraps. `ortho` and `glassbrain` use the house fonts, thin lines and colour bar, and a one-sided colour
  map for values of one sign. Results read `p = .012` and `r = .47`.
- Combined figures take the same flat arguments as single ones and list them in `help()`. A row of maps spreads to the
  width of the panels above or below it (`col_gap_mm`, `gap_mm` set it by hand); units stand above every colour bar;
  `waveform_tfr` and `envelope_waveform` have a key and one time axis; `tfr_topomap` marks its points with a thin ring;
  `topomap_erpimage_psd_variance` is a level 2 x 2; `templates_butterfly_ribbon` puts two conditions side by side.
- `bp.erp.erpimage(..., sort_by="RT")` sorts by a metadata column and says which columns there are if it is missing.
  `panel_label_case="upper"` now reaches combined figures.
- Factorial designs. Name conditions `"Face/Intact"`: the first factor is the colour, the second its lighter tint, a third
  the dash, in every curve figure. `split="Group"` draws a panel per level (`split=("Group", "Image")` rows and columns)
  on one scale with one key, for every figure that fits one panel; `factors=("Object", "Image")` names the factors.
  Figures of one data set (`butterfly`, `tfr`, `heatmap`, `scanpath`, ...) and `topomap` accept `{condition: data}`.
- `within=True` draws within-subject error (Cousineau–Morey) for curves, `points`, `bar`, `interaction` and `paired`; in a
  mixed design name the within factors (`within="Image"`). The caption says which error is shown.
- **Changed:** `points`, `bar`, `interaction` and `paired` average several rows of one subject first. Trials used to count
  as subjects, which made the error bars too short. The caption says when this happened.
- **Changed:** four or more conditions are no longer paired by tint unless their names have crossed factors (or
  `two_factor=True`); four durations looked like two pairs. More curves than colours differ by dash instead of repeating.
- **Fixed:** `qq` draws every group (it drew only the first); panels of `histogram` share their bins; keys have full rows.
- `bp.tfr.psd` and `bp.decoding.decoding` take `{condition: (subjects, samples)}` with `freqs=` or `times=`.
- **Changed:** curves have no error band unless asked for (`band="ci95"`, `band="sem"` or `within=True`), in every curve figure.
  `gfp`, `difference`, `timecourse`, `tanova`, `quantiles`, `looks`, `pupil`, `decoding` and `psd` used to draw the 95 % CI.
- Saved SVG files have named groups (`panel-a`, `letter-a`, `legend-1`, `colorbar-1`, `panel-a-line-Face-1`) and real text, so
  Illustrator, Inkscape and Figma can select each part.
- `polarity="negative_up"` now also turns `difference` and `butterfly`; a paper style had left those positive up.
- `size_mm=` sets the canvas in millimetres and `font_size=` the text size of any figure.
- `Style.save(path)` and `bp.Style.load(path)` keep a look in a versioned JSON file with every value written out.
- Automatic captions say what the error band is, how many subjects, and the range of the colour scale.
- `waveform_topomap` raises on keywords it does not know, and on `figsize`, `axes_style` and `grid` where they had no
  effect; it now uses `colors`. Its electrode names always stand above the plot on the right.
- `bp.look` reads the colours, colour bar, frame, strokes and panel layout of a published figure and draws your data in them.
- `bp.erp.waveform_topomap(..., gif=...)` writes GIFs of scalp maps over time, above a butterfly plot, GFP curves or, with `picks`, the ERP.
- Scalp maps next to waveforms are smaller: 40 % of the plot height instead of 55 %. Electrode markers are solid dots.
- Topomap uncertainty requires at least two subjects per cell. HOPs shows subject-resampled mean maps; omit metric. Only marker_size adds electrode rings.
- Use explicit cross for ERP origin axes. Stacked v4 legends sit above the first panel.
- Reject irregular cluster time grids, non-voltage potential channels, ITC baseline options and incomplete ERP table cells. Provide times_ms for microstate_3in1; disambiguate power and ITC arrays with measure.

## 4.0.0

- **Breaking visual defaults (House Style v4):** Unified `brainplot` in-memory primitives and `brain-plot` spec renderers onto one journal L-shaped axes house style (`0.6 pt` left/bottom outward spines, `0.5 pt` grey `y=0` and dashed `t=0` reference lines, `Time (ms)` / `Amplitude (µV)` labels, translucent `alpha=0.15` time windows, lowercase bold `8 pt` panel letters `a, b, c`).
- Added `style="legacy"` (`bp.set_style("legacy")` / `"style": "legacy"` in spec JSON) to reproduce v3.1.0 visuals pixel-for-pixel.
- Bundled Apache/OFL `Arimo` TTF fonts in `brainplot/fonts/` (`Arial → Helvetica → Arimo → Liberation Sans → DejaVu Sans`) for identical layout on headless/Linux hosts.
- Added `bp.house_context()`, `nature-89/120/183` and `cell-85/114/174` width presets, and physical default panel sizing on `plot_*`.
- Fixed microstate templates (thin neutral frame + state-colored accent bar), reordered microstate colors (`MS_LANCET`, avoiding red+green adjacency for `K <= 4`), stepped orthogonal cluster mask outlines, italic `t`/`F` colorbar labels, and 3-tick short colorbars.
- Reorganized Sphinx HTML/PDF guide to thumbnail -> summary -> signature -> minimal example at true printed widths (`89 mm` / `183 mm`).

## 3.1.0

- Added the composable in-memory EEG API: ERP waveform, single/row topography,
  butterfly, GFP, TFR/ITC and cluster raster. Input time is in seconds; the
  default display is milliseconds. The API does not change the global
  Matplotlib backend or rcParams.
- Added the API reference, seven synthetic examples, an ERP style comparison,
  and reproducible Sphinx HTML and rinohtype PDF builds.
- Included slide sizing, named microstate identities and group labels, paired
  differences, and figure provenance from the previously merged local-feature
  work. The old helper module forwards to the canonical package with a
  deprecation warning. Original spec and CLI calls remain supported.
- Documented the Linux source-render test with Xvfb or VTK/EGL.
