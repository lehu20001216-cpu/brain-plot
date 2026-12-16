# brain-plot — handoff (2026-10-12)

Start of every new session: read this file, then `docs/review-log.md` (newest entries at the bottom).

## State
Seven plotting modules (`erp_plot.py`, `microstate_plot.py`, `tfr_plot.py`, `cluster_plot.py`, `source_plot.py`, `stats_plot.py`, `conn_plot.py`) plus the universal Figure Contract v2.0 compositor (`brain_plot.py`), shared style/identity (`brain_style.py`), adapters (`brain_adapters.py`), and structured QA (`brain_qa.py`). Repo: `C:\dev\brain-plot` (https://github.com/kyrieove/brain-plot, branch `main`).
- **ERP** (`erp_plot.py`): `combo` (waveforms + maps per component), `topo` (maps only), `erp` (waveforms by channel:
  `roi` mean / `single` incl. `channels: "all"` / `grid`, gray bands only if asked), `explore` (3 × 3 overview +
  topomap table), `windows` (candidate windows, optional helper). The skill only draws — no localizer (user decision
  2026-09-26: windows come from the analysis). Every waveform figure takes `axes: "cross"` (default) or `"box"`.
- **Microstate** (`microstate_plot.py`, plan `docs/plan-microstate.md`, rules MS1–MS10): `figure: "states"` (template
  maps + butterfly or GFP + segmentation ribbon; ≤ 2 conditions stacked with maps left, more need `grid` with maps on
  top; one time-panel type per multi-column grid) and `"by-K"` (template rows across K, identity colours). Reads saved
  templates (npz `centers`, optional `ch_names`), never re-fits.
- Outputs (rules O1–O3): `brain_plot_<data folder name>/` next to the data folder (was `brain-plot/` until
  2026-09-30 — two data sets in one parent overwrote each other) → `ERP/`, `topo/`, `ERP_topo/`, `TFR/`,
  `microstate/`, `specs/`, `.cache/`; names say what the figure is; re-renders get `_vNN+1`, old versions move to `_history/`.

## 2026-12-03: P0 cluster fixes + Universal Figure Contract v2.0
- **P0 fixes in `cluster_plot.py`**:
  - `pairs_of`: rejects duplicate `(participant_id, condition)` entries in `input_manifest.csv` with explicit conflict error (never silently overwrites by row order); `read_single_evoked` matches `condition` comment when a file holds multiple `Evoked` objects.
  - `read_run`: validates consecutive `time_index` / strictly increasing `time_ms`, unique consecutive `channel_index`, finite `observed_statistic`, strict boolean or `{0, 1}` mask (no NaN/`astype(bool)` silent corruption), and optional `cluster_masks.npz` per-cluster masks (`mask_scope` recorded).
- **Universal v2 architecture** (inspired by `nature-figure` contract + structured QA):
  - `brain_style.py`: `brain-paper`, `brain-slide`, `nature`, `neuroimage`, `elife` presets + `IdentityRegistry` (`series_id`, `state_id`, `scale_group`).
  - `brain_qa.py`: `PASS`/`WARN`/`FAIL` checks (`canvas_clip`, `text_overlap`, `physical_png_size`, `svg_editable_text`, `provenance_metadata`) + presentation-only `auto_repair_layout`.
  - `brain_adapters.py`: unified `inspect_path` + tidy CSV/TSV ERP, precomputed `-tfr.h5`/`.npz`, connectivity CSV/NPZ, and stats table loaders.
  - `stats_plot.py` (`paired`, `scatter`, `forest`) & `conn_plot.py` (`matrix`, `circle`).
  - `behavior_plot.py` (`behavior_raincloud`, `behavior_box`, `behavior_bar`, `behavior_line`, `behavior_density`, `behavior_corr`, `behavior_heatmap`) with mandatory trial -> `subject_id` aggregation, overlaid individual points, and non-zero bar baseline guard.
  - `brain_plot.py`: `inspect` / `validate` / `plot` CLI & multi-panel Figure Contract v2.0 compositor.

## 2026-10-12 (latest, read first): cluster layouts `columns` + `waves`; markers `dots` + `stars`
**State**
- Two cluster layouts: `columns` (default, house style) and `waves` (approved). `maps` was removed the same day (user:
  "只保留 columns 和 waves"); `side` was removed earlier. Asking for either stops with "layout must be 'columns' or 'waves'".
- Two topomap markers: `dots` (white, default) and `stars` (pale yellow `#F6E096`). The user calls the stars look
  "mne-besa" (matches the MNE / paper reference); the code key stays `stars`. `besa` boxes are removed: they wrote channel
  names into boxes, but the reference boxes hold 2–4 small red dots, not names. User 2026-10-12: red dots dropped, not needed.
- Tests: `brain-plot/test/test_cluster.py` → OK.
- Latest GN renders at this code (all `layout_issues` empty): `cluster_stat-masked_columns_t01-t03_topo-bins100ms_v10.png` (dots),
  `…_marker-stars_v03.png`, `cluster_waves_t01_v07.png` and `_t03_v07.png` (dots), `cluster_waves_t01_marker-stars_v01.png` and
  `_t03_marker-stars_v01.png`. Earlier versions are in `_history/`.
- Committed locally on `main` (not pushed; the user has not asked for a push).

**Next steps**
1. Nothing pending for the cluster layouts or markers.
2. Decided 2026-10-12 (user): red dots, the `.set` header-stamp case and waves channel changes are all dropped. Waves channels stay the module recommendation.
3. `docs/cluster-marker-compare/compare.html` is stale (it describes the removed `besa` and `maps` versions); `spec_maps_*.json` now stop. Rebuild or delete when the user asks.

**Key files**
- `brain-plot/cluster_plot.py`: `check_spec` (layout and `sig_marker` validation), `SIG_SHAPES` (dots, stars), `SIG_MARKS`,
  `marker_tag`, `draw_map(marker=)`, `plot()` dispatch, `plot_columns`, `plot_waves`, `write_caption`.
- `brain-plot/test/test_cluster.py`: (m) side and maps stop, (o) stars on columns and waves, besa stops.
- `docs/cluster-marker-compare/`: `spec_columns_dots.json`, `spec_columns_stars.json`, `spec_waves_stars.json` (the specs of the
  renders above; the waves dots spec is `docs/cluster-waves-candidates/spec_gn_waves.json`); `spec_maps_*.json` (obsolete),
  `compare_strips.py`, `compare.html` (STALE). The `ref_*.png` files and `all_row.png` / `td_row.png` stay untracked: they are
  unpublished data or third-party figures, and the repo is public.
- GN outputs live in Dropbox, not the repo: `brain_plot_01_cluster_based_permutation_0000_0800ms/cluster/`.
  `…_columns_…_marker-besa_v03.png` is WRONG (names) and obsolete; `…_maps_…` files are obsolete.

**Known pitfalls**
- The pre-commit hook runs the test and failed twice with OpenBLAS "memory allocation" errors (about 0.5 GB free RAM; many
  claude sessions and Dropbox are running). Retry once memory frees. Do NOT use `--no-verify`.
- On this machine use `C:\Users\ASUS\miniconda3\envs\mne\python.exe` for the module and tests; bare `python` is the wrong one.
- mne draws topomap contours at `markeredgewidth / 2`, so every marker keeps `markeredgewidth=0.25`; otherwise the contours change.
- A re-render moves the old version into `_history/` (not deleted).

## 2026-10-12 (late): cluster `side` layout removed; `columns` is the default
- `layout` is now `"columns"` (default) or `"waves"`; `"side"` stops and names the two. `plot_side` deleted.
  Tests: (b) default render = one columns figure; the side-only file-order render (ii) removed; (m) asserts the stop.
  `python test/test_cluster.py` → OK.
- Re-rendered columns at HEAD (GN): `cluster_stat-masked_columns_t01-t03_topo-bins100ms_v09.png` in
  `brain_plot_01_cluster_based_permutation_0000_0800ms/cluster/`, `layout_issues` empty; v08 moved to `_history/`.
  v08 vs v09: captions identical, pixels differ across the whole figure (~2.5 %). The run records show a library
  change, not a design change: matplotlib 3.10.9 → 3.11.2, MNE 1.13.0.dev → 1.14.0.dev, numpy 2.2.6 → 2.5.3.
- Behaviour change: a spec with no `layout` key and more than 3 tests now stops (columns holds at most 3 tests);
  split the tests over figures.

## 2026-10-12: adaptive combo maps + paper / slide canvas standard (committed)
- A classmate's 300 × 150 mm single-panel combo had 19-mm heads at the top and bottom of a 127-mm map column.
  Fix (card `docs/orch/2026-10-12-combo-side-adaptive/`, `3122f83`): side-layout head size follows the panel
  height (≤ 40 mm, map column ≤ 45 % of the usable width), block centred on its panel; test 4b2.
- Canvas standard (user decision): round 1 asks paper or slides, never a journal or width. Paper 180 mm wide
  (88 mm single column for erp/topo only), ≤ 230 mm tall; slides 180 × 100 (half 90 × 100), scaled ×1.8 in
  PowerPoint. `SKILL.md` "Canvas" (all modules) + ERP size table in `references/erp.md`. Every ERP size in the table
  rendered with empty layout_issues in cross and box axes (synthetic data).
- Layout checks in two layers (`d5e99ae`): `layout_issues` = errors; `layout_notes` = advisories (stretched map
  cells, canvas outside the standard) that the agent judges by eye (SKILL.md step 5; house rules are defaults).
- sol whole-repo audit (8 fixes, all tests pass): group_by stops on an unreadable file; BESA checks each condition
  mean; source subjects+exclude; pymatreader declared; TFR and cluster side stop / adapt instead of cutting panels
  at a short height_mm; cluster t maps symmetric (Reds only for F); erp.md "first group black" removed.
  **Open (deferred):** `file_stamp()` only stamps `<name>.fdt`; a .set whose EEG.data names another .fdt keeps a
  stale cache when that file changes (rare; needs reading EEG.data from the .set header).

## 2026-10-12: BESA and EEGLAB input (committed; cards `docs/orch/2026-10-12-besa-to-run/`, `-eeglab-set-input/`)
- `brain-plot/besa_to_run.py convert` turns a BESA Statistics paired-t cluster project (Results.dat + cluster summary csv + .avr +
  channels.elp) into the run folder `cluster_plot.py` reads. GN check: t equals scipy / MNE t to 9e-5; mask agrees with MNE on 99.78 %.
  GN BESA figures: `besa_check/brain_plot_besa_run/cluster/`, specs `docs/besa-candidates/` (waves channels = module recommendation, not yet confirmed).
- Epoched EEGLAB `.set` (+ `.fdt`) is accepted wherever `-epo.fif` is (ERP, TFR, source, microstate captions). Condition = event at latency 0
  (MNE joins multi-event epochs as `a/b` and its `/` matching overlaps conditions). `.set` has no baseline/filter: contract None, caption "not recorded".
  Real fixtures built with MATLAB + EEGLAB 2025.0.0: `brain-plot/test/data/eeglab/` (+ `make_eeglab_fixture.m`, MATLAB-side `counts.csv`).
- Open: BESA p = 0 prints as `p=0` in the cluster caption (cluster_plot.py:413); the EEGLAB sample data has EOG1/EOG2 as `eeg` channels;
  `.set` baseline/filter could be recovered from `EEG.history` (not done); continuous `.set` is refused.

## Next (start here) — 2026-10-11 night: waves v2 approved; the /rv fixes are applied (commit 8fc3ba6)
**Applied (wb card `docs/orch/2026-10-11-cluster-waves-v2-rv/`, review luna PASS, 0 real findings):** uv colour no longer
stops on `layout: "waves"`; `peak_window_ms` must lie inside the result time axis and hold a sample; a repeated channel in
`waves_channels` stops; the caption says "user-given window lo–hi ms" when the spec sets `peak_window_ms`; `waves_parts` and
the legend handles simplified. Each fix has a `(t)` assert in `test/test_cluster.py`. GN re-rendered after the fixes
(2026-10-12): `cluster_waves_t01_v06.png`, `_t03_v06.png` are pixel-identical to v05, captions identical, `layout_issues`
empty. Deferred P3 fixed (2026-10-12): `cluster_waves` reads only the cluster ids in `chans`
(`(t)` assert in `test/test_cluster.py`; `plot_waves` passes every cluster, so figures are unchanged).

State: `layout: "waves"` v2 is the user-approved house style (commits 9c90894, de23bf7, 94b9588; spec `docs/plan-waves-v2.md`,
card `docs/orch/2026-10-11-cluster-waves-v2`, render `cluster_waves_t01_v05.png`, GN spec `docs/cluster-waves-candidates/spec_gn_waves.json`).
columns v08 is also approved. Both figure types are in `brain-plot/references/cluster.md`.
Pitfalls: this session's Bash had a stale PATH (bare `python` = LibreOffice): put `C:\Users\ASUS\miniconda3\envs\mne` first (also for `git commit`: the
pre-commit hook runs `python`). `run-card --commit` refuses when a read-only path changed: commit by hand. The runner's P1 on `reply.md` is a false
positive. The Bash heredoc with an apostrophe in a long card failed to parse once: write cards with the Write tool.
Already committed today: survey-besa.md (27 rows), survey-mne.md (20 rows), `check_survey.py <file> <min rows>`,
v5 card (0e33ec5), short output names (baa4153). Before/after + principle pages: `docs/cluster-before-after/`
(`compare.html`, `cluster-principle.html`; GN has 24 clusters found, 5 significant — only significant ones are drawn).
Known pitfalls: (a) `TaskStop` on a run-card does NOT kill the wb child — orphans kept writing and overwrote
`survey-*.md` (restored; copies in the old scratchpad); check for stray `codebuddy` processes after a stop.
(b) Windows MAX_PATH: Dropbox output paths are ~230 chars before the file name; keep names short.
(c) `docs/tfce-mne-vs-standard.html`, `AGENTS.md*`, `docs/cluster-layout-compare*.html` are not mine — leave uncommitted.
(d) `--commit` refuses when a read-only path changed (my own `check_survey.py` edit) — commit by hand then.

## Previous: 2026-10-11 evening, cluster module
**cluster_plot.py has two layouts; the user prefers `"layout": "columns"`.**
- Committed today: columns layout (`docs/orch/2026-10-11-cluster-columns`, Fix 1 spacing, Fix 2 MNE grouping),
  `-columns-v2` (equal sub-panels sized by the largest group), `-columns-v3` (topomap row labels without "(N = …)",
  wrapped at ": " and 12 chars; left margin 30 → 20 mm, maps 15.3 → 16.5 mm on GN).
- L/M/R raster groups now follow MNE `make_1020_channel_selections(midline="12z")` (names ending 1/2/z = Midline;
  user's reference figure has three equal LH/MH/RH regions; GN = 21/22/21). Applies to `side` too.
- Latest GN render: `gn_manuscript/03-ERP_topomap/03_cluster_inference/brain_plot_01_cluster_based_permutation_0000_0800ms/cluster/cluster_stat-masked_columns_t01-t03_topo-bins100ms_v06.png` (tests 01 + 03) — user-approved house style (8 maps × 100 ms, centred labels; recorded in references/cluster.md round 2).
- New `layout: "waves"` (card `docs/orch/2026-10-11-cluster-waves`, committed): per test one figure, per significant
  cluster a µV topomap (window mean, cluster channels white) + NoGO/GO waveforms over the cluster channels with 95% CI
  (t, df = n − 1), window shaded gray, negative up *(historical 2026-10-11 setting; current default is `positive_up`)*; legend under the figure. GN: `cluster_waves_t01_v02.png`, `_t03_v02.png`.
- (Old note, superseded: waves was approved 2026-10-12.) Waves figure was paused 2026-10-11. When resumed — open question: GN test 01 cluster 5 (63 ch × 52–800 ms) draws a flat line (average reference → mean over ~all
  channels ≈ 0). Options: keep, drop that row (caption note), or plot its peak channel instead.
- Acceptance check for every cluster card: Oz 702–800 ms, GN test 01 µV difference = 7.765 µV (plain numpy; script
  pattern: manifest → per-subject NoGO − GO at Oz, mean of 701.5–800.5 ms).
- Runner pitfalls seen today: always end the run-card Bash command with `# agent-live/codex-<name>.jsonl` or the
  token-weather progress bar does not show; max 2 fixes per card (`--fix 3` refused) → new `<task>-vN/` card; card lint
  needs the "Reuse existing functions" line in Don't. wb never runs the Check, and Luna flags `reply.md` (runner file).
  A pre-commit hook is enabled (`.githooks/pre-commit`, `core.hooksPath`): runs the module test for staged `*_plot.py` and blocks control characters in staged `*.md`.
- Not done: reader for the TFCE npz (`10-ERP_stats`), cluster-channel waveforms, README image.

## Earlier next steps (2026-10-01)
**2026-10-01 end of day — all 20 astra findings fixed and pushed** (5 cards + zcode fixes, `docs/orch/2026-10-01-*`).
Open: zcode A2 only — run eval cases 9–12 in fresh sessions and log them in `brain-plot/evals/results.md` (~1 h,
user answers the interviews). Real-data figures were deliberately not re-rendered (user, 2026-10-01): the next
source render recomputes all 59 subjects once (~20 min); TFR/source window figures get new names with ranges.
Reviews done today: codex (cards 1–5; 4–5 after its quota returned, Fix 2 on card 5), open-code-review (1 low, fixed), zcode/yao Review Studio
(WARN, A1/A3 fixed).

**2026-10-01 — fix the astra review, with orchestrate v2.** Independent review by astra:
`research/astra-review-brainplot.md` (20 findings). Real data is 500 Hz → finding 1 does not change the
existing source figures; finding 2 (stale TFR/source cache) may — clear `.cache` and re-render to check.
Planned cards, in order: (1) source: findings 1, 3, 6, 8, 9 — **done** (`docs/orch/2026-10-01-source-fixes/`, real-data windows figure re-rendered as v03, nearly unchanged); (2) shared input fingerprint for caches: 2, 16 — **done** (`docs/orch/2026-10-01-cache-fingerprint/`; next source render recomputes all 59 subjects once and gets new names with window ranges);
(3) TFR: 4, 5, 7, 10, 11 — **done**; (4) display 12, 14, 15 — **done**; (5) provenance/docs 13, 17, 18, 19, 20 (small parts) — **done**. All 20 findings handled (cards in `docs/orch/2026-10-01-*`; cards 4–5 reviewed by Claude, Codex quota was out). Real-data figures not re-rendered after cards 2–5: the next source render recomputes all subjects once; TFR/microstate maps can get slightly wider colour limits. Workflow = `orchestrate` skill v2 (`/orch`): Claude reads the code and writes a
detailed step-by-step card in `docs/orch/<date>-<name>/card.md`, agy executes, codex reviews once (ask the
user which model; default gpt-6.1-sol), Claude accepts and commits (no push). Cards must be detailed —
goal-only cards cost ~20 M agy tokens each (measured).

**`source` module (2026-10-01): merged into `main` and pushed (user).** Claude planned and reviewed; agy implemented
(plans `docs/AGY_PLAN_source-*.md`), codex did literature, the independent check and plans 2c + 3 after agy's quota
ran out (`docs/PLAYBOOK-source.md` is superseded). Reasons for every change: `docs/review-log.md`, last entry.
Figures (59 subjects, sub27 excluded): `…brain_plot_preprocessed_epochs_verb\source\source-windows_dSPM_P200-N400_lock-verbonset_v02.png`
(main; P200 152–272, N400 402–528 ms from the localizer, `specs\source_localizer_output.txt`) and
`source-timeline_dSPM_lock-verbonset_v06.png` (one colour scale per column); specs `specs\source_*.json`.
User decisions: P200 kept although weak (+0.5 µV); no late window (`specs\sn_check.txt`: centro-parietal negativity
400–2000 ms, continuous with the N400 — not an SN or LPC); per-column scales in the timeline; 16-mm brains, 8-pt text.
**Open (small):** (1) neighbouring colour bars' end ticks sit ~1 mm apart ("2.40 2.46") — consider fewer ticks or
wider block gaps; (2) the user's reference
figure stacks L above R per condition — offered as an alternative layout, not requested.

**Markers (user, final, 2026-09-30 22:30; matches the recording S15 0 / S1 +350 / S7 +2900 ms):** S15–20 = **verb
onset**, S1–6 = onset of the 2500-ms blank after the verb, S7–12 = sound prompt. Conditions per block: Hmet, Hlit,
Hrep, Lmet, Llit, Lrep (H/L = `SND` high/low in the xlsx, not the WM group). Checked trial by trial on raw sub10 and
against sub1 metadata. Anything below that says "subject noun" means the verb.

**Current data and figures**
- Verb-locked epochs (−1…2 s, AutoReject, pyprep; 60 subjects): `derivatives\preprocessed_epochs_verb\` (script
  `_code\preprocess_verb.py`). Old empty folder `preprocessed_epochs_subject\` left in place.
- Figures: `derivatives\brain_plot_preprocessed_epochs_verb\` — 13 specs in `specs\` (`subj_*.json`, index
  `subj_INDEX.md`), 16 figures, all `_run.json` clean, names `_lock-verbonset`. Superseded figures (wrong labels,
  650–850 ms window) in `_superseded_2026-09-30\`.
- ERP specs: N1 O1/Oz/O2 120–200 ms, N400 Pz/CPz 300–500 ms (both after the verb), `query: "acc == 1"`, sub27
  excluded (acc = 3 on every trial), group_by WM, xlim −200…1000 ms.
- ERP defaults *(historical 2026-09-30 note; superseded — current `brainplot` default is `polarity: "positive_up"`, with `polarity: "negative_up"` opt-in)*: cross axes, side maps; optional `axes: "box"` (`_box`), `grid` (inset).

**Waiting on the user**
1. TFR windows — placeholders theta 4–8 Hz × 300–500 ms, alpha 8–13 / beta 13–30 Hz × 500–1000 ms; ROIs Fz, Cz and
   P3, Pz, P4, O1, Oz, O2.
2. TFR baseline −750…−550 ms — lies in the fixation period, before the subject noun (≈ −500 ms). Keep or move?
3. sub27 acc coding (all 3s in the xlsx).
4. Condition labels "Metaphor (high)" → say "high SND"?
5. Legacy `derivatives\brain-plot\` holds only the sound-prompt (S7–12, `preprocessed_epochs`) outputs — rename to
   `brain_plot_preprocessed_epochs`?

**Working style (user):** Claude plans and reviews; agy does the work via the agy CLI (`/agycli`); codex does
literature. Verify agy's work on the real files, never from its report.

- 2026-09-30 afternoon (branch `tfr`; merged into `main` and pushed 2026-09-30 night, user: "时频可以保存推送了"): **time-frequency module**.
  Plan agreed with the user via /grilling. Roles: Claude plans + reviews, codex (gpt-6-luna, max) = literature,
  agy = implementation. Done:
  1. Survey `research/tfr/survey.md` (12 papers, all DOIs checked on Crossref, 3 figures opened and checked; the other
     rows are text-only hints). Chosen layout: ROI TF maps in a condition grid per group + optional band × window
     topomap rows, one colour bar at the right; dB (logratio), baseline −500…−200 ms (literature default).
  2. New **subject-locked** epochs (S15–20 = subject noun onset; −1…2 s, 0.1–45 Hz, AutoReject local after ICA, else =
     `scripts/preprocess_eeg.py`) in `D:\…\metaphor production\derivatives\preprocessed_epochs_subject\` (script
     `_code\preprocess_subject.py`, resumable; first built as "…_verb" on a wrong marker label, renamed). First pass
     lost 8 subjects to out-of-memory (AutoReject `n_jobs=-1` = 16 workers on 15 GB); `n_jobs` set to 2; a background
     chain (`chain.sh` in the session scratchpad) reruns the failures, then re-renders both TFR specs with all subjects.
     Done: all 60 subjects (second pass 0 failures). TFR figures re-rendered with all subjects: power v06, ITC v04
     (HWM 29, LWM 30); sub27 excluded in both specs (acc is 3 on every trial in the xlsx → no `acc == 1` trials).
  3. `brain-plot/tfr_plot.py` + `test/test_tfr.py` + `references/tfr.md` + spec/rules/SKILL entries (commits `f824a9d`,
     `f689321`); suites erp/layout/tfr OK. Real data specs `…\brain-plot\specs\tfr_subject_power.json`, `tfr_subject_itc.json`
     (ROI Fz, Cz — FCz is not in the data; query `acc == 1`; theta 4–8 Hz 200–500 ms window as a demo).
  Markers (user, final): **S15–20 = subject noun**, **S1–6 = verb** (+350 ms after the subject in the recording),
  **S7–12 = sound prompt** (+2900 ms). The design figure (fixation 500 → subject 300 → blank 200 → verb 300 → blank
  2500 → sound 3000 → blank 500) does not match the recorded intervals (trial period ≈ 5.1 s, not 7.3 s); the markers
  rule. The phase-locked event at ≈ −400 ms is the fixation cross (500 ms before the subject); baseline
  **−750…−550 ms** = before the fixation (inter-trial blank; −750 = edge-zone limit of the −1…2 s epochs) → power
  v08 / ITC v05 from `tfr_subject_*`. Checked in the data: visual N1/P2 at ≈ −400 ms and again after 0 ms.
  **For the user:** the existing ERP analysis (`derivatives/preprocessed_epochs`, N400 figures) is locked to S7–12 =
  the sound prompt, and `derivatives/3lock_clean` calls S15–20 "verb" — both need checking against this map.
  **Open for the user:** (a) ROI / windows of the demo figures are placeholders (user checks at home). (b) sub27: `acc`
  is 3 on every trial in `epoch_10800_60_final.xlsx` — user thinks the acc coding is wrong; excluded in the TFR specs
  until fixed. (c) Do NOT merge `tfr` into `main` or push until the user says so (2026-09-30).
  Cost note: agy used 1.2 M (preprocessing), 4.6 M + 7.1 M (TFR module + 2 fixes, mostly waiting on tests) tokens;
  codex 0.76 M (first run failed on image downloads — give codex text-only tasks).
- 2026-09-30 (local, all on `main`, pushed; last commit `501553f`; three suites OK on Windows):
  1. Fast-forwarded local `main` to `origin/main` (inset layout from the cloud); the old uncommitted local
     `erp_plot.py` change (explore topo-table tweaks) merged cleanly — the 2026-09-29 "commit before pulling" note is done.
  2. **Inset combo revised with the user** on the metaphor N400 figure A (v02–v17; v17 accepted, "先这样"): no gray
     band (name in the title `N400 · Pz, CPz`), no window text, one colour bar at the figure's right edge, maps at the
     lower right as large as fits (≤ 27 % of the panel width; the y-range grows down ≤ 2×; planner tries sizes largest
     first), square panels, map labels 5 pt. Rules L12/L13 rewritten. Commit `6ec961c`.
  3. **ERP line colours = Lancet** (ggsci, in order, any line count; rule T3), same family as microstate.
  4. **`axes: "box"`** (left + bottom axes, outward ticks, `Time (ms)` / `Amplitude (µV)`, 0-µV line, dotted 0-ms
     line) for every ERP waveform figure: combo side/inset, erp roi/single/grid, explore (grid: titles on the outer
     panels only). Implemented by agy from Claude's PLAN (~20 min, 2.26 M tokens, mostly waiting for tests); two
     defects found in review and fixed (missing 0 tick; legend over outside tick labels → `obstacles_of` uses tight
     boxes). User: "还不错 先这样". Commits `b1d9add`, `501553f`.
  Real-data specs added in `…\derivatives\brain-plot\specs\`: `n400_inset_2x3.json` (inset, cross) and `*_box.json`
  (inset v19, side combo v09, ERP grid 3×3 v01). Open: inset figure B (panels = groups, six lines) still stops, not
  re-tried; README figures not redrawn with the new colours / inset / box. Nothing pending; next = the user's pick.
- 2026-09-29 end of day (cloud; merged to `main`): **ERP combo, maps inside the waveforms** (`map_placement: "inset"`
  + `grid`, rules L12/L13, `docs/review-log.md` last entries). Built with the user over five rounds on synthetic
  figures; layout rules: maps of a panel in one row (never two stacked), colour bar 0.9 mm right of or under the maps,
  nothing over the gray band / curves / axes / texts, spacing between panels tightens when the block does not fit,
  `inset_audit` in `_run.json`, independent geometry test; suites OK in DejaVu and in Liberation Sans (Arial metrics).
  Lesson (user): new layout behaviour goes into rules and self-checks, not one complaint at a time.
  Real-data run (local agent, Antigravity, worktree of the branch at `4811d80`, metaphor N400, `n400_spec.json` as base;
  RESULT.md in `C:\dev\brain-plot-inset-results\`): 3 suites OK on Windows. **Figure A** (2 × 3 design: `overlay:
  "groups"`, `grid` Hmet Hlit Hrep / Lmet Llit Lrep, no colors/linestyles): drawn, 180 × 120 mm, two maps side by side
  (7.0 mm) with the colour bar under them, tier 0, audit 30 parts / 0 clashes, layout_issues empty; the agent judged it
  clean — **the user looked at it and found problems (not yet listed)**. **Figure B** (accepted N400 layout, panels = 2
  groups, six lines each, `colors`/`linestyles` kept): the script stops ("no free place for 6 maps in one row … panels
  tried 74 × 51, 79 × 54 mm"): map labels like "Repetition (high)" are ~18 mm wide, three columns need panels ≳ 90 mm.
  Idea, not done: wrap long map labels at the space (two lines, column ~10 mm) so B fits. Other open points: README
  figures not redrawn; side layout untouched.
- 2026-09-29 (cloud, branch `claude/loving-johnson-7x5qrn`): full draw + QA run with the split skill on the synthetic
  demo (microstate K4): PNG and `qa` steps exercised, both files read fine. It showed the butterfly "GFP" label sitting
  on a boundary line; a placement fix and its code-review follow-ups were written, then the user dropped the label
  altogether ("GFP 这个不要了"): butterfly panels carry no "GFP" text (MS7c), the caption facts say "thick line = GFP",
  the placement code and its tests are deleted (details and what is superseded: `docs/review-log.md`, last two
  entries). Three suites OK in the cloud. Open: README image `docs/images/example-microstate-butterfly.png` (real
  metaphor data) still shows the old "GFP" labels — re-render locally. Next: the user is studying how to extend
  brain-plot; nothing is pending from the cloud side (new modules stay paused, see below).
- 2026-09-27 (cloud, branch `claude/brave-cannon-ci83tc`): new modules (PSD, TFR, cluster/raster, MVPA) paused by
  the user; round-2 questions stay unanswered in `docs/plan-modules.md` (agy's literature survey failed a spot-check:
  don't cite its cluster counts). Rules split done: lean `SKILL.md`, agent-facing `references/erp.md` and
  `references/microstate.md`, full table moved to `docs/rules.md` (developer reference). Verified locally
  (Antigravity): three suites OK on Windows, dry-run interviews for eval cases 9/10 pass; local `main` = `daf4662`,
  pushed. Not yet exercised on real data: a full run (draw + QA) with the split skill — optional next step.
- 2026-09-26 (cloud, late): independent audit fixed — layout self-check (`layout_issues`), min panel height and y-tick
  spacing, µV headroom, grid band/title, polarity-insensitive identity, subset file names (LOADER_VERSION 4: the
  first run per dataset re-reads the files), microstate default heights, cache pruning, `check_env.py`, new
  `test/test_layout.py` (table at the end of the review log). test_layout's range-omission case made
  font-independent after it failed under Arial (8bcbf7e). Verified locally by the user: three suites OK on Windows
  (mnedev, Arial), metaphor N400 and GN K5 re-rendered and checked.
State at end of 2026-09-26: local `main` = GitHub `main` = cloud branch `claude/bold-gates-u9nx46` = `8bcbf7e` (plus this
handoff). Three suites OK on Windows (matplotlib 3.10, Arial) and in the cloud (matplotlib 3.10/3.11, DejaVu Sans).
Tests whose outcome depends on text width must hold in both fonts (Arial on Windows, DejaVu in the cloud).

Done today (details in `docs/review-log.md`, newest at the bottom):
- Palette: Lancet kept; T7 warns on normal vision only, compares colour + line style, strict JSON (no Infinity).
- Captions: `## Whole figure` + `## Panels` by drawn letters (S9); every caption-only field optional.
- Loader: flat-channel stop with `flat_channels` (S10); BIDS subject IDs; `inspect` covers every input layout.
- Interview: always ask `claim` / `key_comparison` (they decide type, components, overlay, line pairing); never ask
  time-locking, reference, display range (whole epoch), polarity or colours. Reviewer-risk QA dropped (user: writing
  concerns, not figure concerns); QA 6 = baseline visibility + dominated map scale.
- Microstate: GFP label clear of traces (MS7c; the label itself was dropped 2026-09-29); hatching opt-in; unique condition labels; one boundary definition
  (half-way between samples) for ribbon, dotted lines, spans and caption; template md5 + channel-order note; MS4 text
  matches the code (checked on 9 real specs).
- Sharing: README (en + zh-CN) with the user's metaphor figures, `examples/` synthetic install check,
  `requirements.txt`, spec-relative paths. Repo stays public; classmates get the GitHub link. `CLAUDE.md` stays as is
  (user decision).
- Latest accepted renders: metaphor N400 v04, GN K5 v07 (boundaries 1 ms earlier than v06, numbering unchanged).

Nothing is waiting on the user. Optional:
1. `hatch: true`: ribbon S# labels are hard to read over the hatching.
2. GN templates `centers_k05.npz` have no `ch_names` → warning on every run; re-export them with `ch_names` upstream.
3. Run `brain-plot/evals/cases.md` in fresh sessions (manual); optional round 7 review.
4. External audit (`docs/`, commit c6eee87): items not taken are listed in the review log (user decisions / out of
   scope) — don't redo them.
5. Local commits show author `xburner23412`, not `kyrieove` — check `git config user.name/user.email` if unintended.

## Use
- Any session: `/brain-plot <data_dir>` (skill linked at `~/.claude/skills/brain-plot` → `C:\dev\brain-plot\brain-plot`).
- Python: `C:\Users\ASUS\miniconda3\envs\mne\python.exe` (conda env `mne`, Python 3.12, MNE dev main, since 2026-10-11;
  replaces `mnedev` (Python 3.10), which cannot install MNE ≥ 1.13 / the TFCE fix). pyvistaqt pinned 0.12.0: 0.13.1
  renders black 3D screenshots after the first Brain (test_source hemisphere check).
- Tests: `python brain-plot/test/test_erp_plot.py` and `python brain-plot/test/test_microstate.py` → both `OK`.
- Commit + push after every tested change set (user rule); commit messages end with the Co-Authored-By line.
- `CLAUDE.md` (binding): all user-facing text in Chinese (files for agents stay English); every new figure goes to the
  right-side pane via `mcp__plot-preview__show_plots` (no chat image, no file card); paths as a footnote.
- Cloud sessions work on a fresh clone (branch `claude/bold-gates-u9nx46`); the user merges it locally and runs
  anything that needs the real data, pasting results back. After local commits, the local agent fast-forwards the cloud
  branch itself (`git push origin main:claude/bold-gates-u9nx46`, only if it is an ancestor of main) — don't ask the
  user to do it.

## Key files
| File | What |
|---|---|
| `brain-plot/SKILL.md` | lean router + common workflow (inspect → interview → confirm → draw → QA) |
| `brain-plot/references/erp.md`, `microstate.md` | agent-facing module files: what to ask / never ask, stops, QA lists |
| `docs/rules.md` | the only rule list: S, L, K, E, T, O, MS (U = user rule, binding); developer reference, not read by the agent (split 2026-09-27) |
| `brain-plot/references/spec.md` | spec keys for plot / explore / microstate |
| `brain-plot/erp_plot.py`, `brain-plot/microstate_plot.py` | all computing and drawing |
| `docs/plan-2026-09-26.md`, `docs/plan-microstate.md` | agreed plans (the first one revised: no localizer) |
| `docs/review-log.md`, `docs/astra-review-*.md` | every change with its reason; external reviews |

## Example data and outputs
| Data | Outputs |
|---|---|
| Metaphor ERP `D:\1-python_datasets\metaphor production\derivatives\preprocessed_epochs` (60 subj, 6 conditions, WM groups) | `…\derivatives\brain-plot\` (N400 + P200/N300/LPC combo, erp ROI/grid, explore, microstate test); specs in `specs\` |
| Metaphor microstate test (10 random subj, v10 method, K 3–8) | `…\derivatives\microstate_test_n10\` (templates, GA, REPORT, specs incl. `states_k5_grid*.json`) |
| GN Go/NoGo `C:\Users\ASUS\Dropbox\metaphor_production\gn_manuscript\01-evokeds_grand_averages\evokeds_single_subject` (130 subj, v10 templates) | `…\01-evokeds_grand_averages\brain-plot\microstate\` (K5 states, GFP slide, by-K 3–9); specs in its `specs\`. Note: its `.cache` (77 MB) syncs to Dropbox |
| Resting test `D:\1-python_datasets\77_microstate\a_clean_2s` (pycrostates K = 4, 10 subj) | `…\77_microstate\pycrostates_k4_n10\`, figure `…\77_microstate\brain-plot\microstate\topo-by-K_K4_v02` |

## User decisions to respect (don't redo)
- ERP inset layout (2026-09-29): several combos in ONE figure in a grid (never a figure per panel, never only stacked
  1–2 panels); colour bar belongs to each map block, 0.9 mm wide; nothing of a map block may overlap the gray band,
  curves, axes or texts — enforced by the planner and a self-check, stop instead of shipping an overlap (L13); two maps are
  never stacked; a block that does not fit → tighter spacing between panels first (user: "自适应调整子图之间的间距").
- Paper figures: condition names only in titles/legends, never N (L10, MS7d). No electrode marks on maps (L11).
  PNG + SVG only (T5). Fixed canvas from the spec (T6).
- ERP: no localizer; `windows`/`explore` stay optional. Explore: one 3 × 3 page, legend under the grid.
  Topo-only: block layout, 4-mm colour bar.
- Microstate: no "GFP" text label on butterfly panels (user, 2026-09-29; the caption names the thick line); never stack more than 2 conditions (use `grid`); butterfly and GFP not both in a multi-column grid;
  panel width:height 1.8–3.5; no low-GFP hatching unless the spec says `hatch: true` (user saw K5 v06 without it and
  approved); resting-state figures beyond the template row are not wanted for now.
- Interview: always ask `claim` and `key_comparison` (they decide type, components, overlay, line pairing); never ask
  `time_locked_to`, `reference` (read from scripts, else omit), the display range (whole epoch), statistics, the
  figure's role, the journal (ask width), where a window comes from, or style (polarity, colours: house defaults unless
  the user asks). Everything that only feeds the caption is optional
  in the spec; unknown → leave it out, never "to be confirmed".
- The skill only draws: it does not judge the analysis (window choice, statistics, K choice). A script stop is only
  for things that change or break the drawing (data contract, layout, spec syntax).
- Figure QA stays about the figure: no reviewer-risk / manuscript-level checks (window justification, claim vs
  statistics, K choice) — user, 2026-09-26.
- Rejected earlier: explore paging, right-hand legend column, topo "grid"/compact layouts, 8-mm colour bar, 89-mm
  waveform-only figure.

## Open
- Metaphor: `n400_spec.json` has no `time_locked_to`/`claim` any more (deleted 2026-09-26). Supplementary
  P200/N300/LPC reuse Pz, CPz. Repetition maps show red extremes at the left temporal edge (FT9/T7) — possibly a
  noisy channel; reported once, not acted on.
- Not supported (script stops): difference waves, lateralised components, CSD/source (TF: branch `tfr`), significance marks,
  > 7 overlaid lines.
- Codex's abandoned localizer lives in branch `codex/step3-localize-erp` (703f52a) and `git stash@{0}`; not merged.

## Known pitfalls
- Cloud can mimic the Windows font: Liberation Sans has Arial's metrics. Run every suite twice before pushing a layout
  change, once as is (DejaVu) and once through a wrapper that sets `erp_plot.STYLE["font.sans-serif"] = ["Liberation Sans"]`
  before `runpy`-ing the test file (2026-09-29: the "3 panels in a row need tighter spacing" assertion held only in DejaVu;
  it now scans widths, because where the switch happens depends on the font).
- Heredoc Python in Git Bash eats backslashes (`\n`, `\1`, `\b`): write patch scripts to a file, and
  still use the Edit tool for any replacement whose text contains a backslash (a script file mangled one on 2026-09-26).
- `codex exec` needs `--skip-git-repo-check` outside git repos; it failed with 401 / timeouts on 2026-09-26.
  agy (`C:/Users/ASUS/AppData/Local/agy/bin/agy.exe`, see the agy-delegate skill) worked for data tasks.
- Local work goes to Antigravity, not a local Claude session (user, 2026-09-27): the cloud session writes a
  self-contained prompt, the user runs it in Antigravity and pastes the result back. Claude quota is shared across
  sessions; a local Claude session doing a 308,887-file snapshot plus two progress monitors used it up in minutes.
  In prompts: no full-tree snapshots or monitors, read-only on data folders, write results to a named file.
- `gh repo create --public` is blocked by the auto-mode classifier: the user runs outward-facing commands.
- Cloud container (Linux, matplotlib 3.11): `inside_canvas` fails with `FigureCanvasBase ... get_renderer`; use
  `matplotlib<3.11` + `MPLBACKEND=Agg`. Even then the ERP 2 × 2 grid (`test_erp_plot.py:181`) puts its "ms" label
  ~10 px past the right edge without Arial (also on unchanged code); on the Windows env both suites pass.
- Never fill `reference` / `time_locked_to` from memory: read the preprocessing script (metaphor: linked mastoids
  TP9/TP10, `scripts/preprocess_eeg.py:382`).
