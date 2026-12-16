# Universal Multi-Software Ingestion Guide

`brainplot.ingest` upgrades `brain-plot` with a **Universal Multi-Software Analysis Output Reader** so researchers who finished analyses in **Cartool**, **FieldTrip**, **EEGLAB**, or **BESA** can inspect, load, and plot real exported analysis files directly—with **lossless pass-through** (`provenance.recomputed = False`) and **strict zero-guess validation**.

## Quickstart

```python
from brainplot.ingest import inspect_path, load_analysis, plot_loaded

# 1. Auto-triage a single file or folder (extension + header/structure sniffing)
report = inspect_path("path/to/export")
print(report.software, report.artifact_type, report.recommended_modules)

# 2. Load into a standardized AnalysisBundle (auto-pairs companions when present)
bundle = load_analysis("path/to/export")

# 3. Plot directly with brainplot's renderers, Slide 14/15 plugins, or PPT sizing
disp = plot_loaded(bundle)
disp.save("figure.png")
```

## Supported Software & Formats

| Software | Formats | Artifact Types | Companion Files |
|---|---|---|---|
| **Cartool** | `.ep`, `.eph`, `.seg`, `.xyz`, `.els` | `waveforms`, `templates`, `segmentation`, `montage` | `.xyz`, `.els`, `.eph` |
| **FieldTrip** | `.mat` (v5 via SciPy; v7.3 HDF5 via `h5py`) | `waveforms` (`timelock`), `epochs`, `tfr` (`freq`), `source`, `stats`, `montage` (`elec`/`grad`) | Separate `elec.mat` |
| **EEGLAB** | `.set` (+ `.fdt`), `.study`, `.daterp`, `.datersp`, `.datspec` | `waveforms`, `epochs`, `tfr` | `.fdt` (float32 Fortran binary), `.daterp`/`.datersp` |
| **BESA** | `.avr`, `.mul`, `.tfc`, `.elp`, `*_Results.dat` / `.bsa` + cluster summary CSV | `waveforms`, `tfr`, `stats`, `montage` | `.elp`, `cluster_summary.csv` |
| **Legacy / Generic** | `.fif`, `.npz`, `.csv`, `.tsv`, `.nii`, `.stc`, BIDS / cluster folders | Delegated lazily to `brainplot._readers.tabular.inspect_path` | — |

## Standardized Internal Container (`AnalysisBundle`)

Every reader normalizes loaded data into an `AnalysisBundle` with canonical axis orientations:
- `waveforms`: `(n_channels, n_times)` in `µV`
- `epochs`: `(n_epochs, n_channels, n_times)` in `µV`
- `tfr`: `(n_channels, n_freqs, n_times)` (or 4-D with leading `n_epochs`)
- `templates`: `(n_states, n_channels)`
- `segmentation`: `(n_timeframes,)` integer labels (with external `gfp`, `dissimilarity`, `correlation`, `gev` preserved in `bundle.aux`)
- `stats`: `(n_channels, n_times)` statistic map (with `sig_mask`, `prob`, `cluster_ids`, `clusters` in `bundle.aux`)
- `source`: `(n_sources, n_times)` or `(n_sources,)` (with `pos`, `inside` in `bundle.aux`)

### Lossless Pass-Through Guarantee
Readers **never** re-filter, re-reference, re-cluster, or recompute externally computed waveforms, microstate templates/segmentations, TFRs, source estimates, or statistical test results (`bundle.provenance.recomputed == False`). Only explicit axis alignment, time-axis alignment (`s → ms`), unit calibration (`V/mV/SB → µV`, `mm/cm → m`), and coordinate-frame calibration are performed—and every single transform is recorded in `bundle.provenance.transforms`.

### Export & Handoff Adapters
`AnalysisBundle` provides clean adapter payloads for downstream modules:
- `bundle.to_erp_payload()` / `bundle.to_mne_evoked()`
- `bundle.to_tfr_payload(channel=...)`
- `bundle.to_microstate_payload()`
- `bundle.to_stats_payload()`
- `bundle.to_source_payload()`
- `bundle.to_slide14_payload()` (`microstate_approach_gfp`) & `bundle.to_slide15_payload()` (`microstate_approach_share`)
- `bundle.to_cartool_backfit_payload()` (handoff external `.eph`/`.ep` templates to `brainplot.microstate.segment()`)

## Strict Zero-Guess Validation

Any structural inconsistency raises `IngestionValidationError(ValueError)` with an actionable message—never silently truncating, zero-padding, dropping channels, or fabricating metadata:
- Channel count or channel name/order disagreements between data and companion files (`.xyz`, `.els`, `.elp`, `elec.mat`).
- Duplicate or empty channel labels.
- Non-monotonic or length-mismatched time axes, or sampling rate (`sfreq`/`DI`) disagreements.
- Missing EEGLAB `.fdt` companion binary or byte size mismatch (`nbchan * pnts * trials * 4`).
- FieldTrip `dimord` dimensionality mismatch.
- Corrupt/truncated ASCII rows or unexpected `NaN`/`Inf` values.
- BESA cluster summary CSV vs `*_Results.dat` p-value, mass, or channel disagreements.
