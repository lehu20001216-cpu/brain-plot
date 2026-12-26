# Universal Multi-Software Ingestion Guide

`bp.load(path)` is the single entry point for reading recordings and analysis exports from **MNE**, **EEGLAB / ERPLAB**, **FieldTrip**, **BESA**, **Cartool**, and **BIDS-EEG**—with **zero silent averaging** and **strict zero-guess validation**.

## Quickstart

```python
import brainplot as bp

# 1. Auto-triage a single file or folder (extension + header/structure sniffing)
report = bp.inspect("path/to/export")
print(report["software"], report["artifact_type"], report["recommended_modules"])

# 2. Load recordings as native MNE objects (or a pandas table for folders / patterns / .study)
epochs = bp.load("sub-01.set")                           # mne.Epochs
evokeds = epochs.average(by_event_type=True)             # list[mne.Evoked]
bp.erp.waveform(evokeds, picks=["PO7", "PO8"])

# Multiple people: folder, pattern, or EEGLAB .study
people = bp.load("data/{subject}.set", exclude=["16"])   # DataFrame with `epochs` column
averages = bp.average(people)                            # DataFrame with `evoked` column
bp.erp.waveform(averages, picks=["PO7", "PO8"], hue="condition", ci=0.95)
```

## Return Types of `bp.load`

`bp.load(path)` returns objects by **what the file holds**, never by guessing from the extension:

- **Continuous recording** -> `mne.io.BaseRaw` (lazy `preload=False` for MNE/BrainVision/EDF/BDF).
- **Epoched recording** -> `mne.BaseEpochs` (for EEGLAB `.set`, marked epochs are left out by default; `keep_marked=True` keeps them; renamed `.set`/`.fdt` pairs open automatically with size validation).
- **Averages** -> `list[mne.Evoked]` (always a list, even for one condition; for ERPLAB `.erp`, 0-trial bins are left out and printed, and difference bins keep their `bindescr` name and stored `nave`).
- **TFR / Spectrum / ICA / SourceEstimate** -> native MNE objects (`AverageTFR`, `Spectrum`, `ICA`, `SourceEstimate`) where supported directly.
- **Software-specific outputs** (microstate templates and segmentations, statistics, tables, FieldTrip sources, NIfTI volumes) -> `AnalysisBundle`. For a single-trial `.set` holding MICROSTATELAB templates, pass `is_templates=True` to get the `AnalysisBundle` with `.templates` and `.info`.
- **Ambiguous single-trial `.set`** (e.g., starting at 0 ms and `<= 10 s`) -> raises an error asking for `level="raw" | "epochs" | "evoked"` (or `is_templates=True` when microstate templates are present).
- **Multiple people** (folder, `"{group}/{subject}.set"` pattern, BIDS directory, or EEGLAB `.study`) -> `pandas.DataFrame` with column `raw`, `epochs`, or `evoked`. Group loading is tested on real multi-subject datasets for EEGLAB `.set`, ERPLAB `.erp`, EEGLAB `.study`, and MNE `-epo.fif` / `-ave.fif` (plus synthetic BIDS and raw `.fif` folders); group folders for FieldTrip, BESA, and Cartool are not yet verified on real multi-subject exports.

## Supported Software & Formats

| Software | Formats | Native MNE / Bundle Output | Companion Files |
|---|---|---|---|
| **MNE** | `-raw.fif`, `-epo.fif`, `-ave.fif`, `-tfr.h5`, `-psd.h5`, `-ica.fif`, `.stc`, `.vhdr`, `.edf`, `.bdf`, `.nii.gz` | `Raw`, `Epochs`, `list[Evoked]`, `AverageTFR`, `Spectrum`, `ICA`, `SourceEstimate`, `AnalysisBundle` (NIfTI) | `.eeg`, `.vmrk` |
| **EEGLAB / ERPLAB** | `.set` (+ `.fdt`, v5 & v7.3 HDF5), `.erp`, `.study`, `.daterp`, `.datersp`, `.datspec` | `Raw`, `Epochs`, `list[Evoked]`, `DataFrame` (`.study`), `AnalysisBundle` (templates via `is_templates=True`, `.dat*`) | `.fdt` (same-stem fallback if renamed) |
| **FieldTrip** | `.mat` (v5 via SciPy; v7.3 HDF5 via `h5py`) | `Raw`, `Epochs`, `list[Evoked]`, `AverageTFR`, `Spectrum`, `AnalysisBundle` (`source`, `stats`, `elec`) | Separate `elec.mat` |
| **BESA** | `.avr`, `.mul`, `.tfc`, `.elp`, `*_Results.dat` / `.bsa` + cluster summary CSV | `list[Evoked]`, `AnalysisBundle` (`tfr`, `stats`, `montage`) | `.elp`, `cluster_summary.csv` |
| **Cartool** | `.ep`, `.eph`, `.seg`, `.xyz`, `.els`, `.sef` | `Raw` / `list[Evoked]`, `AnalysisBundle` (`templates`, `segmentation`, `montage`) | `.xyz`, `.els`, `.eph` |
| **Tables / NPZ** | `.csv`, `.tsv`, `.xlsx` | `AnalysisBundle` | — |

## Standardized Internal Container (`AnalysisBundle`)

Internal readers (`brainplot.ingest.load_analysis`) normalize software exports into an `AnalysisBundle` with canonical axis orientations (`µV`, `ms`, `m`) before `bp.load` hands off native MNE objects where applicable:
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
- `bundle.to_slide14_payload()` (`templates_gfp`) & `bundle.to_slide15_payload()` (`templates_ribbon_share`)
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
