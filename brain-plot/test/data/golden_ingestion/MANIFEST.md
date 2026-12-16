# Golden Ingestion Fixtures Manifest

This manifest documents the **exact provenance** of every external-ecosystem golden fixture used by `brain-plot/test/test_universal_ingestion.py` and the real-data gallery examples.

We strictly distinguish between:
1. **Native Desktop-Software Verified** — byte-authentic files exported directly by commercial/desktop MATLAB/EEGLAB/Cartool/BESA software.
2. **Real-EEG-Backed Standards-Compliant Fixtures** — files whose numerical EEG waveforms, topographies, and time-frequency arrays come from **real human EEG recordings** (PhysioNet EEGBCI v1.0.0, Schalk et al. 2004, ODC-By 1.0, loaded from `examples/data/eegbci_real_fixture.npz`), serialized to each ecosystem's published file format specification via Python/SciPy/h5py/MNE (`build_golden_fixtures.py`). **These are NOT claimed to be exported by commercial desktop GUIs.**

---

## 1. Native Desktop-Software Verified Fixtures

| Ecosystem | Path | Format | Provenance / Exporter | Status |
|---|---|---|---|---|
| **EEGLAB** | `brain-plot/test/data/eeglab/G1/sub01.set` | Embedded `.set` | Exported via MATLAB + EEGLAB 2025.0.0 (`make_eeglab_fixture.m`) | **Native desktop export verified** |
| **EEGLAB** | `brain-plot/test/data/eeglab/G1/sub02.set` + `sub02.fdt` | Split `.set` + float32 `.fdt` | Exported via MATLAB + EEGLAB 2025.0.0 (`make_eeglab_fixture.m`) | **Native desktop export verified** |
| **EEGLAB** | `brain-plot/test/data/eeglab/G2/sub03.set`, `sub04.set` | Embedded `.set` | Exported via MATLAB + EEGLAB 2025.0.0 (`make_eeglab_fixture.m`) | **Native desktop export verified** |

---

## 2. Real-EEG-Backed Standards-Compliant Fixtures (`golden_ingestion/`)

All files below are deterministically generated from real 64-channel human EEG data (`examples/data/eegbci_real_fixture.npz`, 4 subjects, 16 standard 10-20 channels, 160 Hz, PhysioNet EEGBCI v1.0.0) by `build_golden_fixtures.py`:

| Ecosystem | Path | Format | Underlying Signal | Serializer |
|---|---|---|---|---|
| **Cartool** | `cartool/eegbci_16ch.xyz` | Cartool `.xyz` (mm head coords) | Standard 10-20 16-ch coordinates | Python text writer |
| **Cartool** | `cartool/eegbci_erp.ep` | Cartool `.ep` (plain ASCII, time × chan) | Real EEGBCI left-hand MI grand-avg ERP (16 ch × 161 samples) | Python text writer |
| **Cartool** | `cartool/eegbci_erp.eph` | Cartool `.eph` (headered ASCII, `sfreq=160`) | Real EEGBCI left-hand MI grand-avg ERP | Python text writer |
| **Cartool** | `cartool/eegbci_erp.sef` | Cartool `.sef` (binary `SE01` float32) | Real EEGBCI left-hand MI grand-avg ERP | Python `struct` binary writer |
| **Cartool** | `cartool/eegbci_templates.eph` | Cartool `.eph` (`sfreq=0` microstate templates) | Real EEGBCI 4 microstate templates (4 × 16 ch) | Python text writer |
| **FieldTrip** | `fieldtrip/eegbci_timelock_v5.mat` | MATLAB v5 `ft_timelockanalysis` + `elec` | Real EEGBCI ERP (`chan_time`) + 16-ch `elec` | `scipy.io.savemat` |
| **FieldTrip** | `fieldtrip/eegbci_timelock_v73.mat` | MATLAB v7.3 HDF5 `ft_timelockanalysis` + `elec` | Real EEGBCI ERP (`chan_time`, `#refs#` char labels) | `h5py` HDF5 writer |
| **FieldTrip** | `fieldtrip/eegbci_freq_v5.mat` | MATLAB v5 `ft_freqanalysis` (`powspctrm`) | Real EEGBCI TFR power (5 ch × 20 freq × 193 time) | `scipy.io.savemat` |
| **BESA** | `besa/eegbci_16ch.elp` | BESA `.elp` (Cartesian mm) | Standard 10-20 16-ch coordinates | Python text writer |
| **BESA** | `besa/eegbci_erp.avr` | BESA `.avr` (headered chan × time) | Real EEGBCI ERP (`TSB=-200`, `DI=6.25`) | Python text writer |
| **BESA** | `besa/eegbci_erp.mul` | BESA `.mul` (multiplexed time × chan) | Real EEGBCI ERP (`BeginSweep=-200`, `SamplingInterval=6.25`) | Python text writer |

---

## 3. Pending Native Desktop Software Export Checklist

The following formats are currently covered by **real-EEG-backed Python/SciPy/h5py fixtures** and still await byte-level verification samples exported directly from their native desktop GUIs (when licensed desktop installations are available):

- [ ] **Cartool GUI (Windows)**: native `.eph`, `.sef`, `.seg`, and `.xyz`/`.els` exported directly from Cartool.
- [ ] **FieldTrip (MATLAB)**: native `ft_timelockanalysis` and `ft_freqanalysis` saved with `save(..., '-v7')` and `save(..., '-v7.3')` from MATLAB.
- [ ] **BESA Research / BESA Statistics (Windows)**: native `.avr`, `.mul`, `.tfc`, `.elp`, and `Paired_Results.dat` exported directly from BESA desktop software.
- [ ] **EEGLAB STUDY (MATLAB)**: native `.study` + `.daterp`/`.datersp`/`.datspec` exported from EEGLAB STUDY GUI (epoched `.set`/`.fdt` is already natively verified in Section 1).
