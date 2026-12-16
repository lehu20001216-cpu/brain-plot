# Real Open-Source EEG Data Fixture

## Provenance & License

`eegbci_real_fixture.npz` is a compact, CI-safe offline subset derived directly
from the open-source **PhysioNet EEG Motor Movement/Imagery Dataset (EEGBCI v1.0.0)**:

- **Source**: https://physionet.org/content/eegmmidb/1.0.0/ (downloaded via `mne.datasets.eegbci`)
- **Primary Citation**: Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R. (2004).
  *BCI2000: A General-Purpose Brain-Computer Interface (BCI) System.* IEEE Transactions on Biomedical Engineering, 51(6), 1034–1043.
- **PhysioNet Citation**: Goldberger, A., Amaral, L., Glass, L., Hausdorff, J., Ivanov, P. C., Mark, R., ... & Stanley, H. E. (2000).
  *PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals.* Circulation, 101(23), e215–e220.
- **License**: [Open Data Commons Attribution License v1.0 (ODC-By 1.0)](https://opendatacommons.org/licenses/by/1-0/)

## Included Real EEG Paradigms

Derived from 64-channel (10–10 system, 160 Hz) recordings of subjects `S001`–`S004`:

1. **Resting-state Eyes Open (`R01`) vs. Eyes Closed (`R02`)**: Welch PSD (1–40 Hz), occipital alpha-band (8–12.5 Hz) topography, and k=4 polarity-invariant k-means microstate templates + GFP/butterfly segments.
2. **Motor Imagery (`R04`, `R08`, `R12` — Left Fist `T1`, Right Fist `T2`, Rest `T0`)**: Cue-evoked ERP waveforms, scalp topomap rows, single-trial ERP image, Morlet time-frequency mu/beta ERD/ERS and ITC, 5-fold cross-validated time-resolved decoding and temporal generalization matrices, channel × time paired t-statistics, across-subject uncertainty topomaps, alpha-envelope ROI functional connectivity, and cortical ROI time-courses.

## Security & Regeneration

- Loaded exclusively via `np.load(..., allow_pickle=False)` (plain numeric and Unicode arrays only).
- To regenerate from PhysioNet via MNE:

```bash
python examples/build_real_eeg_fixture.py
```
