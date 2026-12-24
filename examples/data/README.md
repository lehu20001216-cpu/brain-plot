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

## ERP CORE

These three files are in `brainplot/_data/`; `bp.datasets` reads them.

`erpcore.npz` holds the averages of 40 participants (28 channels, 256 Hz) for four ERP CORE components
(N170, P3, N400, ERN), plus decoding, power and cluster permutation tests computed from the N170 recordings.
N170 has 39: participant 16 kept only two face trials.
`erpcore_participants.tsv` is the `participants.tsv` of the project's BIDS files (https://osf.io/9f5w7/), unchanged.

Averages are participant × condition × channel × time, in units of 0.01 µV; `<component>_t` is time in seconds, `names`
the channels. Conditions: N170 faces, cars, scrambled faces, scrambled cars; P3 rare, frequent; N400 unrelated, related;
ERN error, correct.

`erpcore_trials.npz`, also from N170: the 73 kept face trials of participant 4 with a correct response (`trials`,
`response` in seconds), and the average of 39 participants for faces in six steps of response time (`steps`,
`step_response`: mean response time of each step). Rebuild with `python examples/build_erpcore_trials.py DIR`.

- **Source**: https://osf.io/thsqg/
- **Citation**: Kappenman, E. S., Farrens, J. L., Zhang, W., Stewart, A. X., & Luck, S. J. (2021).
  *ERP CORE: An open resource for human event-related potential research.* NeuroImage, 225, 117465.
- **License**: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: averages stored as 0.01 µV integers;
  participant 3 has no published N170 average, so it was averaged from the published epochs with the same 20 Hz low-pass.
- **Rebuild**: `python examples/build_erpcore_fixture.py DIR`, with the source files in `DIR`.
