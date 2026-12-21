# Credits & Attributions

## Software & Rendering Engine

- **brain-plot v5.0** — MIT License (`https://github.com/lehu20001216-cpu/brain-plot`)
- **cinematic-skill** — Skia continuous-board documentary/launch film engine by Moh4696 (`https://github.com/Moh4696/cinematic-skill`), patched locally via `cinematic_cjk_patch.diff` for Simplified Chinese typography, punctuation-aware subtitle wrapping, and absolute path handling.
- **MNE-Python**, **Nilearn**, **NiBabel**, **Matplotlib**, **NumPy**, **SciPy**, **Pillow**, **skia-python**, **FFmpeg**.

## Real Public Neuroscience Datasets

1. **PhysioNet EEG Motor Movement/Imagery Dataset (EEGBCI v1.0.0)**
   - Source: Schalk et al. (2004), PhysioNet (`https://physionet.org/content/eegmmidb/1.0.0/`), packaged as the deterministic offline fixture `examples/data/eegbci_real_fixture.npz` (`examples/real_eeg_data.py`).
   - License: **ODC-By 1.0** (Open Data Commons Attribution License v1.0).
   - Used in figures: `P01` (180 mm paper ERP), `P02` (16:9 dark PPT ERP), `P03` (64-ch ERP joint butterfly + topomaps), `P04` (8-IC Infomax ICA components), and `P07` (4-panel `bp.mosaic` Figure 1).

2. **Nilearn Sample Motor Activation NIfTI Image (NeuroVault)**
   - Source: `nilearn.datasets.load_sample_motor_activation_image()` (NeuroVault image 10426).
   - Used in figures: `P05` (`bp.source.plot(kind='ortho')`) and `P06` (`bp.source.plot(kind='glass_brain')`).

## Fonts

- **Noto Sans CJK SC** & **Noto Serif CJK SC**
  - Copyright © Google / Adobe.
  - License: **SIL Open Font License 1.1 (OFL-1.1)**.

## Voiceover & Sound Design

- **Chinese Voiceover**: Synthesized reproducibly via `edge-tts` using Microsoft Neural voice `zh-CN-YunxiNeural` (`rate="+8%"`, `pitch="-1Hz"`) from `script.json`.
- **Procedural Sound Effects**: Synthesized locally in Python by `cinematic-skill/scripts/build_sfx.py` from `sfx_cues.json` and mastered with narration to **-15 LUFS** (-1.5 dBTP) via FFmpeg `loudnorm`.
