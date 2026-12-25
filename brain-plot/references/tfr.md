# Time–frequency and spectra (`bp.tfr`)

Read after `SKILL.md`. Arguments and defaults: `help(bp.tfr.tfr)`.

| Figure | Call |
|---|---|
| Power or inter-trial coherence | `bp.tfr.tfr` |
| With scalp maps at chosen times and frequencies | `bp.tfr.tfr_topomap` |
| Waveform above power | `bp.tfr.waveform_tfr` |
| Power spectrum | `bp.tfr.psd` |

brainplot draws a finished `AverageTFR`, `EpochsTFR`, `Spectrum` or array. MNE does the transform:

```python
import brainplot as bp
import numpy as np

trials, _ = bp.datasets.n170_trials()
freqs = np.arange(4, 21, 1.0)
power, itc = trials.compute_tfr("morlet", freqs=freqs, n_cycles=freqs / 2, return_itc=True, average=True)

bp.tfr.tfr(power, picks=["PO7", "PO8"], combine="mean", baseline=(-0.2, 0.0), mode="percent")
bp.tfr.tfr(itc, picks=["PO7", "PO8"], combine="mean", measure="itc")
bp.tfr.tfr_topomap(power, baseline=(-0.2, 0.0), mode="logratio", timefreqs=[(0.13, 6), (0.25, 8)])
```

`mode="logratio"` is MNE's log10 of the ratio, and the colour bar says so. It is not dB: for dB multiply by 10 before
drawing and pass `unit="dB"`.

## Ask

1. Electrodes; power or coherence; which conditions. Each group gets its own figure (U19).
2. The baseline. It must lie before the first stimulus of the trial, and a fixation cross counts. Ask for the timeline of
   the trial when it is not written down. Coherence takes no baseline.
3. Times and frequencies of the maps, from the hypothesis. Do not read them off the grand average and then test them.

## Look at the picture

1. **Edges.** brainplot cannot check them: MNE does not store the length of the wavelets with the power. A Morlet wavelet reaches 5 σ to each side, σ = n_cycles / (2π·f):
   about 400 ms at 3 Hz with 1.5 cycles. Baseline and shown times must keep that distance from the ends of the epoch.
2. A vertical stripe in the baseline means that a stimulus fell into it; the whole map is then shifted.
3. Coherence rises when there are fewer trials. Compare conditions only with similar numbers of trials.
4. Panels that are compared have one scale.
