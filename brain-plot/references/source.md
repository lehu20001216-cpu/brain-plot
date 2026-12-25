# Sources (`bp.source`)

Read after `SKILL.md`. Arguments and defaults: `help(bp.source.cortex)`.

| Figure | Call | Needs |
|---|---|---|
| Cortex | `bp.source.cortex` | `brainplot[source]` and fsaverage (`mne.datasets.fetch_fsaverage()`) |
| Time course, mean with range or one curve per region | `bp.source.envelope`, `bp.source.traces` | |
| Above a waveform | `bp.source.envelope_waveform` | |
| Slices of a volume | `bp.source.ortho`, `bp.source.slice`, `bp.source.glassbrain` | `brainplot[neuro]` |

brainplot draws a finished `SourceEstimate` or NIfTI image; MNE computes it.

```python
import brainplot as bp

sources = bp.datasets.n170_source()
bp.source.cortex(sources["surface"], windows=(0.11, 0.15), colorbar_label="dSPM")
bp.source.envelope(sources["surface"])
```

## Ask

Conditions, time windows, and whether the sign matters: `signed=True` for differences and t values; without it negative
values are not drawn. Several windows or conditions on one scale need the same `vlim=(fmin, fmax)`.

## Look at the picture

1. The left hemisphere is on the left. Below the threshold the cortex is grey.
2. The threshold is a percentile of the shown values (`threshold_pct`), not a test. The caption must say so.
3. No picture is blank; text is not small; brains have gaps (U19).

## Say in the methods

Method (dSPM, sLORETA, eLORETA), anatomy (a template or the person's own), orientation, regularisation, noise covariance and
its time range, and how people were averaged. dSPM grows with the number of trials, so conditions with different numbers
are not comparable in strength. Scalp maps are not sources.
