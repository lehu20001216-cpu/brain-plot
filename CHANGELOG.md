# Changelog

## 0.1.0

First release.

- 69 figures for EEG: ERP waveforms, scalp maps, behaviour, time-frequency, cluster tests, microstates, decoding, sources,
  ICA and eye movements. Waveforms with maps, bars or time-frequency power come as one figure.
- They take MNE objects, tables with a row per person and condition, and files of MNE, EEGLAB, FieldTrip, BESA, Cartool and
  BIDS.
- Designs with two factors, and designs with groups of people, are drawn as such.
- `bp.compose` puts figures together: equal heights, shared scales, letters and one key.
- `save` stops when text overlaps or is cut off. `save("figure.csv")` writes the numbers behind waveforms, maps and bars.
- `bp.datasets`: ERP CORE N170 of 39 people (Kappenman et al., 2021, CC BY 4.0).

The code was public before under the numbers 3.1 to 5.0; those were never released. If you have such a copy, install once
with `--force-reinstall`.
