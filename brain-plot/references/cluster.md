# Results of a cluster permutation test (`bp.stats`)

Read after `SKILL.md`. Arguments and defaults: `help(bp.stats.raster)`.

| Figure | Call |
|---|---|
| Channel × time statistic, significant cells outlined | `bp.stats.raster` |
| Maps of the statistic over time, significant electrodes marked | `bp.stats.topomap` |
| Both | `bp.stats.raster_topomap` |
| Several contrasts side by side: rasters over 8 maps each | `bp.stats.raster_topomap({"Met − Lit": result, ...}, times=, info=)` |
| Per significant cluster its map and the waveforms in it | `bp.stats.topomap_waveform(result, conditions={"Face": [...], "Car": [...]})` |
| Waveforms with the significant times | `bp.erp.waveform(..., mask=)` |

Pass the saved result. MNE's `(t_obs, clusters, p_values, h0)` goes into `mask=` as it is, with `alpha=`:

```python
import brainplot as bp
import mne
import numpy as np

table = bp.datasets.n170()
face, car = (list(table.evoked[table.condition == c]) for c in ("Face", "Car"))
info, times = face[0].info, face[0].times

# upstream: the test, times before channels as MNE wants it
diff = np.stack([(f.data - c.data).T for f, c in zip(face, car)])
adjacency, _ = mne.channels.find_ch_adjacency(info, ch_type="eeg")
result = mne.stats.spatio_temporal_cluster_1samp_test(diff, adjacency=adjacency, n_permutations=200, seed=0)

# the figures
bp.stats.raster(result[0], times=times, info=info, mask=result, alpha=0.05)
bp.stats.raster_topomap(result[0], times=times, info=info, mask=result, windows=(0.11, 0.15))
bp.stats.topomap_waveform(result, conditions={"Face": face, "Car": car}, alpha=0.05)   # picks= for own electrodes
```

Two lists of averages instead of a statistic make `bp.stats.raster` compute paired t values with an FDR correction. That is
for a first look. For a paper pass the user's own test (U2).

## BESA Statistics

`python -m brainplot._readers.besa_run convert --results R --summary S --avr-dir A --elp E --cond-a NoGO --cond-b GO --out O`
writes BESA's t values, clusters and p values, unchanged, into a folder. Load the arrays from it:

```text
t = np.load("O/<test>/observed_statistic.npy")                       # times × channels
mask = np.load("O/<test>/significant_cluster_union_mask.npy")
times, channels: O/time_axis.csv, O/channel_order.csv
```

A `p` of 0 there means p < 1 / permutations.

The layouts `columns` and `waves` that the user wants (U18) are not in the library yet. Until then compose them with
`bp.compose` from the panels above.

## Ask

Which contrasts, their titles, which electrodes the waveforms show, and the windows of the maps.

## Look at the picture

1. The outline agrees with the mask; a contrast without a significant cluster says so in the caption.
2. Contrasts that are compared have one scale. t values are signed, F values are not (`statistic="F"`).
3. Significant electrodes are marked, others are not (U14).

## Say in the caption

Test, tail, cluster-forming threshold, number of permutations and p of each cluster, copied from the result. The test
speaks about the cluster as a whole: the outline, the marks and the start and end times are descriptive
(Sassenhagen & Draschkow, 2019).
