# Changelog

## 0.1.1

**Code written for 0.1.0 may need a change:** `bp.load` now returns MNE objects.

```python
# 0.1.0
bundle = bp.load("sub-01.set")
bp.erp.waveform(bundle.pick("Face", "Car"), picks="PO8")

# 0.1.1
epochs = bp.load("sub-01.set")
bp.erp.waveform(epochs.average(by_event_type=True), picks="PO8")
```

Reading data

- `bp.load` returns `Raw`, `Epochs` or a list of `Evoked`, whatever the file holds, and never averages. A folder, a pattern
  such as `"{group}/{subject}.set"` or an EEGLAB `.study` gives a table. Statistics, tables and microstate templates still
  come as `AnalysisBundle`; templates in a `.set` need `is_templates=True`.
- `bp.average(table)` averages the epochs of each person by condition. `bp.read_evokeds` still works, with a warning.
- ERPLAB `.erp` files can be read. Bins without trials are left out and named.
- The figures take a list of `Evoked`. Given epochs or continuous data, they say what to do first.

Fixed

- A group of `.set` files could not be read after `pip install brainplot`; pymatreader is not needed any more.
- A continuous `.set` file was drawn as if it were an ERP. If a file with one trial is unclear, `level=` says what it is.
- A `.set` and `.fdt` file that were renamed together can be read, and so can channel names in `.set` files saved as HDF5.

Numbers

- Measurement windows include the nearest sample at both ends, as in MNE, so means, maps and statistics of a window shift
  slightly. The N170 of the example data, Face minus Car from 110 to 150 ms over PO7, PO8, P7 and P8, goes from −2.99 to
  −2.85 µV.
- `bp.amplitude(table, window, picks)` gives the mean in µV for each person and condition.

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
