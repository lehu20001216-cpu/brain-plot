# Changelog

## Unreleased

Fixed: files and tables that gave a wrong number, or a result for something else than was asked, without a word.

- `bp.amplitude` stops when `picks` such as `"eeg"` are not the same electrodes for everybody, and names who lacks which.
- `bp.amplitude` stops when the window reaches a sample or more past somebody's data, and says where the data end.
- An EEGLAB `.set` epoch with several events at 0 ms is named after all of them (`S255/S  8`), as in MNE, not after the
  first one only. ERPLAB bin labels work as before.
- `bp.average` no longer counts the epochs of `Face/Happy` as `Face` too.
- `bp.average` leaves out and names a shared ERPLAB bin that has no epochs left; it used to stop with an error.
- `bp.load` refuses options that a `.erp` or `.fif` file has no use for, such as `voltage_unit`; they were ignored.
- `bp.load` refuses a `.set` file whose rejection marks are for another number of epochs; the marks were ignored.
- `bp.load` refuses a damaged `.erp` file with a negative number of accepted trials.

Fixed: figures that showed something else than the data, without a word.

- `within=` changes the error band only. It also lowered the curves of `erp.gfp`, weakened the paired test of
  `erp.waveform(stat_test=)` and widened the interval of `erp.difference`.
- `stats.raster` and `stats.raster_topomap` match `ch_names` with `info` by name; another order gave a wrong map and left
  out the wrong channel. `stats.network` does the same for `edge_mask`.
- `stats.raster` and `stats.topomap` leave bad channels out of the FDR or Bonferroni correction, and `raster` does not draw
  them.
- With `split=`, a level of `hue` has one colour in every panel of `ecdf`, `histogram`, `qq`, `quantiles` and `scatter`, and
  of every figure with several measures in `y=[...]`; there the order of `x` and the scale of a measure are the same too.
- `erp.waveform_topomap(map_placement="inset")` draws negative up when the style asks for it.
- `bp.compose` shares a key only between panels with the same line styles, and a colour bar only between panels with the
  same colour map and quantity.
- `erp.waveform_topomap(windows=)` past 10 s is no longer read as milliseconds.
- `topo.topomap` with `uncertainty=`, `error=` or `method=` and values in V or mV has its colour limits in µV, like the map.
- `stats.raster_topomap(xlim=)` with several contrasts crops every raster, not one of them.
- `behavior` figures leave missing values out of a dict of columns, as they do for a DataFrame.
- `stats.null(tail=-1)` shows all values when they are negative and names the cut-off after its own tail (5%, not 95%).
- `tfr.psd(ci=)` in dB: where the interval reaches zero power, the band ends at the lowest value on show, not at -300 dB,
  and the caption says so. The captions of `psd` and `decoding` also name the interval that brainplot computed.

Fixed: figures that stopped with an error.

- Scalp maps leave out eye, muscle and trigger channels, so averages from `.erp` and `-ave.fif` files need no `pick("eeg")`
  first. The cluster figures take a test of the EEG channels of such data. `topomap(picks="eeg")` works.
- `topo.topomap` of a table draws `error=` and `method=` over its people, and `times=[0.13]` is one map per condition.
  What it cannot draw at once now comes with the arguments that work.
- `erp.waveform_topomap(map_placement="inset")` takes `invert_y`, `linewidth`, `palette`, `axes_facecolor`, `accessible`
  and the `parts` of the waveforms, as `"side"` and `"below"` do.
- `bp.load("{subject}_{condition}-ave.fif")` reads files that hold a standard error beside the average.
- `bp.load(folder, quiet=True)` works and prints nothing.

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
