# Time–frequency and spectra

Use `bp.tfr.tfr` for power or ITC, `bp.tfr.tfr_topomap` for time–frequency maps with scalp fields,
`bp.tfr.waveform_tfr` for a waveform above power, `bp.tfr.psd` for spectra and `bp.topo.topomap`
for band scalp maps. Supply the saved transform. See `help(bp.tfr.tfr)` for baseline handling and units.

Check the trial timeline and wavelet duration against the requested baseline and display interval.
A stripe alone cannot establish stimulus contamination. Check trial counts before interpreting ITC
differences. Verify that a log ratio has actually been converted before describing it as dB.
