# Saved cluster results

Choose `bp.stats.raster` for a channel-by-time statistic, `bp.stats.topomap` for maps and
`bp.stats.raster_topomap` for both. For columns pass a mapping of contrast names to results to
`bp.stats.raster_topomap`. For waves use `bp.stats.topomap_waveform` with the MNE test result and
corresponding condition averages. A union mask alone loses individual cluster identities and p values.

For BESA Statistics consult `python -m brainplot._readers.besa_run convert --help`.
Convert the exported millisecond time axis to seconds for plotting. Match the statistic and mask to the saved time and channel order. Check that the supplied
contrast direction, tail, threshold and permutation count match the analysis. Never substitute a
new paired test for a saved result. Describe the cluster as a whole, without claiming pointwise inference.
