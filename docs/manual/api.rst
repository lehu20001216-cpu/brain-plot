API reference
=============

These are the public, in-memory EEG plotters. Import them from ``brainplot``,
not from its private rendering modules. All input times are in seconds. Time-series ticks and topomap titles display
milliseconds by default. Use ``time_unit="s"`` on the five time-series
plotters to display seconds without rescaling input data.

ERP waveform
------------

.. autofunction:: brainplot.plot_erp_waveform

:doc:`Runnable example <gallery/plot_01_erp_waveform>`

Sensor topographies
-------------------

.. autofunction:: brainplot.plot_topomap

:doc:`Runnable example <gallery/plot_02_topomap>`

.. autofunction:: brainplot.plot_topomap_row

:doc:`Runnable example <gallery/plot_03_topomap_row>`

EEG channel traces and GFP
--------------------------

.. autofunction:: brainplot.plot_butterfly

:doc:`Runnable example <gallery/plot_04_butterfly>`

.. autofunction:: brainplot.plot_gfp

:doc:`Runnable example <gallery/plot_05_gfp>`

Time-frequency and cluster results
----------------------------------

.. autofunction:: brainplot.plot_tfr

:doc:`Runnable example <gallery/plot_06_tfr>`

.. autofunction:: brainplot.plot_cluster_raster

:doc:`Runnable example <gallery/plot_07_cluster_raster>`

House-style comparison
----------------------

:doc:`The side-by-side ERP example <gallery/plot_08_compare_spec>` compares the
spec output and the in-memory rendering on the same synthetic subjects.
The spec controls its manuscript layout; the lower-level function controls
only its panel.
