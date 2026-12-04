API reference
=============

These are the public, in-memory EEG plotters. Import them from ``brainplot``,
not from its private rendering modules. All input times are in seconds; ticks
and topomap labels display milliseconds by default. Pass ``style="legacy"`` (or
call ``bp.set_style("legacy")``) to reproduce the v3.1.0 appearance.

``plot_erp_waveform``
---------------------

.. image:: gallery/images/sphx_glr_plot_01_erp_waveform_001.png
   :width: 89mm
   :align: center

Draw one or more condition-averaged ERP waveforms with optional error bands and
translucent time windows in the v4 journal L-shaped house style.

.. autofunction:: brainplot.plot_erp_waveform

.. code-block:: python

   with bp.house_context():
       ax = bp.plot_erp_waveform({"Go": go_evs, "Odd": odd_evs}, picks=["Cz", "Pz"], band="ci95")

``plot_topomap``
----------------

.. image:: gallery/images/sphx_glr_plot_02_topomap_001.png
   :width: 89mm
   :align: center

Draw one scalp voltage topography at a specified time or time-window average.

.. autofunction:: brainplot.plot_topomap

.. code-block:: python

   with bp.house_context():
       ax = bp.plot_topomap(evoked, time=0.41, average=0.06)

``plot_topomap_row``
--------------------

.. image:: gallery/images/sphx_glr_plot_03_topomap_row_001.png
   :width: 183mm
   :align: center

Draw a row of scalp topographies sharing one symmetric color scale and a
three-tick colorbar.

.. autofunction:: brainplot.plot_topomap_row

.. code-block:: python

   with bp.house_context():
       fig = bp.plot_topomap_row(evoked, times=[0.11, 0.24, 0.41], average=0.04)

``plot_butterfly``
------------------

.. image:: gallery/images/sphx_glr_plot_04_butterfly_001.png
   :width: 89mm
   :align: center

Draw overlaid EEG channel traces with an optional GFP curve labeled in place.

.. autofunction:: brainplot.plot_butterfly

.. code-block:: python

   with bp.house_context():
       ax = bp.plot_butterfly(evoked, show_gfp=True)

``plot_gfp``
------------

.. image:: gallery/images/sphx_glr_plot_05_gfp_001.png
   :width: 89mm
   :align: center

Draw global field power (GFP), optionally shaded by microstate segmentation.

.. autofunction:: brainplot.plot_gfp

.. code-block:: python

   with bp.house_context():
       ax = bp.plot_gfp(evoked, labels=state_labels)

``plot_tfr``
------------

.. image:: gallery/images/sphx_glr_plot_06_tfr_001.png
   :width: 89mm
   :align: center

Draw precomputed time-frequency power or inter-trial coherence (ITC).

.. autofunction:: brainplot.plot_tfr

.. code-block:: python

   with bp.house_context():
       ax = bp.plot_tfr(power, times=times, freqs=freqs, unit="dB")

``plot_cluster_raster``
-----------------------

.. image:: gallery/images/sphx_glr_plot_07_cluster_raster_001.png
   :width: 89mm
   :align: center

Draw a channel-by-time cluster statistic raster with stepped orthogonal outlines
around significant cells.

.. autofunction:: brainplot.plot_cluster_raster

.. code-block:: python

   with bp.house_context():
       ax = bp.plot_cluster_raster(t_vals, times=times, channels=ch_names, sig_mask=sig_mask)

``house_context`` and style presets
-----------------------------------

.. autofunction:: brainplot.house_context
.. autofunction:: brainplot.set_style
.. autofunction:: brainplot.theme
