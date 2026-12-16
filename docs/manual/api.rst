API reference
=============

All public symbols exported in ``brainplot.__all__`` are documented below.
Import them directly from ``brainplot`` rather than private rendering modules.
All input times are in seconds; ticks and topomap labels display milliseconds
by default.

Display handle & style isolation
--------------------------------

.. image:: gallery/images/sphx_glr_plot_09_mne_display_api_001.png
   :width: 183mm
   :align: center

.. autoclass:: brainplot.Display
   :members: ax, add_window, caption, save, close

.. autoclass:: brainplot.BrainPlotError

.. autofunction:: brainplot.theme
.. autofunction:: brainplot.house_context
.. autofunction:: brainplot.set_style

Polymorphic top-level entrypoints
---------------------------------

Every top-level modality function supports **dual-mode dispatch**:

* **Direct in-process mode**: Pass an MNE object (``Evoked``, ``Epochs``,
  ``AverageTFR``, ``Spectrum``, ``SourceEstimate``), ``numpy.ndarray``,
  ``pandas.DataFrame``, or condition ``dict`` to render in-process and return
  a :class:`brainplot.Display` handle (no subprocess overhead).
* **Declarative publication mode**: Pass a JSON spec path or spec ``dict`` to
  run the full isolated publication pipeline and return a list of PNG paths.

.. autofunction:: brainplot.erp
.. autofunction:: brainplot.topomap
.. autofunction:: brainplot.microstate
.. autofunction:: brainplot.tfr
.. autofunction:: brainplot.cluster
.. autofunction:: brainplot.psd
.. autofunction:: brainplot.mvpa
.. autofunction:: brainplot.erp_image
.. autofunction:: brainplot.source
.. autofunction:: brainplot.neuro_map
.. autofunction:: brainplot.behavior
.. autofunction:: brainplot.distribution
.. autofunction:: brainplot.stats
.. autofunction:: brainplot.grammar
.. autofunction:: brainplot.conn
.. autofunction:: brainplot.sequence

Axes-level primitives (``ax=``)
-------------------------------

Use ``plot_*`` primitives when composing custom multi-panel Matplotlib figures.
Each accepts ``ax=`` and ``style=`` and never mutates global ``rcParams``.

ERP & scalp topographies
~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_01_erp_waveform_001.png
   :width: 89mm
   :align: center

.. autofunction:: brainplot.plot_erp_waveform

.. image:: gallery/images/sphx_glr_plot_02_topomap_001.png
   :width: 89mm
   :align: center

.. autofunction:: brainplot.plot_topomap

.. image:: gallery/images/sphx_glr_plot_03_topomap_row_001.png
   :width: 183mm
   :align: center

.. autofunction:: brainplot.plot_topomap_row

Microstate butterfly & GFP
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_04_butterfly_001.png
   :width: 89mm
   :align: center

.. autofunction:: brainplot.plot_butterfly

.. image:: gallery/images/sphx_glr_plot_05_gfp_001.png
   :width: 89mm
   :align: center

.. autofunction:: brainplot.plot_gfp

Time-frequency, cluster, PSD & MVPA
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_06_tfr_001.png
   :width: 89mm
   :align: center

.. autofunction:: brainplot.plot_tfr

.. image:: gallery/images/sphx_glr_plot_07_cluster_raster_001.png
   :width: 89mm
   :align: center

.. autofunction:: brainplot.plot_cluster_raster

.. image:: gallery/images/sphx_glr_plot_10_psd_and_mvpa_001.png
   :width: 183mm
   :align: center

.. autofunction:: brainplot.plot_psd
.. autofunction:: brainplot.plot_psd_topomap
.. autofunction:: brainplot.plot_mvpa_timecourse
.. autofunction:: brainplot.plot_mvpa_generalization

ERP image, source & neuroimaging maps
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_11_erp_image_source_neuro_001.png
   :width: 183mm
   :align: center

.. autofunction:: brainplot.plot_erp_image
.. autofunction:: brainplot.plot_source
.. autofunction:: brainplot.plot_neuro_map

Behavior, distribution, stats & grammar
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_12_behavior_stats_grammar_001.png
   :width: 183mm
   :align: center

.. autofunction:: brainplot.plot_behavior
.. autofunction:: brainplot.plot_distribution
.. autofunction:: brainplot.plot_stats
.. autofunction:: brainplot.plot_grammar

Connectivity & state sequences
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_13_conn_and_sequence_001.png
   :width: 183mm
   :align: center

.. autofunction:: brainplot.plot_conn
.. autofunction:: brainplot.plot_sequence

Slide & microstate helpers
--------------------------

These in-memory helpers power microstate slide figures without importing
``pyplot`` or the CLI plotting scripts.

* ``brainplot.STATE_COLOURS``: House-style microstate color sequence (K <= 4 avoids red/green adjacency).
* ``brainplot.TOPO``: Canonical topomap interpolation and contour defaults.

.. autofunction:: brainplot.common_sphere
.. autofunction:: brainplot.segment
.. autofunction:: brainplot.state_colour
.. autofunction:: brainplot.to_info_order
.. autofunction:: brainplot.shared_vmax

Declarative pipeline & inspection utilities
-------------------------------------------

.. autofunction:: brainplot.erp_explore
.. autofunction:: brainplot.erp_windows
.. autofunction:: brainplot.inspect
.. autofunction:: brainplot.compose
.. autofunction:: brainplot.check_env
.. autofunction:: brainplot.scripts_dir
