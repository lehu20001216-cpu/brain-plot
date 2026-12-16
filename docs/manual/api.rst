API reference
=============

``brainplot`` exposes a layered, domain-organized public API in
``brainplot.__all__``: eight domain namespaces, five shared top-level verbs,
and display/styling/export helpers. All input times are in seconds; tick and
topomap labels display milliseconds by default.

Polymorphic entrypoint & shared verbs
-------------------------------------

.. image:: gallery/images/sphx_glr_plot_09_mne_display_api_001.png
   :width: 183mm
   :align: center

.. autofunction:: brainplot.plot
.. autofunction:: brainplot.explore
.. autofunction:: brainplot.find_windows
.. autofunction:: brainplot.inspect
.. autofunction:: brainplot.compose

Display handle, styling & export
--------------------------------

.. image:: gallery/images/sphx_glr_plot_08_compare_spec_001.png
   :width: 183mm
   :align: center

.. autoclass:: brainplot.Display
   :members: ax, add_window, caption, save, close

.. autoclass:: brainplot.BrainPlotError

.. autofunction:: brainplot.theme
.. autofunction:: brainplot.house_context
.. autofunction:: brainplot.set_style
.. autofunction:: brainplot.panel_label
.. autodata:: brainplot.SELECTABLE_STYLE_PRESETS
.. autodata:: brainplot.VISUAL_TONES
.. autofunction:: brainplot.export_figure
.. autofunction:: brainplot.check_env
.. autofunction:: brainplot.scripts_dir

Domain namespaces
-----------------

``bp.erp`` — ERP waveforms & single-trial images
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_01_erp_waveform_001.png
   :width: 89mm
   :align: center

.. autofunction:: brainplot.erp.plot
.. autofunction:: brainplot.erp.waveform
.. autofunction:: brainplot.erp.image
.. autofunction:: brainplot.erp.explore
.. autofunction:: brainplot.erp.find_windows
.. autofunction:: brainplot.erp.inspect

``bp.topo`` — Scalp topographies & uncertainty encodings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_02_topomap_001.png
   :width: 130mm
   :align: center

.. image:: gallery/images/sphx_glr_plot_03_topomap_row_001.png
   :width: 183mm
   :align: center

.. autofunction:: brainplot.topo.plot
.. autofunction:: brainplot.topo.common_sphere
.. autofunction:: brainplot.topo.shared_vmax
.. autofunction:: brainplot.topo.to_info_order

``bp.tfr`` — Time-frequency power, ITC & PSD spectra
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_06_tfr_001.png
   :width: 89mm
   :align: center

.. autofunction:: brainplot.tfr.plot
.. autofunction:: brainplot.tfr.power
.. autofunction:: brainplot.tfr.itc
.. autofunction:: brainplot.tfr.psd
.. autofunction:: brainplot.tfr.cluster

``bp.microstate`` — GFP, butterfly, templates & state sequences
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_04_butterfly_001.png
   :width: 89mm
   :align: center

.. image:: gallery/images/sphx_glr_plot_05_gfp_001.png
   :width: 89mm
   :align: center

.. autofunction:: brainplot.microstate.plot
.. autofunction:: brainplot.microstate.segment
.. autofunction:: brainplot.microstate.state_colour
.. autofunction:: brainplot.microstate.inspect

``bp.decoding`` — Time-resolved decoding & temporal generalization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_10_psd_and_mvpa_001.png
   :width: 183mm
   :align: center

.. autofunction:: brainplot.decoding.plot
.. autofunction:: brainplot.decoding.timecourse
.. autofunction:: brainplot.decoding.generalization

``bp.stats`` — Cluster rasters, connectivity & statistical summaries
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_07_cluster_raster_001.png
   :width: 89mm
   :align: center

.. image:: gallery/images/sphx_glr_plot_13_conn_and_sequence_001.png
   :width: 183mm
   :align: center

.. autofunction:: brainplot.stats.plot
.. autofunction:: brainplot.stats.cluster
.. autofunction:: brainplot.stats.find_windows

``bp.source`` — Source-space time-courses, cortical & neuro maps
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_11_erp_image_source_neuro_001.png
   :width: 183mm
   :align: center

.. autofunction:: brainplot.source.plot

``bp.behavior`` — Behavioral, distribution & grammar-of-graphics plots
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_12_behavior_stats_grammar_001.png
   :width: 183mm
   :align: center

.. autofunction:: brainplot.behavior.plot
