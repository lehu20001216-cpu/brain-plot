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
.. autofunction:: brainplot.load
.. autofunction:: brainplot.inspect
.. autofunction:: brainplot.mosaic.mosaic

Display handle, styling & export
--------------------------------

.. image:: gallery/images/sphx_glr_plot_08_compare_spec_001.png
   :width: 183mm
   :align: center

.. autoclass:: brainplot.Display
   :members: ax, add_window, caption, qa, save, close

.. autoclass:: brainplot.Style
.. autoclass:: brainplot.BrainPlotError

.. autofunction:: brainplot.theme
.. autofunction:: brainplot.house_context
.. autofunction:: brainplot.ppt_context
.. autofunction:: brainplot.active_style_context
.. autofunction:: brainplot.set_style
.. autofunction:: brainplot.panel_label
.. autodata:: brainplot.SELECTABLE_STYLE_PRESETS
.. autodata:: brainplot.COLOR_THEMES

   Ten colour themes, each a condition palette, a signed map and a magnitude map switched together:
   ``bp.set_style(theme="ocean")`` or ``with bp.theme(theme="ocean"): ...``. ``house`` is the default.
.. autodata:: brainplot.VISUAL_TONES
.. autofunction:: brainplot.export_figure
.. autofunction:: brainplot.check_env

Domain namespaces
-----------------

``bp.erp`` — ERP waveforms, joint butterfly+topomaps & single-trial images
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_01_erp_waveform_001.png
   :width: 89mm
   :align: center

.. autofunction:: brainplot.erp.plot
.. autofunction:: brainplot.erp.waveform
.. autofunction:: brainplot.erp.butterfly_topomap
.. autofunction:: brainplot.erp.waveform_topomap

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
.. autofunction:: brainplot.tfr.psd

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
.. autofunction:: brainplot.microstate.align_templates
.. autofunction:: brainplot.microstate.backfit
.. autofunction:: brainplot.microstate.compare_approaches

``bp.decoding`` — Time-resolved decoding & temporal generalization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_10_psd_and_mvpa_001.png
   :width: 183mm
   :align: center

.. autofunction:: brainplot.decoding.plot

``bp.stats`` — Cluster rasters, connectivity & statistical summaries
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_07_cluster_raster_001.png
   :width: 89mm
   :align: center

.. image:: gallery/images/sphx_glr_plot_13_conn_and_sequence_001.png
   :width: 183mm
   :align: center

.. autofunction:: brainplot.stats.plot

``bp.look`` — The look of a published figure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``bp.look.read(image)`` measures curve colours, colour bar, frame, strokes, scalp-map details and panel layout.
``look.apply()`` draws single figures in that look; ``look.mosaic({...})`` fills the same layout with your panels.

.. automodule:: brainplot.look
   :members: read, load, Look, Panel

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

``bp.eye`` — Eye movements
~~~~~~~~~~~~~~~~~~~~~~~~~~

Draws event tables of EyeLink, Tobii or SMI software; it does not detect fixations or saccades. For
fixation-related potentials pass epochs locked to fixation onset to ``bp.erp.waveform``.

.. autofunction:: brainplot.eye.plot

Plugin registry & PPT presentation mode
---------------------------------------

``bp.plugins`` — Unified plot plugin registry & composite figures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_16_microstate_comparison_plugins_001.png
   :width: 183mm
   :align: center

.. image:: gallery/images/sphx_glr_plot_16_microstate_comparison_plugins_002.png
   :width: 183mm
   :align: center

Built-in composite plugins registered automatically at import time:

* ``templates_gfp`` (**Slide 14**): 2 × 4 multi-approach microstate
  comparison grid with circular framed scalp topomaps, spatial correlation
  warnings, back-fitted state-colored GFP curves, GEV annotations, and shared
  legend.
* ``templates_ribbon_share`` (**Slide 15**): 2 × 4 multi-approach microstate
  comparison grid with shared top legend, circular scalp topomaps,
  multi-subject sequence ribbon matrices, and stacked state-share trajectories.

.. autoclass:: brainplot.plugins.PlotPlugin
.. autoclass:: brainplot.plugins.PluginDataSpec
.. autoclass:: brainplot.plugins.PluginQARule
.. autofunction:: brainplot.plugins.register_plugin
.. autofunction:: brainplot.plugins.unregister_plugin
.. autofunction:: brainplot.plugins.get_plugin
.. autofunction:: brainplot.plugins.list_plugins
.. autofunction:: brainplot.plugins.match_plugins
.. autofunction:: brainplot.plugins.render_plugin
.. autofunction:: brainplot.plugins.run_plugin_qa_checks
.. autofunction:: brainplot.plugins.build_demo_approach_data_from_eegbci

``bp.ppt`` — Free-aspect PPT presentation mode
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_15_ppt_free_canvas_001.png
   :width: 183mm
   :align: center

.. image:: gallery/images/sphx_glr_plot_15_ppt_free_canvas_002.png
   :width: 183mm
   :align: center

.. autoclass:: brainplot.ppt.PPTLayout
.. autofunction:: brainplot.ppt.resolve_ppt_size
.. autofunction:: brainplot.ppt.compute_ppt_layout
.. autofunction:: brainplot.ppt.resolve_ppt_ink
.. autofunction:: brainplot.ppt.ppt_context
.. autofunction:: brainplot.ppt.apply_ppt_figure
.. autofunction:: brainplot.ppt.declutter_axes
.. autofunction:: brainplot.ppt.lock_topomap_aspect
.. autofunction:: brainplot.ppt.save_ppt_figure

Universal ingestion
-------------------

``bp.ingest`` / ``bp.load`` — Universal multi-software analysis output reader
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: gallery/images/sphx_glr_plot_14_universal_ingestion_pipeline_001.png
   :width: 183mm
   :align: center

Single ingestion entry point supporting Cartool, FieldTrip, EEGLAB, BESA, MNE,
and standard tabular exports with lossless pass-through (``recomputed=False``)
and strict zero-guess validation (:class:`brainplot.ingest.IngestionValidationError`).

.. autofunction:: brainplot.load
.. autofunction:: brainplot.ingest.inspect_path
.. autofunction:: brainplot.ingest.load_analysis
.. autofunction:: brainplot.ingest.plot_loaded
.. autoclass:: brainplot.AnalysisBundle

Last-mile derived compute
-------------------------

``bp.compute`` — Pure last-mile derived compute layer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``brainplot`` assumes preprocessed, analysis-ready outputs from upstream software
(MNE, Cartool, FieldTrip, EEGLAB, BESA). ``bp.compute`` intentionally excludes
raw EEG preprocessing and from-scratch recomputation, retaining only deterministic,
idempotent (``force=False``) last-mile derived steps with provenance tracking:

.. autofunction:: brainplot.compute.ensure_average_ref
.. autofunction:: brainplot.compute.compute_gfp
.. autofunction:: brainplot.compute.extract_gfp_peaks
.. autofunction:: brainplot.compute.align_templates
.. autofunction:: brainplot.compute.backfit_microstates
.. autofunction:: brainplot.compute.order_subject_sequences
.. autofunction:: brainplot.compute.compare_microstate_approaches
.. autofunction:: brainplot.compute.compute_paired_or_onesample_stats
.. autofunction:: brainplot.compute.apply_tfr_baseline
.. autofunction:: brainplot.compute.compute_summary_stats

