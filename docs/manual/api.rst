API reference
=============

Times are in seconds everywhere.

Reading data
------------

.. currentmodule:: brainplot

.. autosummary::
   :toctree: generated/

   load
   average
   amplitude
   difference
   contra_ipsi
   inspect
   read_evokeds
   ingest.plot_loaded
   AnalysisBundle

Example data
------------

.. currentmodule:: brainplot.datasets

.. autosummary::
   :toctree: generated/

   n170
   n170_average
   n170_speeds
   n170_response_times
   n170_trials
   n170_microstates
   n170_ica
   n170_decoding
   n170_source

ERP
---

.. currentmodule:: brainplot.erp

.. autosummary::
   :toctree: generated/

   waveform
   difference
   butterfly
   gfp
   erpimage
   waveform_topomap
   waveform_topomap_bar
   butterfly_topomap
   erpimage_waveform
   plot

Scalp maps
----------

.. currentmodule:: brainplot.topo

.. autosummary::
   :toctree: generated/

   topomap
   electrodes
   common_sphere
   shared_vmax
   to_info_order
   plot

Time and frequency
------------------

.. currentmodule:: brainplot.tfr

.. autosummary::
   :toctree: generated/

   tfr
   psd
   tfr_topomap
   waveform_tfr
   plot

Microstates
-----------

.. currentmodule:: brainplot.microstate

.. autosummary::
   :toctree: generated/

   templates
   ribbon
   share
   coverage
   transitions
   gfp
   tanova
   templates_butterfly_ribbon
   templates_gfp
   tanova_gfp_topomap
   segment
   state_colour
   align_templates
   backfit
   compare_approaches
   plot

Decoding
--------

.. currentmodule:: brainplot.decoding

.. autosummary::
   :toctree: generated/

   decoding
   generalization
   confusion
   plot

Statistics
----------

.. currentmodule:: brainplot.stats

.. autosummary::
   :toctree: generated/

   raster
   topomap
   null
   timecourse
   heatmap
   forest
   scatter
   sweep
   connectivity
   network
   connectogram
   raster_topomap
   topomap_waveform
   plot

Behaviour
---------

.. currentmodule:: brainplot.behavior

.. autosummary::
   :toctree: generated/

   raincloud
   box
   violin
   bar
   points
   paired
   interaction
   histogram
   ecdf
   qq
   quantiles
   plot

Eye movements
-------------

ERP CORE has no eye-tracking recordings, so these pages show parameter references without example figures.

.. currentmodule:: brainplot.eye

.. autosummary::
   :toctree: generated/

   scanpath
   fixations
   position
   saccades
   pupil
   looks
   dwell
   regions
   plot

Sources
-------

.. currentmodule:: brainplot.source

.. autosummary::
   :toctree: generated/

   cortex
   ortho
   slice
   glassbrain
   envelope
   traces
   envelope_waveform
   plot

ICA
---

.. currentmodule:: brainplot.ica

.. autosummary::
   :toctree: generated/

   topomap
   topomap_erpimage_psd_variance
   plot

Several figures in one
----------------------

.. currentmodule:: brainplot

.. autosummary::
   :toctree: generated/

   compose
   mosaic.mosaic
   mosaic.Mosaic

Style and export
----------------

.. currentmodule:: brainplot

.. autosummary::
   :toctree: generated/

   Display
   Style
   BrainPlotError
   theme
   set_style
   house_context
   ppt_context
   active_style_context
   panel_label
   export_figure

The names to choose from: ``brainplot.COLOR_THEMES`` holds the colour themes of :func:`theme`,
``brainplot.SELECTABLE_STYLE_PRESETS`` the presets of :func:`set_style`, and ``brainplot.VISUAL_TONES`` the
background and ink of each tone.

Any figure from any data
------------------------

.. currentmodule:: brainplot

.. autosummary::
   :toctree: generated/

   plot
   check_env
   BrainPlotError

Look of a published figure
--------------------------

.. currentmodule:: brainplot.look

.. autosummary::
   :toctree: generated/

   read
   load
   Look
   Panel

Slides
------

.. currentmodule:: brainplot.ppt

.. autosummary::
   :toctree: generated/

   PPTLayout
   resolve_ppt_size
   compute_ppt_layout
   resolve_ppt_ink
   apply_ppt_figure
   declutter_axes
   lock_topomap_aspect
   save_ppt_figure

Computing
---------

.. currentmodule:: brainplot.compute

.. autosummary::
   :toctree: generated/

   ensure_average_ref
   compute_gfp
   extract_gfp_peaks
   align_templates
   backfit_microstates
   order_subject_sequences
   compare_microstate_approaches
   compute_paired_or_onesample_stats
   apply_tfr_baseline
   compute_summary_stats
   extract_window_amplitude

Plugins
-------

.. currentmodule:: brainplot.plugins

.. autosummary::
   :toctree: generated/

   PlotPlugin
   PluginDataSpec
   PluginQARule
   register_plugin
   unregister_plugin
   get_plugin
   list_plugins
   match_plugins
   render_plugin
   run_plugin_qa_checks
