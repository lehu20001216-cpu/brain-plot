v4 to v5.0 Migration Reference
==============================

In **v5.0.0**, ``brainplot`` converged onto a single-track Python API with 8 pure
domain namespaces (``bp.erp``, ``bp.topo``, ``bp.tfr``, ``bp.microstate``,
``bp.decoding``, ``bp.stats``, ``bp.source``, ``bp.behavior``), top-level verbs
(``bp.plot``, ``bp.load``, ``bp.inspect``, ``bp.mosaic``), and a 4-command
inspection CLI (``version``, ``check-env``, ``list-types``, ``inspect``).

All 54 legacy flat top-level aliases, ``CallableNamespaceModule`` wrappers,
``brainplot._spec`` JSON spec workers (``brainplot._worker``), and legacy
plotting CLI subcommands were **permanently removed in v5.0.0**. Raw EEG
preprocessing and from-scratch recomputation have likewise been retired from
``brainplot.compute`` in favor of upstream analysis software (Cartool,
FieldTrip, EEGLAB, BESA, MNE) paired with deterministic last-mile derived
helpers.

.. list-table:: Migration from v4 flat top-level exports to the v5.0 layered API
   :header-rows: 1
   :widths: 28 38 34

   * - Legacy top-level symbol
     - v5.0 layered API replacement
     - v5.0 Status
   * - ``bp.BrainPlotError``
     - ``bp.BrainPlotError``
     - Retained (core error)
   * - ``bp.Display``
     - ``bp.Display``
     - Retained (core return handle)
   * - ``bp.inspect(...)``
     - ``bp.inspect(...)``
     - Retained (shared verb)
   * - ``bp.compose(...)``
     - ``bp.mosaic(...)``
     - Replaced by ``bp.mosaic``
   * - ``bp.theme(...)``
     - ``bp.theme(...)``
     - Retained (styling)
   * - ``bp.house_context(...)``
     - ``bp.house_context(...)``
     - Retained (styling)
   * - ``bp.set_style(...)``
     - ``bp.set_style(...)``
     - Retained (styling)
   * - ``bp.check_env()``
     - ``bp.check_env()``
     - Retained (utility)
   * - ``bp.erp(...)``
     - ``bp.erp.plot(...)``
     - Pure namespace module (not callable)
   * - ``bp.erp_explore(...)``
     - ``bp.erp.butterfly_topomap(...)``
     - Removed in v5.0
   * - ``bp.erp_windows(...)``
     - ``bp.erp.plot(..., windows=...)``
     - Removed in v5.0
   * - ``bp.erp_image(...)``
     - ``bp.erp.plot(..., kind="erpimage_waveform")``
     - Removed in v5.0
   * - ``bp.tfr(...)``
     - ``bp.tfr.plot(..., kind="tfr")``
     - Pure namespace module (not callable)
   * - ``bp.psd(...)``
     - ``bp.tfr.plot(..., kind="psd")``
     - Removed in v5.0
   * - ``bp.cluster(...)``
     - ``bp.stats.plot(..., kind="raster")``
     - Removed in v5.0
   * - ``bp.microstate(...)``
     - ``bp.microstate.gfp(...)`` / ``bp.erp.butterfly(...)``
     - Pure namespace module (not callable)
   * - ``bp.sequence(...)``
     - ``bp.microstate.plot(..., kind="ribbon")``
     - Removed in v5.0
   * - ``bp.mvpa(...)``
     - ``bp.decoding.plot(...)``
     - Removed in v5.0
   * - ``bp.stats(...)``
     - ``bp.stats.plot(...)``
     - Pure namespace module (not callable)
   * - ``bp.conn(...)``
     - ``bp.stats.plot(..., kind="connectivity")``
     - Removed in v5.0
   * - ``bp.source(...)``
     - ``bp.source.plot(...)``
     - Pure namespace module (not callable)
   * - ``bp.neuro_map(...)``
     - ``bp.source.plot(..., kind="slice")``
     - Removed in v5.0
   * - ``bp.behavior(...)``
     - ``bp.behavior.plot(...)``
     - Pure namespace module (not callable)
   * - ``bp.distribution(...)``
     - ``bp.behavior.plot(..., kind="ecdf")``
     - Removed in v5.0
   * - ``bp.grammar(...)``
     - ``bp.stats.plot(...)``
     - Removed in v5.0
   * - ``bp.plot_erp_waveform(...)``
     - ``bp.erp.plot(..., kind="waveform", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_topomap(...)``
     - ``bp.topo.topomap(..., ax=...)``
     - Removed in v5.0
   * - ``bp.plot_topomap_row(...)``
     - ``bp.topo.topomap(..., times=[...])``
     - Removed in v5.0
   * - ``bp.plot_butterfly(...)``
     - ``bp.microstate.plot(..., kind="butterfly", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_gfp(...)``
     - ``bp.microstate.plot(..., kind="gfp", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_tfr(...)``
     - ``bp.tfr.plot(..., kind="tfr", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_cluster_raster(...)``
     - ``bp.stats.plot(..., kind="raster", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_psd(...)``
     - ``bp.tfr.plot(..., kind="psd", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_psd_topomap(...)``
     - ``bp.topo.topomap(..., by="band", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_mvpa_timecourse(...)``
     - ``bp.decoding.plot(..., kind="decoding", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_mvpa_generalization(...)``
     - ``bp.decoding.plot(..., kind="generalization", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_erp_image(...)``
     - ``bp.erp.plot(..., kind="erpimage", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_behavior(...)``
     - ``bp.behavior.plot(..., ax=...)``
     - Removed in v5.0
   * - ``bp.plot_conn(...)``
     - ``bp.stats.plot(..., kind="connectivity", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_distribution(...)``
     - ``bp.behavior.plot(..., kind="ecdf", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_sequence(...)``
     - ``bp.microstate.plot(..., kind="ribbon", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_stats(...)``
     - ``bp.stats.plot(..., ax=...)``
     - Removed in v5.0
   * - ``bp.plot_grammar(...)``
     - ``bp.stats.plot(..., ax=...)``
     - Removed in v5.0
   * - ``bp.plot_source(...)``
     - ``bp.source.plot(..., ax=...)``
     - Removed in v5.0
   * - ``bp.plot_neuro_map(...)``
     - ``bp.source.plot(..., kind="slice", ax=...)``
     - Removed in v5.0
   * - ``bp.STATE_COLOURS``
     - ``bp.microstate.STATE_COLOURS``
     - Removed in v5.0
   * - ``bp.TOPO``
     - ``bp.topo.TOPO``
     - Removed in v5.0
   * - ``bp.common_sphere(...)``
     - ``bp.topo.common_sphere(...)``
     - Removed in v5.0
   * - ``bp.topomap(...)``
     - ``bp.topo.topomap(...)``
     - Removed in v5.0
   * - ``bp.segment(...)``
     - ``bp.microstate.segment(...)``
     - Removed in v5.0
   * - ``bp.state_colour(...)``
     - ``bp.microstate.state_colour(...)``
     - Removed in v5.0
   * - ``bp.to_info_order(...)``
     - ``bp.topo.to_info_order(...)``
     - Removed in v5.0
   * - ``bp.shared_vmax(...)``
     - ``bp.topo.shared_vmax(...)``
     - Removed in v5.0

Figure names
------------

One word is a single figure. Words joined by ``_`` are a combined figure: the main panel first, and every word is the
name of a single figure. The same figure laid out by time, band or electrode keeps its name and takes ``by=``.
``brainplot list-types`` prints every name.

Old names still draw the same picture and warn with the new name. ``bp.erp.joint`` and ``bp.ica.properties`` stay as
silent aliases of ``bp.erp.butterfly_topomap`` and ``bp.ica.topomap_erpimage_psd_variance``. Only
``kind="psd_topomap"`` now raises an error, because the word pair reads as a spectrum with scalp maps; band-power maps
are ``bp.topo.topomap(..., by="band")``.

.. list-table::
   :header-rows: 1
   :widths: 20 25 55

   * - Domain
     - Old name
     - Name now
   * - ``bp.behavior``
     - ``point_ci``
     - ``bp.behavior.points(...)``
   * - ``bp.behavior``
     - ``paired_points``
     - ``bp.behavior.paired(..., ci=True)``
   * - ``bp.behavior``
     - ``distribution``
     - ``bp.behavior.ecdf(...)``
   * - ``bp.behavior``
     - ``hist``
     - ``bp.behavior.histogram(...)``
   * - ``bp.behavior``
     - ``correlation``
     - ``bp.behavior.scatter(...)``
   * - ``bp.decoding``
     - ``timecourse``
     - ``bp.decoding.decoding(...)``
   * - ``bp.decoding``
     - ``conn``
     - ``bp.stats.connectivity(...)``
   * - ``bp.decoding``
     - ``connectivity``
     - ``bp.stats.connectivity(...)``
   * - ``bp.decoding``
     - ``circle``
     - ``bp.stats.connectogram(...)``
   * - ``bp.decoding``
     - ``network``
     - ``bp.stats.network(...)``
   * - ``bp.erp``
     - ``image``
     - ``bp.erp.erpimage_waveform(...)``
   * - ``bp.erp``
     - ``topo_grid``
     - ``bp.erp.waveform(..., by='electrode')``
   * - ``bp.erp``
     - ``combo``
     - ``bp.erp.waveform_topomap(...)``
   * - ``bp.erp``
     - ``rt_image``
     - ``bp.erp.erpimage_waveform(..., sort_by='RT')``
   * - ``bp.ica``
     - ``components``
     - ``bp.ica.topomap(...)``
   * - ``bp.microstate``
     - ``butterfly``
     - ``bp.erp.butterfly(...)``
   * - ``bp.microstate``
     - ``sequence``
     - ``bp.microstate.ribbon(...)``
   * - ``bp.microstate``
     - ``raster``
     - ``bp.microstate.ribbon(..., by='subject')``
   * - ``bp.microstate``
     - ``occupancy``
     - ``bp.microstate.coverage(...)``
   * - ``bp.microstate``
     - ``states``
     - ``bp.microstate.templates_butterfly_ribbon(...)``
   * - ``bp.microstate``
     - ``compare_grid``
     - ``bp.microstate.templates_gfp(...)``
   * - ``bp.microstate``
     - ``subject_ribbons``
     - ``bp.microstate.templates_ribbon(...)``
   * - ``bp.source``
     - ``timecourse``
     - ``bp.source.traces(...)``
   * - ``bp.source``
     - ``neuro_map``
     - ``bp.source.slice(...)``
   * - ``bp.source``
     - ``glass_brain``
     - ``bp.source.glassbrain(...)``
   * - ``bp.source``
     - ``3d``
     - ``bp.source.cortex(...)``
   * - ``bp.source``
     - ``cortical``
     - ``bp.source.cortex(...)``
   * - ``bp.source``
     - ``wave``
     - ``bp.source.envelope_waveform(...)``
   * - ``bp.stats``
     - ``cluster``
     - ``bp.stats.raster(...)``
   * - ``bp.stats``
     - ``cluster_topomap``
     - ``bp.stats.topomap(...)``
   * - ``bp.stats``
     - ``curve``
     - ``bp.stats.sweep(...)``
   * - ``bp.stats``
     - ``conn``
     - ``bp.stats.connectivity(...)``
   * - ``bp.stats``
     - ``matrix``
     - ``bp.stats.connectivity(...)``
   * - ``bp.stats``
     - ``circle``
     - ``bp.stats.connectogram(...)``
   * - ``bp.stats``
     - ``distribution``
     - ``bp.stats.ecdf(...)``
   * - ``bp.stats``
     - ``hist``
     - ``bp.stats.histogram(...)``
   * - ``bp.stats``
     - ``cluster_summary``
     - ``bp.stats.raster_topomap(...)``
   * - ``bp.tfr``
     - ``power``
     - ``bp.tfr.tfr(...)``
   * - ``bp.tfr``
     - ``itc``
     - ``bp.tfr.tfr(..., measure='itc')``
   * - ``bp.tfr``
     - ``aperiodic``
     - ``bp.tfr.psd(..., aperiodic=True)``
   * - ``bp.tfr``
     - ``joint``
     - ``bp.tfr.tfr_topomap(...)``
   * - ``bp.tfr``
     - ``topo_grid``
     - ``bp.tfr.tfr(..., by='electrode')``
   * - ``bp.tfr``
     - ``cluster``
     - ``bp.stats.raster(...)``
   * - ``bp.tfr``
     - ``erp_tfr``
     - ``bp.tfr.waveform_tfr(...)``
   * - ``bp.topo``
     - ``single``
     - ``bp.topo.topomap(...)``
   * - ``bp.topo``
     - ``row``
     - ``bp.topo.topomap(..., by='time')``
   * - ``bp.topo``
     - ``psd``
     - ``bp.topo.topomap(..., by='band')``
   * - ``bp.topo``
     - ``uncertainty``
     - ``bp.topo.topomap(..., error='se')``
   * - ``bp.topo``
     - ``template``
     - ``bp.topo.topomap(ax, ...)``
   * - ``bp.topo``
     - ``table``
     - ``bp.topo.topomap(..., components=...)``
   * - ``bp.topo``
     - ``timeseries``
     - ``bp.topo.topomap(..., times=...)``
   * - ``bp.topo``
     - ``hop_gif``
     - ``bp.topo.topomap(..., method='hop', gif=...)``
   * - ``bp.topo``
     - ``animate``
     - ``bp.erp.waveform_topomap(..., gif=...)``
