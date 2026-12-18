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
     - ``bp.erp.joint(...)``
     - Removed in v5.0
   * - ``bp.erp_windows(...)``
     - ``bp.erp.plot(..., windows=...)``
     - Removed in v5.0
   * - ``bp.erp_image(...)``
     - ``bp.erp.plot(..., kind="image")``
     - Removed in v5.0
   * - ``bp.tfr(...)``
     - ``bp.tfr.plot(..., kind="power")``
     - Pure namespace module (not callable)
   * - ``bp.psd(...)``
     - ``bp.tfr.plot(..., kind="psd")``
     - Removed in v5.0
   * - ``bp.cluster(...)``
     - ``bp.stats.plot(..., kind="cluster")``
     - Removed in v5.0
   * - ``bp.microstate(...)``
     - ``bp.microstate.plot(..., kind="gfp"|"butterfly")``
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
     - ``bp.stats.plot(..., kind="conn")``
     - Removed in v5.0
   * - ``bp.source(...)``
     - ``bp.source.plot(...)``
     - Pure namespace module (not callable)
   * - ``bp.neuro_map(...)``
     - ``bp.source.plot(..., kind="neuro_map")``
     - Removed in v5.0
   * - ``bp.behavior(...)``
     - ``bp.behavior.plot(...)``
     - Pure namespace module (not callable)
   * - ``bp.distribution(...)``
     - ``bp.behavior.plot(..., kind="distribution")``
     - Removed in v5.0
   * - ``bp.grammar(...)``
     - ``bp.stats.plot(...)``
     - Removed in v5.0
   * - ``bp.plot_erp_waveform(...)``
     - ``bp.erp.plot(..., kind="waveform", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_topomap(...)``
     - ``bp.topo.plot(..., kind="single", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_topomap_row(...)``
     - ``bp.topo.plot(..., kind="row")``
     - Removed in v5.0
   * - ``bp.plot_butterfly(...)``
     - ``bp.microstate.plot(..., kind="butterfly", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_gfp(...)``
     - ``bp.microstate.plot(..., kind="gfp", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_tfr(...)``
     - ``bp.tfr.plot(..., kind="power", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_cluster_raster(...)``
     - ``bp.stats.plot(..., kind="cluster", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_psd(...)``
     - ``bp.tfr.plot(..., kind="psd", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_psd_topomap(...)``
     - ``bp.topo.plot(..., kind="psd", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_mvpa_timecourse(...)``
     - ``bp.decoding.plot(..., kind="timecourse", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_mvpa_generalization(...)``
     - ``bp.decoding.plot(..., kind="generalization", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_erp_image(...)``
     - ``bp.erp.plot(..., kind="image", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_behavior(...)``
     - ``bp.behavior.plot(..., ax=...)``
     - Removed in v5.0
   * - ``bp.plot_conn(...)``
     - ``bp.stats.plot(..., kind="conn", ax=...)``
     - Removed in v5.0
   * - ``bp.plot_distribution(...)``
     - ``bp.behavior.plot(..., kind="distribution", ax=...)``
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
     - ``bp.source.plot(..., kind="neuro_map", ax=...)``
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
     - ``bp.topo.plot(...)`` / ``bp.topo.template(...)``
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
