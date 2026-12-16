Backward-Compatibility & Migration Reference
============================================

Legacy flat top-level symbols from earlier ``brainplot`` releases remain
available for backward compatibility. Deprecated flat aliases emit a
``DeprecationWarning`` pointing to their replacement in the layered
domain-namespace API. Standalone legacy CLI scripts have been retired in favor
of the unified ``brainplot`` CLI and ``brainplot.*`` package API; raw EEG
preprocessing and from-scratch recomputation have likewise been retired from
``brainplot.compute`` in favor of upstream analysis software (Cartool,
FieldTrip, EEGLAB, BESA, MNE) paired with deterministic last-mile derived
helpers.

.. list-table:: Migration from flat top-level exports to the layered API
   :header-rows: 1
   :widths: 28 38 34

   * - Legacy top-level symbol
     - New layered API replacement
     - Status
   * - ``bp.BrainPlotError``
     - ``bp.BrainPlotError``
     - Retained (core error)
   * - ``bp.Display``
     - ``bp.Display``
     - Retained (core return handle)
   * - ``bp.inspect(...)``
     - ``bp.inspect(...)`` / ``bp.erp.inspect(...)``
     - Retained (shared verb)
   * - ``bp.compose(...)``
     - ``bp.compose(...)``
     - Retained (shared verb)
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
     - Callable namespace (warns on direct call)
   * - ``bp.erp_explore(...)``
     - ``bp.erp.explore(...)`` / ``bp.explore(...)``
     - Deprecated alias
   * - ``bp.erp_windows(...)``
     - ``bp.erp.find_windows(...)`` / ``bp.find_windows(...)``
     - Deprecated alias
   * - ``bp.erp_image(...)``
     - ``bp.erp.plot(..., kind="image")``
     - Deprecated alias
   * - ``bp.tfr(...)``
     - ``bp.tfr.plot(..., kind="power")``
     - Callable namespace (warns on direct call)
   * - ``bp.psd(...)``
     - ``bp.tfr.plot(..., kind="psd")``
     - Deprecated alias
   * - ``bp.cluster(...)``
     - ``bp.stats.plot(..., kind="cluster")``
     - Deprecated alias
   * - ``bp.microstate(...)``
     - ``bp.microstate.plot(..., kind="gfp"|"butterfly")``
     - Callable namespace (warns on direct call)
   * - ``bp.sequence(...)``
     - ``bp.microstate.plot(..., kind="sequence")``
     - Deprecated alias
   * - ``bp.mvpa(...)``
     - ``bp.decoding.plot(...)``
     - Deprecated alias
   * - ``bp.stats(...)``
     - ``bp.stats.plot(...)``
     - Callable namespace (warns on direct call)
   * - ``bp.conn(...)``
     - ``bp.stats.plot(..., kind="conn")``
     - Deprecated alias
   * - ``bp.source(...)``
     - ``bp.source.plot(...)``
     - Callable namespace (warns on direct call)
   * - ``bp.neuro_map(...)``
     - ``bp.source.plot(..., kind="neuro_map")``
     - Deprecated alias
   * - ``bp.behavior(...)``
     - ``bp.behavior.plot(...)``
     - Callable namespace (warns on direct call)
   * - ``bp.distribution(...)``
     - ``bp.behavior.plot(..., kind="distribution")``
     - Deprecated alias
   * - ``bp.grammar(...)``
     - ``bp.behavior.plot(..., kind="grammar")``
     - Deprecated alias
   * - ``bp.plot_erp_waveform(...)``
     - ``bp.erp.plot(..., kind="waveform", ax=...)``
     - Deprecated alias
   * - ``bp.plot_topomap(...)``
     - ``bp.topo.plot(..., kind="single", ax=...)``
     - Deprecated alias
   * - ``bp.plot_topomap_row(...)``
     - ``bp.topo.plot(..., kind="row")``
     - Deprecated alias
   * - ``bp.plot_butterfly(...)``
     - ``bp.microstate.plot(..., kind="butterfly", ax=...)``
     - Deprecated alias
   * - ``bp.plot_gfp(...)``
     - ``bp.microstate.plot(..., kind="gfp", ax=...)``
     - Deprecated alias
   * - ``bp.plot_tfr(...)``
     - ``bp.tfr.plot(..., kind="power", ax=...)``
     - Deprecated alias
   * - ``bp.plot_cluster_raster(...)``
     - ``bp.stats.plot(..., kind="cluster", ax=...)``
     - Deprecated alias
   * - ``bp.plot_psd(...)``
     - ``bp.tfr.plot(..., kind="psd", ax=...)``
     - Deprecated alias
   * - ``bp.plot_psd_topomap(...)``
     - ``bp.topo.plot(..., kind="psd", ax=...)``
     - Deprecated alias
   * - ``bp.plot_mvpa_timecourse(...)``
     - ``bp.decoding.plot(..., kind="timecourse", ax=...)``
     - Deprecated alias
   * - ``bp.plot_mvpa_generalization(...)``
     - ``bp.decoding.plot(..., kind="generalization", ax=...)``
     - Deprecated alias
   * - ``bp.plot_erp_image(...)``
     - ``bp.erp.plot(..., kind="image", ax=...)``
     - Deprecated alias
   * - ``bp.plot_behavior(...)``
     - ``bp.behavior.plot(..., ax=...)``
     - Deprecated alias
   * - ``bp.plot_conn(...)``
     - ``bp.stats.plot(..., kind="conn", ax=...)``
     - Deprecated alias
   * - ``bp.plot_distribution(...)``
     - ``bp.behavior.plot(..., kind="distribution", ax=...)``
     - Deprecated alias
   * - ``bp.plot_sequence(...)``
     - ``bp.microstate.plot(..., kind="sequence", ax=...)``
     - Deprecated alias
   * - ``bp.plot_stats(...)``
     - ``bp.stats.plot(..., ax=...)``
     - Deprecated alias
   * - ``bp.plot_grammar(...)``
     - ``bp.behavior.plot(..., kind="grammar", ax=...)``
     - Deprecated alias
   * - ``bp.plot_source(...)``
     - ``bp.source.plot(..., ax=...)``
     - Deprecated alias
   * - ``bp.plot_neuro_map(...)``
     - ``bp.source.plot(..., kind="neuro_map", ax=...)``
     - Deprecated alias
   * - ``bp.STATE_COLOURS``
     - ``bp.microstate.STATE_COLOURS``
     - Deprecated alias
   * - ``bp.TOPO``
     - ``bp.topo.TOPO``
     - Deprecated alias
   * - ``bp.common_sphere(...)``
     - ``bp.topo.common_sphere(...)``
     - Deprecated alias
   * - ``bp.topomap(...)``
     - ``bp.topo.plot(...)`` / ``bp.topo.template(...)``
     - Deprecated alias
   * - ``bp.segment(...)``
     - ``bp.microstate.segment(...)``
     - Deprecated alias
   * - ``bp.state_colour(...)``
     - ``bp.microstate.state_colour(...)``
     - Deprecated alias
   * - ``bp.to_info_order(...)``
     - ``bp.topo.to_info_order(...)``
     - Deprecated alias
   * - ``bp.shared_vmax(...)``
     - ``bp.topo.shared_vmax(...)``
     - Deprecated alias
