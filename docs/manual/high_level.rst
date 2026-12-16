Declarative spec interface
==========================

Use the declarative spec interface when you want complete multi-panel layouts,
automated QA layout checks, provenance receipts (``_run.json``), and 600 dpi
PNG + editable SVG file outputs. Every domain ``plot()`` entrypoint supports
both direct in-process data and declarative JSON specs:

.. code-block:: python

   import brainplot as bp

   pngs = bp.erp.plot("specs/p3_combo.json", show=False)
   pngs = bp.erp.plot({
       "data": "examples/demo_data",
       "kind": "erp",
       "conditions": {"standard": "Standard", "target": "Target"},
       "components": [{
           "name": "P3", "channels": ["CPz", "Pz"],
           "tmin_ms": 300, "tmax_ms": 460, "window_source": "a priori",
       }],
   }, show=False)

A JSON path and a JSON-compatible ``dict`` share the same schema. Relative
input paths inside a JSON file resolve from the spec file's folder; relative
paths inside a ``dict`` resolve from the current working directory.

Declarative domain entrypoints:

* ``bp.erp.plot(spec)``, ``bp.erp.explore(spec)``, ``bp.erp.find_windows(spec)``,
  ``bp.erp.plot(spec, kind="image")``
* ``bp.tfr.plot(spec, kind="power"|"itc"|"psd"|"cluster")``
* ``bp.topo.plot(spec)`` (supports ``uncertainty`` encodings: ``adjacent``,
  ``bounds``, ``bivariate``, ``hops``)
* ``bp.microstate.plot(spec)``, ``bp.microstate.plot(spec, kind="sequence")``
* ``bp.decoding.plot(spec)``
* ``bp.stats.plot(spec, kind="cluster"|"conn"|"paired"|"scatter"|"forest")``
* ``bp.source.plot(spec)`` (3-D fsaverage rendering requires ``brainplot[source]``)
* ``bp.behavior.plot(spec, kind="raincloud"|"distribution"|"grammar")``
* ``bp.compose(spec)`` (Figure Contract v2.0 multi-panel compositor)
* ``bp.inspect(path)``, ``bp.check_env()``

Unified ``brainplot`` CLI
-------------------------

Every declarative spec pipeline is also exposed via the unified ``brainplot``
console script (``brainplot <subcommand> ...``) with optional ``--style``,
``--tone``, ``--panel-label-case``, ``--polarity``, and ``--accessible`` flags:

.. code-block:: sh

   brainplot check-env
   brainplot list-types
   brainplot inspect <data_path>
   brainplot validate <figure_spec.json>
   brainplot erp [plot|explore|windows|inspect] <path>
   brainplot <compose|plot|tfr|microstate|cluster|source|behavior|erp-image|conn|distribution|grammar|neuro-map|sequence|stats|psd|mvpa> <spec.json>

Each declarative call runs in an isolated worker subprocess so notebook
backends, ``rcParams``, and open figures remain untouched. Routine input or
rendering errors raise :class:`brainplot.BrainPlotError`.
