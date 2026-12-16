High-level interface
====================

Keep using the existing spec interface when you want the complete layout and
file output instead of Matplotlib axes. This section documents existing calls
only. The snippets illustrate their signatures; they do not run in the gallery.

.. code-block:: python

   import brainplot as bp

   pngs = bp.erp("specs/p3_combo.json", show=False)
   pngs = bp.erp({
       "data": "examples/demo_data",
       "kind": "erp",
       "conditions": {"standard": "Standard", "target": "Target"},
       "components": [{
           "name": "P3", "channels": ["CPz", "Pz"],
           "tmin_ms": 300, "tmax_ms": 460, "window_source": "a priori",
       }],
   }, show=False)

A JSON path and a JSON-compatible dict use the same schema. The original CLI
resolves paths in a JSON spec; for ERP, relative input paths are based on the
spec file's folder. For a dict, relative paths are based on your current working
directory. The example paths are placeholders for a matching dataset and spec.
Do not convert existing fields such as ``tmin_ms`` or ``tmax_ms`` to seconds.

Existing declarative entry points:

* ``bp.erp(spec)``, ``bp.erp_explore(spec)``, ``bp.microstate(spec)``,
  ``bp.tfr(spec)``, ``bp.cluster(spec)``, ``bp.source(spec)``,
  ``bp.behavior(spec)``, ``bp.erp_image(spec)``, ``bp.psd(spec)``,
  ``bp.mvpa(spec)``, ``bp.conn(spec)``, ``bp.distribution(spec)``,
  ``bp.grammar(spec)``, ``bp.neuro_map(spec)``, ``bp.sequence(spec)``,
  ``bp.stats(spec)``, and ``bp.compose(spec)``
  write publication figures and return a list of absolute PNG paths. In notebooks
  they can also show the images inline: use ``show=False`` to suppress the preview.
* ``bp.inspect(path)`` describes existing data and returns a dict.
  ``bp.erp_windows(spec)`` returns a list of candidate-window dicts.
  ``bp.check_env()`` reports package versions and fonts; ``bp.scripts_dir()``
  returns the bundled CLI scripts directory.
* The wrappers run the existing scripts in a separate Python process and raise
  ``bp.BrainPlotError`` on routine input or rendering failures. The CLI remains
  available, for example ``python brain-plot/erp_plot.py plot spec.json``.

See the repository's `spec guide
<https://github.com/kyrieove/brain-plot/blob/main/brain-plot/references/spec.md>`_
for the full schema.
