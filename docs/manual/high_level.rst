High-level ergonomic API & mosaic composition
=============================================

``brainplot`` v5.0 provides a single-track in-process Python API across all
eight domain namespaces (``bp.erp``, ``bp.topo``, ``bp.tfr``,
``bp.microstate``, ``bp.decoding``, ``bp.stats``, ``bp.source``,
``bp.behavior``, ``bp.eye``) plus polymorphic ``bp.plot(...)``, universal ingestion
(``bp.load(...)`` / ``bp.inspect(...)``), and multi-panel composition
(``bp.mosaic(...)``).

Shared ergonomic options across every domain ``plot()`` call:

* **Scoped styling**: pass ``style=``, ``palette=``, ``tone=``, ``mode=`` or
  wrap calls in ``with bp.theme(...):`` / ``with bp.ppt_context(dark=True):``.
  Global ``matplotlib.rcParams`` is always restored on exit or exception.
* **Post-plot shortcuts**: ``title=``, ``xlabel=``, ``ylabel=``, ``xlim=``,
  ``ylim=``, ``caption=``, and ``save=``.
* **Container targeting**: ``ax=``, ``subfig=``, and ``cax=`` for seamless
  placement inside :func:`brainplot.mosaic.mosaic`.

.. code-block:: python

   import brainplot as bp

   with bp.mosaic([["erp", "tfr"], ["joint", "joint"]], subfigure_keys={"tfr", "joint"}) as m:
       bp.erp.plot({"Standard": arr_std, "Target": arr_tgt}, times=times, unit="uV", ax=m["erp"])
       bp.tfr.plot(tfr_arr, times=times, freqs=freqs, unit="dB", subfig=m["tfr"])
       bp.erp.butterfly_topomap(evoked, times=[0.12, 0.30, 0.45], subfig=m["joint"])
       m.label_panels()
       disp = m.to_display()
   disp.save("figure1.png", dpi=600)

Factorial designs
-----------------

Name the conditions with ``/``. The first factor is the colour, the second its lighter tint, a third the dash.

.. code-block:: python

   data = {"Face/Intact": fi, "Face/Scrambled": fs, "Car/Intact": ci, "Car/Scrambled": cs}  # (subjects, times)

   bp.erp.gfp(data, times=times)  # one panel, four curves
   bp.erp.gfp(data, times=times, split="Object", factors=("Object", "Image"))  # a panel for Face, one for Car
   bp.erp.gfp(data, times=times, within=True)  # within-subject error bands

   bp.behavior.points(df, x="Object", y="rt", hue="Image", split="Group", within=True)  # columns of a DataFrame

``split`` takes one factor, or two for rows and columns; all panels share the scale and the key. Group sizes may
differ, and the caption gives the n of each panel. In a mixed design name the factors that vary within subjects:
``within="Image"``.

Editing a figure as SVG
-----------------------

``disp.save("figure1.svg")`` keeps text as text and names the groups, so Illustrator, Inkscape and Figma list them:
``panel-a``, ``letter-a``, ``panel-a-line-Face-1``, ``legend-1`` (``panel-a-legend-1`` inside a panel), ``colorbar-1``. A row of scalp maps is one group.

Lightweight ``brainplot`` CLI
-----------------------------

The CLI provides four fast, zero-boilerplate inspection utilities:

.. code-block:: sh

   brainplot version
   brainplot check-env
   brainplot list-types
   brainplot inspect <data_path>
