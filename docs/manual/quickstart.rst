Quickstart
==========

Install from the repository root with ``python -m pip install -e .`` using the
same environment as your notebook kernel.

3-line universal researcher workflow
------------------------------------

Inspect and load analysis outputs from all six supported ecosystems
(**Cartool**, **FieldTrip**, **EEGLAB**, **BESA**, **MNE**, and tidy
**tabular** CSV/TSV/Excel exports) through the single universal ingestion entry
point (:func:`brainplot.inspect` and :func:`brainplot.load` /
:func:`brainplot.ingest`), optionally run deterministic, idempotent last-mile
derived compute (:mod:`brainplot.compute`), and plot directly with
:func:`brainplot.plot`:

.. code-block:: python

   import brainplot as bp

   info = bp.inspect("path/to/cartool_or_fieldtrip_or_eeglab_or_besa_or_mne_or_csv")
   bundle = bp.load("path/to/cartool_or_fieldtrip_or_eeglab_or_besa_or_mne_or_csv")
   # Optional last-mile compute (idempotent with provenance):
   # templates = bp.load("path/to/templates.eph")
   # res = bp.compute.backfit_microstates(bundle.waveforms, templates.data, sfreq=bundle.sfreq)
   bp.plot(bundle).save("figure.png", dpi=600)

Groups of people
----------------

:func:`brainplot.read_evokeds` reads everybody's averages into one table, a row per person and condition. Say who is
in which group in the code, in the path, or with a file:

.. code-block:: python

   t = bp.read_evokeds("evoked/", groups={"HC": range(1, 23), "MCI": range(23, 43), "AD": ["sub-43", "sub-44"]})
   t = bp.read_evokeds("data/{group}/{subject}-ave.fif")
   t = bp.read_evokeds("evoked/", groups="participants.tsv")

Figures take the table and the names of its columns, like those of behaviour:

.. code-block:: python

   bp.erp.waveform(t, picks="Pz", hue="condition", split="group")
   bp.erp.waveform(t, picks="Pz", hue="group", condition="Target", band="ci95")
   bp.topo.topomap(t, window=(0.3, 0.4), split=("group", "condition"))
   bp.erp.waveform(bp.difference(t, condition=("Target", "Standard")), picks="Pz", hue="group")

``band="ci95"`` is the interval over people; ``within="condition"`` takes the differences between people out of it.
Averages in memory need no table: ``bp.erp.waveform({"HC": [evoked, ...], "AD": [...]}, picks="Pz")``.

Unified ``brainplot`` CLI
-------------------------

Environment verification, supported plot types, and universal data inspection
run through the lightweight 4-command ``brainplot`` CLI:

.. code-block:: sh

   brainplot version
   brainplot check-env
   brainplot list-types
   brainplot inspect path/to/bids_or_mne_or_eeg_folder

ERP Joint Butterfly + Peak Topomaps (``bp.erp.butterfly_topomap``)
------------------------------------------------------------------

Render a publication-grade joint figure combining a GFP-highlighted butterfly
waveform with auto-detected (or explicit ``times=``) scalp topomaps, callout
leader lines, and a shared calibrated colorbar:

.. code-block:: python

   import brainplot as bp

   disp = bp.erp.butterfly_topomap(evoked)                       # auto-detect top GFP peaks
   disp = bp.plot(evoked, kind="butterfly_topomap", times=[0.12, 0.30, 0.45])
   disp.save("erp_joint.png", dpi=600)

PPT presentation mode & Slide 14 / 15 plugins
---------------------------------------------

Switch any figure or composite plugin to free-aspect PowerPoint presentation
mode via :mod:`brainplot.ppt` (named presets ``"16:9"``, ``"4:3"``,
``"half_slide"``, ``"wide_banner"``, ``"square_card"``, or custom dimensions
with automatic Strategy B typography/stroke scaling and transparent or
dark-slide ink). Two built-in multi-approach microstate comparison plugins
implement Slide 14 (``templates_gfp``) and Slide 15
(``templates_ribbon_share``) via :mod:`brainplot.plugins`:

.. code-block:: python

   import brainplot as bp

   data = bp.plugins.build_demo_approach_data_from_eegbci()
   fig = bp.plugins.render_plugin(
       "templates_gfp",  # Slide 14; or "templates_ribbon_share" (Slide 15)
       data,
       ppt={"size": "16:9", "transparent": True},
   )
   bp.ppt.save_ppt_figure(fig, "slide14_microstates.png", dpi=300)

Polymorphic ``bp.plot()`` and domain namespaces
-----------------------------------------------

Pass an MNE object (``Evoked``, ``Epochs``, ``AverageTFR``, ``Spectrum``,
``SourceEstimate``), NumPy array, or ``pandas.DataFrame`` directly to
:func:`brainplot.plot` or to a domain namespace (``bp.erp``, ``bp.tfr``,
``bp.topo``, ``bp.microstate``, ``bp.decoding``, ``bp.stats``, ``bp.source``,
``bp.behavior``). Direct calls render in-process and return a lightweight
:class:`brainplot.Display` handle supporting fluent chaining and multi-format
export:

.. code-block:: python

   import brainplot as bp
   from examples.real_eeg_data import load_real_eeg_fixture

   d = load_real_eeg_fixture()

   with bp.theme("nature", palette="contrast"):
       # Polymorphic auto-dispatch by MNE object type
       disp = bp.plot({"Rest": d["ev_rest"], "Left Imagery": d["ev_left"]}, picks=["Pz", "CPz"], band="se")
       disp.add_window(0.30, 0.45, label="P3").caption("PhysioNet EEGBCI cue-evoked ERP")
       disp.save("eegbci-p3.png", dpi=600)

Domain-organized plotting with ``kind=``
----------------------------------------

Use domain namespaces when you want explicit control over ``kind=`` or custom
multi-panel Matplotlib layouts via ``ax=`` (without mutating global
``matplotlib.rcParams``):

.. code-block:: python

   import matplotlib.pyplot as plt
   import brainplot as bp

   fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained")
   bp.erp.plot({"Rest": d["ev_rest"], "Left": d["ev_left"]}, kind="waveform", picks=["Pz"], ax=ax1)
   bp.tfr.plot(d["tfr_right"], kind="tfr", picks=["C3"], unit="dB", ax=ax2)

Units, style presets, and dataset provenance
--------------------------------------------

* Pass **seconds**, not milliseconds: 300 ms is ``0.300``. Tick labels are in
  milliseconds by default (with no ``-0`` negative-zero ticks); ``time_unit="s"``
  switches display labels to seconds.
* Pass ``unit="uV"`` when supplying EEG NumPy arrays. MNE objects already store
  SI volts and seconds.
* Three publication style presets are selectable via ``bp.theme(...)``,
  ``bp.set_style(...)``, or ``bp.house_context(...)``:

  * ``brain-paper`` (alias ``default``) — print-safe Okabe-Ito 6-color palette,
    cool charcoal ink/slate spine hierarchy (``tone="cool"``; selectable
    ``"warm"`` or ``"black"``), Nature 170 mm max height cap, ``RdBu_r``
    diverging colormap, bold lowercase panel labels (``panel_label_case="lower"``,
    selectable ``"upper"``), and positive-up ERP polarity (``polarity="positive_up"``,
    selectable ``"negative_up"`` or ``invert_y=True``).
  * ``seaborn-paper`` (alias ``seaborn``) — Seaborn ``colorblind`` palette,
    ``coolwarm`` diverging colormap, 8.0 / 7.5 pt typography, outward ticks,
    and crisp ``#262626`` spines.
  * ``fieldtrip`` (alias ``fieldtrip-classic``) — ``okabe_ito`` palette,
    ``viridis`` TFR/topomap colormap with white dashed zero line, no topomap
    sensor dots, and subtle gridlines on curve/statistical axes only.

* Multi-condition ERP/PSD plots with ``k >= 4`` series automatically enable
  color + dash redundancy; microstate
  segmentation bars render as clean solid blocks by default and overlay hatches
  when ``accessible=True`` (or ``grayscale=True`` / ``hatch=True``) is set.
* Offline examples load ``examples/data/eegbci_real_fixture.npz`` via
  ``np.load(..., allow_pickle=False)`` (derived from PhysioNet EEGBCI v1.0.0,
  ODC-By 1.0 license; regenerate via ``python examples/build_real_eeg_fixture.py``).
* For the high-level ergonomic API and ``bp.mosaic`` composition, see
  :doc:`high_level`. For migrating legacy v3/v4.0 flat names, see
  :doc:`migration`.
