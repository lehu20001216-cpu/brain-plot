Quickstart
==========

Install from the repository root with ``python -m pip install -e .`` using the
same environment as your notebook kernel.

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
   bp.tfr.plot(d["tfr_right"], kind="power", picks=["C3"], unit="dB", ax=ax2)

Units, axes, and dataset provenance
-----------------------------------

* Pass **seconds**, not milliseconds: 300 ms is ``0.300``. Tick labels are in
  milliseconds by default; ``time_unit="s"`` switches display labels to seconds.
* Pass ``unit="uV"`` when supplying EEG NumPy arrays. MNE objects already store
  SI volts and seconds.
* Use ``with bp.theme("nature", palette="contrast"):`` to isolate brainplot
  style and palette overrides without touching ``matplotlib.rcParams``.
* Offline examples load ``examples/data/eegbci_real_fixture.npz`` via
  ``np.load(..., allow_pickle=False)`` (derived from PhysioNet EEGBCI v1.0.0,
  ODC-By 1.0 license; regenerate via ``python examples/build_real_eeg_fixture.py``).
* For declarative JSON publication specs, see :doc:`high_level`. For migrating
  legacy v3/v4.0 flat names, see :doc:`migration`.
