Quickstart
==========

Install from the repository root with ``python -m pip install -e .`` using the
same environment as your notebook kernel.

Direct MNE-style plotting with ``Display``
------------------------------------------

Pass an MNE object (``Evoked``, ``Epochs``, ``AverageTFR``, ``Spectrum``,
``SourceEstimate``), NumPy array, or ``pandas.DataFrame`` directly to top-level
functions. They render in-process and return a lightweight :class:`brainplot.Display`
object supporting fluent chaining and multi-format export:

.. code-block:: python

   import numpy as np
   import brainplot as bp

   times = np.linspace(-0.2, 0.6, 201)  # seconds
   erp_uv = 4.0 * np.exp(-0.5 * ((times - 0.32) / 0.065) ** 2)

   with bp.theme("nature", palette="contrast"):
       disp = bp.erp(erp_uv, times=times, unit="uV")
       disp.add_window(0.25, 0.40, label="P3").caption("Synthetic P3 response")
       disp.save("synthetic-p3.png", dpi=600)

Axes-level composition (``ax=``)
--------------------------------

Every modality also provides an Axes-level primitive (``bp.plot_*``) that draws
into an existing Matplotlib ``Axes`` without mutating global ``rcParams``:

.. code-block:: python

   import matplotlib.pyplot as plt
   import brainplot as bp

   fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained")
   bp.plot_erp_waveform(erp_uv, times=times, unit="uV", ax=ax1, windows=[(0.25, 0.40, "P3")])
   bp.plot_psd(np.linspace(1, 40, 80), np.exp(-np.linspace(1, 40, 80) / 10), bands=True, ax=ax2)

Units, axes, and inputs
-----------------------

* Pass **seconds**, not milliseconds: 300 ms is ``0.300``. Tick labels are in
  milliseconds by default; ``time_unit="s"`` switches display labels to seconds.
* Pass ``unit="uV"`` when supplying EEG NumPy arrays. MNE objects already use
  SI volts and seconds.
* Use ``with bp.theme("nature", palette="contrast"):`` to isolate brainplot
  style and palette overrides without touching ``matplotlib.rcParams``.
* For complete publication figures from a JSON spec or spec ``dict``, see
  :doc:`the high-level spec interface <high_level>`.
