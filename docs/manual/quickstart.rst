Quickstart
==========

Install from the repository root with ``python -m pip install -e .`` using the
same environment as your notebook kernel.

Create and save an ERP figure
-----------------------------

Pass a NumPy array or an MNE object directly. This example creates a synthetic
waveform without downloading EEG recordings:

.. code-block:: python

   import numpy as np
   import matplotlib.pyplot as plt
   import brainplot as bp

   times = np.linspace(-0.2, 0.6, 201)  # seconds
   erp_uv = 4 * np.exp(-0.5 * ((times - 0.32) / 0.065) ** 2)

   fig, ax = plt.subplots(figsize=(6, 2.7), layout="constrained")
   bp.plot_erp_waveform(
       erp_uv, times=times, unit="uV", ax=ax,
       windows=[(0.25, 0.40, "P3")],
   )
   ax.set_title("Synthetic P3")
   fig.savefig("synthetic-p3.png", dpi=300)

Units, axes, and inputs
-----------------------

* Pass **seconds**, not milliseconds: 300 ms is ``0.300``. This includes time
  vectors, topomap centers, and time-window widths. Tick labels are in
  milliseconds by default; ``time_unit="s"`` changes the time-series display
  to seconds. The plotted coordinates stay in seconds. An ERP trace that
  spans zero uses the spec's cross-axis convention.
* Pass ``unit="uV"`` if your EEG arrays are already in microvolts. MNE EEG
  objects provide seconds and volts; do not pass an overriding time vector.
  No resampling or preprocessing is performed.
* Use ``ax=`` for an existing panel. The functions return the target Axes,
  except ``plot_topomap_row``, which accepts ``axes=`` and returns a Figure.
  For topomap rows, TFR maps and cluster rasters, pass a separate ``cax=`` if
  you want a colorbar. The plotters do not change the global Matplotlib
  backend or rcParams.
* Power and ITC values must be computed before calling ``plot_tfr``. Likewise,
  a cluster raster visualizes existing statistics and an optional supplied
  Boolean mask; it does not determine significance.

Pick an example
---------------

Start with the :doc:`synthetic examples <gallery/index>` for all seven plotters.
For complete figures from JSON or a dict, see
:doc:`the high-level spec interface <high_level>`.
