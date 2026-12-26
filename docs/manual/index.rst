.. title:: brainplot

.. image:: _static/logo/brainplot.svg
   :alt: brainplot
   :class: only-light hero-wordmark

.. image:: _static/logo/brainplot-on-dark.svg
   :alt: brainplot
   :class: only-dark hero-wordmark

Figures of EEG for papers, from MNE objects, arrays and tables.

.. toctree::
   :hidden:

   Quickstart <quickstart/plot_quickstart>
   Tutorials <tutorial/index>
   Examples <auto_examples/index>
   API reference <api>

.. code-block:: bash

   python -m pip install git+https://github.com/lehu20001216-cpu/brain-plot

.. list-table::
   :class: home
   :widths: 50 50

   * - :doc:`Waveforms <tutorial/plot_10_waveforms>`

       .. image:: ../images/erp-regions.png
          :alt: ERP waveforms of four conditions at four regions
          :target: tutorial/plot_10_waveforms.html

     - :doc:`Scalp maps <tutorial/plot_20_topomaps>`

       .. image:: ../images/erp-maps.png
          :alt: Waveforms at PO8 beside scalp maps of four conditions
          :target: tutorial/plot_20_topomaps.html

   * - :doc:`Cluster tests <tutorial/plot_30_statistics>`

       .. image:: ../images/cluster-waves.png
          :alt: Four clusters, each with a scalp map and waveforms
          :target: tutorial/plot_30_statistics.html

     - :doc:`A whole figure <tutorial/plot_40_compose>`

       .. image:: ../images/whole-page.png
          :alt: Response times, ERP, maps, power and decoding in one figure
          :target: tutorial/plot_40_compose.html
