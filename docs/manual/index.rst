brain-plot: EEG Plotting Guide
==============================

``brainplot`` is a publication-ready EEG and cognitive neuroscience plotting
library organized into clean domain namespaces (``bp.erp``, ``bp.tfr``,
``bp.topo``, ``bp.microstate``, ``bp.decoding``, ``bp.stats``, ``bp.source``,
``bp.behavior``) plus a polymorphic top-level ``bp.plot()`` dispatcher, all
sharing one house style.

All figures in this guide are generated from real open-source 64-channel human
EEG recordings from the **PhysioNet EEG Motor Movement/Imagery Dataset
(EEGBCI v1.0.0)** (Schalk et al., 2004; ODC-By 1.0 license).

.. toctree::
   :maxdepth: 2

   quickstart
   api
   gallery/index
   high_level
   migration
