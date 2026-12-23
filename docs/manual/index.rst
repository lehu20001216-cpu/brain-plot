brain-plot: EEG Plotting Guide
==============================

``brainplot`` is a publication-ready EEG and cognitive neuroscience plotting
library built around a 3-line universal researcher workflow (``bp.load``,
``bp.inspect``, ``bp.plot(bundle)``) across six analysis ecosystems (**Cartool**,
**FieldTrip**, **EEGLAB**, **BESA**, **MNE**, and tidy **tabular** exports),
eight clean domain namespaces (``bp.erp``, ``bp.tfr``, ``bp.topo``,
``bp.microstate``, ``bp.decoding``, ``bp.stats``, ``bp.source``,
``bp.behavior``, ``bp.eye``), a trimmed last-mile derived compute layer (``bp.compute``),
three publication style presets (``brain-paper``, ``seaborn-paper``,
``fieldtrip``), free-aspect PPT presentation mode (``bp.ppt``) with Slide 14 /
Slide 15 microstate plugins (``bp.plugins``), and a unified ``brainplot`` CLI.

The figure pages show **ERP CORE** (Kappenman et al., 2021, *NeuroImage*, 225,
117465; https://osf.io/thsqg/; CC BY 4.0). The other pages show 64-channel human
EEG recordings from the **PhysioNet EEG Motor Movement/Imagery Dataset
(EEGBCI v1.0.0)** (Schalk et al., 2004; ODC-By 1.0 license).

.. toctree::
   :maxdepth: 2

   figures/index
   quickstart
   api
   gallery/index
   high_level
   migration
