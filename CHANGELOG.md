# Changelog

## 3.1.0

- Added the composable in-memory EEG API: ERP waveform, single/row topography,
  butterfly, GFP, TFR/ITC and cluster raster. Input time is in seconds; the
  default display is milliseconds. The API does not change the global
  Matplotlib backend or rcParams.
- Added the API reference, seven synthetic examples, an ERP style comparison,
  and reproducible Sphinx HTML and rinohtype PDF builds.
- Included slide sizing, named microstate identities and group labels, paired
  differences, and figure provenance from the previously merged local-feature
  work. The old helper module forwards to the canonical package with a
  deprecation warning. Original spec and CLI calls remain supported.
- Documented the Linux source-render test with Xvfb or VTK/EGL.
