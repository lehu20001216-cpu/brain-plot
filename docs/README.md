# Build the EEG plotting guide

Use Python 3.10+ and run these commands from the repository root (a fresh virtual
environment is recommended). The documentation dependencies are separate from
the runtime package. Every figure page and gallery script runs during the build; none needs
recordings or dataset downloads.

```sh
python -m pip install -e . -r docs/requirements.txt
python -m sphinx -W --keep-going -b html docs/manual docs/_build/html
python -m sphinx -W --keep-going -b rinoh docs/manual docs/_build/pdf
```

- Open `docs/_build/html/index.html` for the HTML guide, runnable examples and
  notebooks. To serve it locally: `python -m http.server 8000 --directory docs/_build/html`.
- Open `docs/_build/pdf/brain-plot-eeg-guide.pdf` for the regenerated PDF;
  [a built copy](brain-plot-eeg-guide.pdf) is included in this repository.
  The PDF uses rinohtype. No LaTeX installation is required.
- To force a full rebuild, delete `docs/_build`, `docs/manual/gallery` and `docs/manual/figures`
  (generated files only) and rerun both commands. Edit the sources in
  `docs/manual` and `docs/gallery_examples`, not the generated gallery.

Build tooling references: [Sphinx-Gallery configuration](https://sphinx-gallery.github.io/stable/configuration.html)
and [rinohtype's Sphinx builder](https://www.mos6581.org/rinohtype/main/sphinx.html).
