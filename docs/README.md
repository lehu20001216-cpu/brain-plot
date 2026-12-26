# Build the documentation

From the repository root with Python 3.12, install the dependencies once:

```sh
python -m pip install -e ".[source,neuro]" scikit-learn -r docs/requirements.txt
python -c "import mne; mne.datasets.fetch_fsaverage()"
```

Build both formats with `python docs/build_pdf.py`. Open `docs/_build/html/index.html`
or `docs/_build/brainplot.pdf`. The first run downloads headless Chromium.
The PDF prints the tutorials and API from the site, omitting the example gallery and source listings.

For HTML alone run `python -m sphinx -W --keep-going -b html docs/manual docs/_build/html`.
After a fresh HTML build, `python docs/build_pdf.py --from-html` prints it without rerunning examples.

Edit tutorials in `docs/tutorial`, examples in `docs/quickstart` and `docs/figures`,
and the API list in `docs/manual/api.rst`. To start clean, remove only `docs/_build`
and the generated `quickstart`, `tutorial`, `auto_examples` and `generated` folders **under `docs/manual`**.

Pull requests build both formats and attach the PDF. Only a manual run of the
Documentation workflow deploys the site. Select GitHub Actions as the Pages source before deployment.
