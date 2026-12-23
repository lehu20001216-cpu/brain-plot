# Build the documentation

Python 3.10 or newer, from the repository root:

```sh
python -m pip install -e . -r docs/requirements.txt
python -m sphinx -W --keep-going -b html docs/manual docs/_build/html
```

Open `docs/_build/html/index.html` in a browser.

- `docs/quickstart` and `docs/figures` hold the examples. Each runs on its own, with the data of `bp.datasets`.
- `docs/manual/api.rst` lists the public functions. The build fails when one is missing there, when an example leads to
  no function, or when a link is broken.
- `docs/manual/quickstart`, `docs/manual/auto_examples` and `docs/manual/generated` are written by the build. Delete them and `docs/_build` to start over.
