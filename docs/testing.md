# Testing brain-plot

Run these commands from the repository root in an isolated environment. All
plotting, ingestion, CLI, and hard-gate QA tests run on synthetic data and
checked-in fixtures; no external research recordings are needed.

```sh
python -m pip install -e ".[eeglab,neuro,excel,dev]" eeglabio scikit-learn
python examples/make_demo_data.py
```

## Full v5.0 Regression Suite

```sh
MPLBACKEND=Agg python -m pytest -q
```

To run targeted suites:

```sh
MPLBACKEND=Agg python -m pytest -q tests/test_lazy_imports_and_cli.py
MPLBACKEND=Agg python -m pytest -q tests/test_legacy_pixel_parity.py
MPLBACKEND=Agg python -m pytest -q tests/test_skill_contract_and_plugins.py
MPLBACKEND=Agg python -m pytest -q tests/test_hard_gate_qa.py
```

## Lint, Format & Skill Contract Checks

```sh
ruff check .
ruff format --check .
python scripts/sync_skill_docs.py --check
python scripts/check_skill_library_contract.py
```

## Source 3D & Neuroimaging (Xvfb / Headless Linux)

Install the `source` and `neuro` extras along with Mesa/Xvfb system libraries, then run:

```sh
python -m pip install -e ".[source,neuro,dev]" nibabel scikit-learn
PYVISTA_OFF_SCREEN=true LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg \
  xvfb-run -a -s "-screen 0 1280x960x24" \
  python -m pytest -q tests/test_ingest_mne_and_bids.py tests/test_wave3_mne_api.py
```

## Local Git Pre-Commit Hook

Enable the repository hook once per clone:

```sh
git config core.hooksPath .githooks
```

The hook validates staged `.md` files for control characters, runs `ruff check`
and `ruff format --check` on staged Python files, checks Skill-Library doc sync
and static contracts, and executes rule-routed test suites in an isolated staged
snapshot (failing fast if `ruff` or `pytest` is missing).

References: [PyVista installation and offscreen rendering](https://docs.pyvista.org/getting-started/installation),
[VTK runtime settings](https://docs.vtk.org/en/latest/advanced/runtime_settings.html), and
[MNE 3D backend selection](https://mne.tools/stable/generated/mne.viz.set_3d_backend.html).
