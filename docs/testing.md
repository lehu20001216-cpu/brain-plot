# Testing

Run everything from the repository root. The tests need no recordings of your own.

```sh
python -m pip install -e ".[eeglab,neuro,excel,dev]" eeglabio scikit-learn pycrostates
python examples/make_demo_data.py
git config core.hooksPath .githooks
```

| When | What runs | Command |
|---|---|---|
| While editing | the tests of the module | `python -m pytest -q tests/<file>.py` |
| Each commit, at most 2 minutes | the hook, below | `git commit` |
| Before a release or a push, and in CI | every test | `python -m pytest -q` |

Set `MPLBACKEND=Agg` where there is no display.

## The hook

`.githooks/pre-commit` works on a copy of the staged files. It runs Ruff, `scripts/sync_skill_docs.py --check` and
`scripts/check_skill_library_contract.py`, then tests in this order, in four parts at once:

1. the tests of wrong numbers and wrong input (`DATA_TESTS`);
2. the baseline pictures of the pages concerned;
3. the staged test files;
4. the tests of the staged modules (`EXPLICIT_TEST_MAP`; a new module names its tests there).

When the time is up it starts no more tests and names those it left out. A failed test stops the commit; a test left out
does not, so run every test before a release.

`@pytest.mark.slow` keeps a test out of the hook. It is for a test of many figures or of more than ten seconds.

## Baseline pictures

`tests/test_figure_baselines.py` compares each figure of the manual with `tests/baseline/figures`. For a wanted change run
`python tests/test_figure_baselines.py`, look at each picture that git shows as changed, and restore the others.

## Source figures on Linux without a display

```sh
python -m pip install -e ".[source,neuro,dev]"
PYVISTA_OFF_SCREEN=true LIBGL_ALWAYS_SOFTWARE=1 MPLBACKEND=Agg \
  xvfb-run -a -s "-screen 0 1280x960x24" \
  python -m pytest -q tests/test_ingest_mne_and_bids.py tests/test_wave3_mne_api.py
```

It needs Xvfb and Mesa; `.github/workflows/brainplot-package.yml` lists the packages.
