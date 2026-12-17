# Project rules (codex, agy)

- Talk to the user in Chinese, always (progress notes, questions, reports). Files for agents, code, comments and
  commit messages stay English.
- When a prompt hands you a task card or plan file, do exactly that and write only the files it names (code only
  when the file allows it). Do not commit, push or switch branches, and do not start other work.
- Otherwise, start of a session: read `HANDOFF.md` (the Next section).
- Every new figure: open it in the chat for the user; give its full path as a footnote.

## Map
- Skill router: `brain-plot/SKILL.md`; per-module docs: `brain-plot/references/*.md`; the only rule list: `docs/rules.md`.
- Run the test for the module you touched.
- CI synthetic regression suite (all non-3D modules; `test_source` remains separate for 3D-capable environments):
  `python tests/check_suite.py --exclude test_source`
- 3D source localization check: `python tests/test_source.py` locally, or on headless Linux (matching CI):
  `PYVISTA_OFF_SCREEN=true LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a -s "-screen 0 1280x960x24" python tests/test_source.py --egl`
- Core visual pixel parity check matching CI: `python tests/check_core_pixel_parity.py --git-base HEAD~1`
- Lint and format checks matching CI: `ruff check .` and `ruff format --check .` (install with `pip install -e ".[dev]"`).
- Enable local git hooks once per clone: `git config core.hooksPath .githooks` (runs Ruff, `scripts/sync_skill_docs.py --check`, `scripts/check_skill_library_contract.py`, and mapped module tests against an isolated staged snapshot with `PYTHONPATH` prepended, auto-generates demo data in the snapshot when `test_brainplot_api.py` is scheduled, and maps `scripts/build_blind_review_bundle.py`, `scripts/sync_skill_docs.py`, `scripts/check_skill_library_contract.py`, and `brainplot/_render/*.py` to their suites).
- Subject inputs are `*-epo.fif`, `*-ave.fif` or epoched EEGLAB `*.set` (+ `.fdt`). Read them only through `brainplot._spec.erp.read_epochs_any`,
  `read_info_any` and `is_epochs` (or universal `brainplot.load` / `brainplot.ingest`); never call `mne.read_epochs` / `mne.io.read_info` on a subject file. For `.set` the condition is the
  event at latency 0 (MNE joins multi-event epochs as `a/b`), and baseline / filter are `None` (captions say "not recorded").
- `brainplot._spec.cluster` reads a run folder; `brainplot._readers.besa_run` (`python -m brainplot._readers.besa_run convert`) builds one from a BESA Statistics result (test: `tests/test_besa.py`).
- `tests/data/eeglab/` holds real EEGLAB-authored fixtures: read-only; regenerate with `make_eeglab_fixture.m`
  (`D:\1\application\matlab_eeglab\bin\matlab.exe -batch "run('<path>')"`, EEGLAB in `D:\1\application\eeglab\eeglab2025.0.0`).
- Python = conda env `mne` (Python 3.12, MNE dev main; pyvistaqt pinned 0.12.0 — 0.13.1 renders black 3D screenshots). MNE needs a writable `~/.mne`; in a sandbox set `_MNE_FAKE_HOME_DIR` to a temp dir.

## Hard rules
- Reuse existing helpers in the module; never copy a block that already exists. Keep the house style
  (`docs/rules.md`) — e.g. ERP default `positive_up` (`negative_up` opt-in), left/bottom axes in v4 (explicit cross axes supported).
- Subject data (`D:\…\derivatives\…`) is read-only. Outputs go to `brain_plot_<data folder>/` next to the data,
  never over an existing file (re-renders get `_vNN+1`).
- Leave no junk: temp profiles, caches and scratch files go to the system temp dir, not the repo root.
