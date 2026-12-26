# Project rules (codex, agy)

- Talk to the user in Chinese, always (progress notes, questions, reports). Files for agents, code, comments and
  commit messages stay English.
- When a prompt hands you a task card or plan file, do exactly that and write only the files it names (code only
  when the file allows it). Do not commit, push or switch branches, and do not start other work.
- Otherwise, start of a session: read `_local/tutorial-site/HANDOFF.md` (state and next step; in
  the main checkout, not in git).
- Every new figure: open it in the chat for the user; give its full path as a footnote.

## Where things are written

Each fact has one place; other files link to it.

| Question | Place |
|---|---|
| What is done, what is next | `_local/tutorial-site/HANDOFF.md` |
| How a figure must look | `docs/rules.md` |
| Arguments and defaults | docstrings, `docs/manual/api.rst` |
| Why something was decided | `docs/adr/` |
| How to test, the commit hook | `docs/testing.md` |
| Install, first figure | `README.md`, `README.zh-CN.md` (same content) |
| How an agent makes a figure | `SKILL.md` (copy: `brain-plot/SKILL.md`, `python scripts/sync_skill_docs.py`), `brain-plot/references/` |
| Which files are read | `docs/UNIVERSAL_INGESTION_GUIDE.md` |
| Writing a plugin | `docs/REFERENCE_TO_PLUGIN_GUIDE.md`, `brain-plot/references/plugins.md` |
| Building the website | `docs/README.md` |
| What changed | `CHANGELOG.md` |

## Working here

- Read subject files through `bp.read_evokeds`, `bp.load` or `brainplot._readers.*`; no reader of your own. For `.set` the
  condition is the event at latency 0 (MNE joins multi-event epochs as `a/b`).
- `python -m brainplot._readers.besa_run convert` turns a BESA Statistics result into a folder of arrays
  (`brain-plot/references/cluster.md`).
- `tests/data/eeglab/` holds real EEGLAB-authored fixtures: read-only; regenerate with `make_eeglab_fixture.m`
  in MATLAB with EEGLAB 2025.0.0 (where they are: the handoff).
- Python = conda env `mne` (Python 3.12, MNE dev main; pyvistaqt pinned 0.12.0, as 0.13.1 renders black 3D screenshots).
  The oldest MNE supported is 1.7. MNE needs a writable `~/.mne`; in a sandbox set `_MNE_FAKE_HOME_DIR` to a temp dir.
- After a change of arguments or docstrings: `python scripts/build_stubs.py`, or the hook stops the commit.

## Hard rules
- Reuse existing helpers in the module; never copy a block that already exists.
- brainplot draws. It gets no new statistics or preprocessing (U2).
- An argument that MNE has takes MNE's name; an old name keeps working with `FutureWarning` (`docs/adr/0006-names-from-mne.md`).
- Examples in the manual use public functions only, with the data of `bp.datasets` (ERP CORE, cited).
- Subject data is read-only and never leaves the machine; no names of people in the repository.
- Do not trust "random noise" as the reason for a failed test: run it alone.
- Leave no junk: temp profiles, caches and scratch files go to the system temp dir, not the repo root.
