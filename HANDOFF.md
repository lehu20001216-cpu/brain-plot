# brain-plot — handoff (v5.0.0)

Start of every new session: read this file and `AGENTS.md`.

## Current Architecture (v5.0.0 Single-Track Minimal Core)

`brainplot` v5.0.0 converged onto a single-track in-process Python API with zero import-time side effects, native MNE / BIDS-EEG / universal ingestion, hard-gate figure QA, and a lightweight 4-command inspection CLI.

### Public Python API (`import brainplot as bp`)
- **Top-level verbs & objects**: `bp.plot`, `bp.load`, `bp.inspect`, `bp.mosaic`, `bp.theme`, `bp.house_context`, `bp.set_style`, `bp.ppt_context`, `bp.Display`, `bp.AnalysisBundle`, `bp.BrainPlotError`, `bp.check_env`.
- **8 Domain Namespaces** (pure module namespaces; call `bp.<domain>.plot(...)`):
  - Core backbone (4): `bp.erp` (`plot`, `joint`), `bp.topo` (`plot`, `template`, `common_sphere`, `shared_vmax`), `bp.tfr` (`plot` for power/ITC/PSD), `bp.microstate` (`plot` for `gfp`/`butterfly`/`ribbon`, `segment`, `state_colour`).
  - Plugin-tier / frozen-extension domains (4): `bp.decoding` (`plot`), `bp.stats` (`plot` for `paired`/`scatter`/`forest`/`cluster`/`conn`), `bp.source` (`plot` for `envelope`/`neuro_map`), `bp.behavior` (`plot`).
- **Supporting modules**: `brainplot.ingest` (`load_analysis`, `plot_loaded`), `brainplot.compute`, `brainplot.plugins`, `brainplot.ppt`, `brainplot.mosaic`, `brainplot._qa`, `brainplot._display`, `brainplot._style`, `brainplot._readers/*`, `brainplot._render/*`.
- **Removed in v5.0.0**: `brainplot/_spec/`, `brainplot/_worker.py`, `brainplot/_preset_style.py`, `deprecate_alias`, `CallableNamespaceModule`, all 54 legacy flat top-level aliases, and legacy plotting CLI subcommands. Pass `style="legacy"` (or `bp.house_context("legacy")`) to reproduce the v3.1.0 appearance.

### Lightweight CLI (`brainplot`)
Only 4 inspection and diagnostic commands exist:
- `brainplot version`
- `brainplot check-env`
- `brainplot list-types`
- `brainplot inspect <path>`

### Development, Testing & CI
- **Install dev dependencies**: `pip install -e ".[dev]"` (installs `ruff` and `pytest`).
- **Install full test/ingestion stack**: `pip install -e ".[eeglab,neuro,excel,dev]" eeglabio scikit-learn`
- **Run full regression suite**: `MPLBACKEND=Agg python -m pytest -q` (generate demo data first via `python examples/make_demo_data.py`).
- **Run lint, format, and Skill contract checks**:
  - `ruff check .`
  - `ruff format --check .`
  - `python scripts/sync_skill_docs.py --check`
  - `python scripts/check_skill_library_contract.py`
- **Local git pre-commit hook**: `git config core.hooksPath .githooks` (runs Ruff, Skill doc sync & contract checks, and rule-routed module tests on the staged snapshot; fails fast if `ruff` or `pytest` is missing).
- **CI workflow** (`.github/workflows/brainplot-package.yml`): `lint`, `linux` (Python 3.10 lower-bounds + 3.12 editable & wheel), `synthetic-regressions` (`python -m pytest -q`), `source-3d` (Xvfb + Mesa headless 3D), and `windows-conda`, with job-scoped pip caches on Ubuntu.

## Key Files

| File | Purpose |
|---|---|
| `brain-plot/SKILL.md` (synced with root `SKILL.md`) | Agent-facing skill router & workflow |
| `brain-plot/references/*.md` | Per-domain agent references (`erp.md`, `microstate.md`, `tfr.md`, `cluster.md`, `source.md`, `plugins.md`, `customize.md`, etc.) |
| `docs/rules.md` | Canonical house-style & layout rule list |
| `docs/testing.md` | Local & headless CI testing guide |
| `docs/manual/migration.rst` | v4-to-v5 API migration table |
| `brainplot/__init__.py` | Lazy PEP 562 public API exports |
| `brainplot/cli.py` | 4-command inspection/diagnostic CLI |
| `.githooks/pre-commit` | Staged-snapshot Ruff, Skill contract, and routed pytest gate |
| `.github/workflows/brainplot-package.yml` | GitHub Actions CI matrix |

## Preserved House-Style Decisions (do not regress)
- **ERP defaults**: `positive_up` default (`negative_up` opt-in); Lancet palette; left + bottom axes (`box`) in v4/v5 (`style="legacy"` available for v3.1.0 parity).
- **Paper figures**: condition names only in titles/legends (never sample size `N`); no electrode marks on standard maps; fixed physical canvas dimensions; PNG + editable SVG export (`validate_qa=True` hard-gate QA).
- **Microstate**: no `"GFP"` text label on butterfly panels (thick black line = GFP); low-GFP hatching opt-in (`hatch=True`).
- **Subject data**: read-only; never overwrite existing outputs; leave no scratch artifacts in repo root.
- **Cross-font testing**: Linux CI uses `Liberation Sans` / `DejaVu Sans` (no Arial); layout and pixel-parity assertions must hold cleanly without Arial (`tests/test_legacy_pixel_parity.py` enforces chromatic, achromatic ink, dark-ink overlay, and legend label-to-color parity on Linux, and strict 0% parity when Arial is installed).
