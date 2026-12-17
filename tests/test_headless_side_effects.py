"""Regression tests for headless side-effect removal, ContextVar provenance isolation, and lazy _readers imports."""

from __future__ import annotations

import ast
import contextvars
import json
import subprocess
import sys
import threading
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest

from brainplot import _provenance as provenance
from brainplot._spec import erp as ep

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_DIR = REPO_ROOT / "brainplot" / "_spec"
EXCLUDED_SPEC_FILES = {"erp_image.py"}


def _run_python_json(code: str, *, cwd: Path | None = None) -> dict:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout)


def test_spec_modules_have_no_matplotlib_use_or_global_rcparams_mutation() -> None:
    """AST check: _spec modules (excluding erp_image.py) must not call matplotlib.use or mutate plt.rcParams."""
    spec_files = sorted(p for p in SPEC_DIR.glob("*.py") if p.name not in EXCLUDED_SPEC_FILES)
    assert spec_files, "Expected brainplot/_spec/*.py files"

    violations: list[str] = []
    for path in spec_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    node.func.attr == "use"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "matplotlib"
                ):
                    violations.append(f"{path.name}:{node.lineno}: matplotlib.use(...)")
                if (
                    node.func.attr == "update"
                    and isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "rcParams"
                ):
                    violations.append(f"{path.name}:{node.lineno}: rcParams.update(...)")
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Subscript)
                        and isinstance(target.value, ast.Attribute)
                        and target.value.attr == "rcParams"
                    ):
                        violations.append(f"{path.name}:{node.lineno}: rcParams[...] = ...")

    assert not violations, "Global Matplotlib side effects found:\n" + "\n".join(violations)


def test_importing_spec_modules_does_not_switch_backend_or_mutate_rcparams() -> None:
    """Fresh subprocess check: importing _spec modules never calls matplotlib.use or alters rcParams."""
    mod_names = sorted(
        p.stem for p in SPEC_DIR.glob("*.py") if p.name not in EXCLUDED_SPEC_FILES and p.name != "__init__.py"
    )
    code = f"""
import importlib, json, sys, types
import matplotlib

sentinel_lw = 3.14159
sentinel_fs = 17.5
matplotlib.rcParams["axes.linewidth"] = sentinel_lw
matplotlib.rcParams["font.size"] = sentinel_fs

use_calls = []
orig_use = matplotlib.use
def guarded_use(*args, **kwargs):
    use_calls.append((args, kwargs))
    return orig_use(*args, **kwargs)
matplotlib.use = guarded_use

# Stub optional pyvista so brainplot._spec.source can be imported even in headless envs without pyvista.
if "pyvista" not in sys.modules:
    sys.modules["pyvista"] = types.SimpleNamespace(OFF_SCREEN=True)

for name in {mod_names!r}:
    importlib.import_module(f"brainplot._spec.{{name}}")

print(json.dumps({{
    "use_calls": len(use_calls),
    "lw": matplotlib.rcParams["axes.linewidth"],
    "fs": matplotlib.rcParams["font.size"],
}}))
"""
    data = _run_python_json(code)
    assert data["use_calls"] == 0, f"matplotlib.use was called {data['use_calls']} times during _spec imports"
    assert data["lw"] == pytest.approx(3.14159)
    assert data["fs"] == pytest.approx(17.5)


def test_spec_erp_plot_and_explore_do_not_mutate_global_rcparams(tmp_path: Path) -> None:
    """Calling _spec.erp.plot / explore must restore global plt.rcParams via rc_context."""
    ch_names = ["Fz", "Cz", "Pz", "Oz", "F3", "F4", "C3", "C4", "P3", "P4"]
    sfreq = 200.0
    times = np.arange(-0.2, 0.6 + 1 / sfreq, 1 / sfreq)
    info = mne.create_info(ch_names, sfreq, "eeg")
    montage = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"
    info.set_montage(mne.channels.make_standard_montage(montage))

    data_dir = tmp_path / "study_rc"
    gdir = data_dir / "G1"
    gdir.mkdir(parents=True)
    rng = np.random.default_rng(42)
    p3 = np.exp(-(((times - 0.35) / 0.08) ** 2))
    for s in range(2):
        evokeds = []
        for cond, amp in (("std", 2e-6), ("tgt", 5e-6)):
            sig = amp * p3[None, :] + rng.normal(0, 0.2e-6, (len(ch_names), len(times)))
            evokeds.append(mne.EvokedArray(sig, info, tmin=times[0], comment=cond, nave=20))
        mne.write_evokeds(gdir / f"s{s + 1:02d}-ave.fif", evokeds, overwrite=True)

    spec_plot = {
        "data": str(data_dir),
        "conditions": {"std": "Standard", "tgt": "Target"},
        "kind": "erp",
        "channels": ["Cz"],
        "xlim_ms": [-100, 500],
        "formats": ["png"],
    }
    spec_explore = {
        "data": str(data_dir),
        "conditions": {"std": "Standard", "tgt": "Target"},
        "channels": [["F3", "Fz", "F4"], ["C3", "Cz", "C4"], ["P3", "Pz", "P4"]],
        "xlim_ms": [-100, 500],
        "formats": ["png"],
    }

    with plt.rc_context({"axes.linewidth": 2.75, "font.size": 14.5, "font.sans-serif": ["DejaVu Sans"]}):
        ep.plot(spec_plot)
        assert plt.rcParams["axes.linewidth"] == pytest.approx(2.75)
        assert plt.rcParams["font.size"] == pytest.approx(14.5)
        assert plt.rcParams["font.sans-serif"] == ["DejaVu Sans"]

        ep.explore({**spec_explore, "style": "legacy"})
        assert plt.rcParams["axes.linewidth"] == pytest.approx(2.75)
        assert plt.rcParams["font.size"] == pytest.approx(14.5)
        assert plt.rcParams["font.sans-serif"] == ["DejaVu Sans"]


def test_readers_package_defers_heavy_optional_dependencies() -> None:
    """Importing brainplot._readers must not eagerly import mne, scipy, h5py, pandas, or matplotlib."""
    code = """
import json, sys
import brainplot._readers as readers

loaded_before = sorted(sys.modules)
exported_dir = dir(readers)
all_exports = list(readers.__all__)

# Lazy access still resolves expected symbols
bundle_cls = readers.AnalysisBundle
err_cls = readers.IngestionValidationError
read_besa_fn = readers.read_besa

missing_attr_raised = False
try:
    getattr(readers, "definitely_not_a_real_reader")
except AttributeError:
    missing_attr_raised = True

print(json.dumps({
    "loaded_before": loaded_before,
    "missing_from_dir": [name for name in all_exports if name not in exported_dir],
    "bundle_is_type": isinstance(bundle_cls, type),
    "err_is_exception": issubclass(err_cls, Exception),
    "read_besa_callable": callable(read_besa_fn),
    "missing_attr_raised": missing_attr_raised,
}))
"""
    data = _run_python_json(code)
    loaded = set(data["loaded_before"])
    forbidden = ("mne", "scipy", "h5py", "pandas", "matplotlib")
    leaked = [mod for mod in forbidden if mod in loaded or any(m.startswith(mod + ".") for m in loaded)]
    assert not leaked, f"brainplot._readers eagerly imported heavy modules: {leaked}"
    assert data["missing_from_dir"] == []
    assert data["bundle_is_type"] is True
    assert data["err_is_exception"] is True
    assert data["read_besa_callable"] is True
    assert data["missing_attr_raised"] is True


def test_imports_path_helpers_and_in_memory_figures_create_zero_directories(tmp_path: Path) -> None:
    """Importing modules, computing paths, and creating in-memory figures must not create any directories."""
    code = f"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

import brainplot as bp
import brainplot._provenance as prov
import brainplot._readers
import brainplot._spec.erp as ep

work = Path({str(tmp_path)!r})
_ = ep.out_root({{"data": str(work / "study")}})
_ = ep.versioned(work / "would_be_created", "fig_stem")

info = mne.create_info(["Fz", "Cz", "Pz"], 200.0, "eeg")
times = np.arange(-0.1, 0.4, 1 / 200.0)
evoked = mne.EvokedArray(np.zeros((3, len(times))), info, tmin=-0.1, comment="cond")
disp = bp.erp.plot(evoked, picks=["Cz"])
plt.close(disp.fig)

entries = sorted(str(p.relative_to(work)) for p in work.rglob("*"))
print(json.dumps({{"entries": entries}}))
"""
    data = _run_python_json(code, cwd=tmp_path)
    assert data["entries"] == [], f"Unexpected filesystem side effects created: {data['entries']}"


def test_provenance_contextvar_isolation_across_contexts_and_threads(tmp_path: Path) -> None:
    """_provenance state must be isolated per ContextVar context and per thread."""
    dir_a = tmp_path / "ctx_a"
    dir_b = tmp_path / "ctx_b"
    dir_c = tmp_path / "ctx_c"
    file_a = tmp_path / "a.bin"
    file_b = tmp_path / "b.bin"
    file_c = tmp_path / "c.bin"
    file_a.write_bytes(b"payload-a")
    file_b.write_bytes(b"payload-b")
    file_c.write_bytes(b"payload-c")

    # 1. ContextVar copy_context isolation
    with provenance.scoped_provenance(dir_a):
        d_a = provenance.digest(file_a)
        assert provenance._ACTIVE_INDEX_PATH == dir_a / "digest_index.json"
        assert str(file_a.resolve()) in provenance._ACTIVE_INDEX_DATA

        def _child_context() -> tuple[Path | None, str]:
            provenance.use_digest_index(dir_b)
            d_b = provenance.digest(file_b)
            provenance.flush_digest_index()
            return provenance._ACTIVE_INDEX_PATH, d_b

        child_path, d_b = contextvars.copy_context().run(_child_context)
        assert child_path == dir_b / "digest_index.json"
        assert (dir_b / "digest_index.json").is_file()

        # Parent context must remain completely unaffected by child context mutations
        assert provenance._ACTIVE_INDEX_PATH == dir_a / "digest_index.json"
        assert str(file_a.resolve()) in provenance._ACTIVE_INDEX_DATA
        assert str(file_b.resolve()) not in provenance._ACTIVE_INDEX_DATA
        assert d_a != d_b

        # Nested scoped_provenance restores cleanly
        with provenance.scoped_provenance(dir_c) as scoped_path:
            assert scoped_path == dir_c / "digest_index.json"
            provenance.digest(file_c)
        assert (dir_c / "digest_index.json").is_file()
        assert provenance._ACTIVE_INDEX_PATH == dir_a / "digest_index.json"
        assert str(file_c.resolve()) not in provenance._ACTIVE_INDEX_DATA

    # 2. Thread isolation
    dir_t1 = tmp_path / "thread_1"
    dir_t2 = tmp_path / "thread_2"
    barrier = threading.Barrier(2)
    results: dict[str, dict] = {}
    errors: list[BaseException] = []

    def _worker(name: str, cache_dir: Path, target: Path) -> None:
        try:
            provenance.use_digest_index(cache_dir)
            provenance.digest(target)
            barrier.wait(timeout=5.0)
            active_path = provenance._ACTIVE_INDEX_PATH
            active_keys = set(provenance._ACTIVE_INDEX_DATA.keys())
            provenance.flush_digest_index()
            results[name] = {"path": active_path, "keys": active_keys}
        except BaseException as exc:  # pragma: no cover - diagnostic capture
            errors.append(exc)

    t1 = threading.Thread(target=_worker, args=("t1", dir_t1, file_a))
    t2 = threading.Thread(target=_worker, args=("t2", dir_t2, file_b))
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)

    assert not errors, f"Worker thread failed: {errors}"
    assert results["t1"]["path"] == dir_t1 / "digest_index.json"
    assert results["t2"]["path"] == dir_t2 / "digest_index.json"
    assert results["t1"]["keys"] == {str(file_a.resolve())}
    assert results["t2"]["keys"] == {str(file_b.resolve())}
    assert (dir_t1 / "digest_index.json").is_file()
    assert (dir_t2 / "digest_index.json").is_file()
