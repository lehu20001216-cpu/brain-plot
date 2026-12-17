"""Regression tests for PEP 562 lazy imports and in-process CLI spec execution."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


def _run_python_json(code: str) -> dict:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout)


@pytest.mark.parametrize(
    "snippet",
    [
        "import brainplot",
        "import brainplot.cli",
        "import brainplot._style",
        "import brainplot.cli; assert brainplot.cli.main(['version']) == 0",
    ],
)
def test_lightweight_imports_and_cli_version_defer_heavy_modules(snippet: str) -> None:
    forbidden = (
        "scipy",
        "scipy.signal",
        "scipy.cluster.hierarchy",
        "matplotlib",
        "matplotlib.axes",
        "mpl_toolkits.mplot3d",
        "brainplot.compute",
        "brainplot.plugins",
        "brainplot.ingest",
    )
    code = (
        "import contextlib, io, json, sys\n"
        "buf = io.StringIO()\n"
        "with contextlib.redirect_stdout(buf):\n"
        f"    {snippet}\n"
        "loaded = sorted(sys.modules)\n"
        "print(json.dumps({'loaded': loaded, 'stdout': buf.getvalue()}))\n"
    )
    data = _run_python_json(code)
    loaded = set(data["loaded"])
    leaked = [mod for mod in forbidden if mod in loaded or any(m.startswith(mod + ".") for m in loaded)]
    assert not leaked, f"Unexpected eager imports for {snippet!r}: {leaked}"
    if "version" in snippet:
        assert "brainplot " in data["stdout"]


def test_cli_version_module_invocation_is_clean() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "brainplot.cli", "version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().startswith("brainplot ")


def test_deferred_heavy_imports_in_compute_plugins_and_display() -> None:
    compute_data = _run_python_json(
        "import json, sys, brainplot.compute; print(json.dumps({'loaded': sorted(sys.modules)}))"
    )
    assert not any(m == "scipy" or m.startswith("scipy.") for m in compute_data["loaded"])

    plugins_data = _run_python_json(
        "import json, sys, brainplot.plugins; "
        "loaded_before = sorted(sys.modules); "
        "fn = brainplot.plugins.build_demo_approach_data_from_eegbci; "
        "print(json.dumps({'loaded_before': loaded_before, 'callable': callable(fn)}))"
    )
    before_set = set(plugins_data["loaded_before"])
    for forbidden in ("matplotlib", "mpl_toolkits.mplot3d", "brainplot._render.microstate_comparison"):
        assert forbidden not in before_set and not any(m.startswith(forbidden + ".") for m in before_set)
    assert plugins_data["callable"] is True

    display_data = _run_python_json(
        "import json, sys, brainplot._display; print(json.dumps({'loaded': sorted(sys.modules)}))"
    )
    display_loaded = set(display_data["loaded"])
    for forbidden in ("brainplot._render._axes", "matplotlib.axes"):
        assert forbidden not in display_loaded and not any(m.startswith(forbidden + ".") for m in display_loaded)


def test_lazy_public_api_preserves_exports_dir_and_callable_namespaces() -> None:
    code = (
        "import json, warnings\n"
        "import brainplot as bp\n"
        "from brainplot import AnalysisBundle, Display, erp, load\n"
        "from brainplot._namespace import CallableNamespaceModule\n"
        "missing = [name for name in bp.__all__ if name not in dir(bp)]\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always', DeprecationWarning)\n"
        "    legacy_fn = bp.erp_explore\n"
        "print(json.dumps({\n"
        "    'missing': missing,\n"
        "    'erp_callable_ns': isinstance(erp, CallableNamespaceModule),\n"
        "    'display_is_type': isinstance(Display, type),\n"
        "    'bundle_is_type': isinstance(AnalysisBundle, type),\n"
        "    'load_callable': callable(load),\n"
        "    'legacy_callable': callable(legacy_fn),\n"
        "    'dep_count': sum(issubclass(w.category, DeprecationWarning) for w in caught),\n"
        "}))\n"
    )
    data = _run_python_json(code)
    assert data["missing"] == []
    assert data["erp_callable_ns"] is True
    assert data["display_is_type"] is True
    assert data["bundle_is_type"] is True
    assert data["load_callable"] is True
    assert data["legacy_callable"] is True
    assert data["dep_count"] >= 1


def _write_sequence_spec(tmp_path: Path) -> tuple[Path, Path]:
    csv_path = tmp_path / "states.csv"
    csv_path.write_text(
        "subject,trial,state,start_ms,end_ms\n"
        "S01,T1,A,0,120\n"
        "S01,T1,B,120,260\n"
        "S01,T1,C,260,400\n"
        "S02,T1,A,0,150\n"
        "S02,T1,C,150,300\n"
        "S02,T1,B,300,400\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_seq"
    spec_path = tmp_path / "seq_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "data": str(csv_path),
                "kind": "occupancy",
                "out_dir": str(out_dir),
                "title": "CLI In-Process Test",
            }
        ),
        encoding="utf-8",
    )
    return spec_path, out_dir


def test_cli_declarative_render_runs_in_process_by_default_and_respects_isolated(tmp_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    import brainplot as bp
    from brainplot.cli import main as cli_main

    spec_path, out_dir = _write_sequence_spec(tmp_path)
    original_savefig = Figure.savefig

    # Default CLI execution runs in-process without calling subprocess.run.
    with patch("subprocess.run", side_effect=AssertionError("CLI default render must not spawn subprocess")):
        rc = cli_main(["sequence", str(spec_path)])
    assert rc == 0
    assert any(out_dir.rglob("*.png"))
    assert Figure.savefig is original_savefig
    assert callable(bp._worker)

    # --isolated before or after subcommand routes through brainplot._worker.
    with patch.object(bp, "_worker", return_value=[]) as mock_worker:
        assert cli_main(["--isolated", "sequence", str(spec_path)]) == 0
        assert mock_worker.call_count == 1
        assert mock_worker.call_args[0][0] == "sequence"

    with patch.object(bp, "_worker", return_value=[]) as mock_worker:
        assert cli_main(["sequence", "--isolated", str(spec_path)]) == 0
        assert mock_worker.call_count == 1
        assert mock_worker.call_args[0][0] == "sequence"

    # Environment switch BRAINPLOT_CLI_ISOLATED=1 also forces subprocess isolation.
    with (
        patch.dict(os.environ, {"BRAINPLOT_CLI_ISOLATED": "1"}),
        patch.object(bp, "_worker", return_value=[]) as mock_worker,
    ):
        assert cli_main(["sequence", str(spec_path)]) == 0
        assert mock_worker.call_count == 1


def test_in_process_worker_restores_savefig_and_normalizes_errors(tmp_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    import brainplot as bp
    from brainplot.cli import _load_worker_module

    worker_mod = _load_worker_module()
    original_savefig = Figure.savefig

    # Error normalization parity with _worker.py main()
    with patch.object(worker_mod, "_do", side_effect=SystemExit("ERROR: bad input")):
        with pytest.raises(bp.BrainPlotError, match=r"^bad input$"):
            worker_mod.run_in_process("erp", {})

    with patch.object(worker_mod, "_do", side_effect=ModuleNotFoundError("No module named 'pyvista'", name="pyvista")):
        with pytest.raises(bp.BrainPlotError, match=r"pyvista.*brainplot\[source\]"):
            worker_mod.run_in_process("source", {})

    with patch.object(worker_mod, "_do", side_effect=ValueError("bad value")):
        with pytest.raises(bp.BrainPlotError, match=r"^ValueError: bad value$"):
            worker_mod.run_in_process("erp", {})

    with patch.object(worker_mod, "_do", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            worker_mod.run_in_process("erp", {})

    # Figure.savefig must be restored even when the renderer raises inside _do.
    bad_spec = tmp_path / "bad_seq.json"
    bad_spec.write_text(json.dumps({"kind": "occupancy"}), encoding="utf-8")
    with pytest.raises(bp.BrainPlotError, match="requires 'data'"):
        worker_mod.run_in_process("sequence", bad_spec)
    assert Figure.savefig is original_savefig
