"""Regression tests for PEP 562 lazy imports and in-process CLI spec execution."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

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


def test_lazy_public_api_preserves_exports_dir_and_clean_namespaces() -> None:
    code = (
        "import json, types\n"
        "import brainplot as bp\n"
        "from brainplot import AnalysisBundle, Display, erp, load, mosaic\n"
        "missing = [name for name in bp.__all__ if name not in dir(bp)]\n"
        "print(json.dumps({\n"
        "    'missing': missing,\n"
        "    'version': bp.__version__,\n"
        "    'erp_is_module': isinstance(erp, types.ModuleType),\n"
        "    'erp_not_callable': not callable(erp),\n"
        "    'mosaic_callable': callable(mosaic),\n"
        "    'display_is_type': isinstance(Display, type),\n"
        "    'bundle_is_type': isinstance(AnalysisBundle, type),\n"
        "    'load_callable': callable(load),\n"
        "    'has_legacy_erp_explore': hasattr(bp, 'erp_explore'),\n"
        "}))\n"
    )
    data = _run_python_json(code)
    assert data["missing"] == []
    assert data["version"] == "5.0.0"
    assert data["erp_is_module"] is True
    assert data["erp_not_callable"] is True
    assert data["mosaic_callable"] is True
    assert data["display_is_type"] is True
    assert data["bundle_is_type"] is True
    assert data["load_callable"] is True
    assert data["has_legacy_erp_explore"] is False


def test_cli_four_commands_and_inspect(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from brainplot.cli import main as cli_main

    assert cli_main(["version"]) == 0
    assert "brainplot 5.0.0" in capsys.readouterr().out

    assert cli_main(["check-env"]) == 0
    env_out = capsys.readouterr().out
    assert "python" in env_out and "OK" in env_out

    assert cli_main(["list-types"]) == 0
    types_out = capsys.readouterr().out
    assert "bp.erp: waveform" in types_out and "butterfly_topomap" in types_out

    csv_path = tmp_path / "erp_wide.csv"
    csv_path.write_text("time_ms,Fz,Cz,Pz\n-100,0.1,0.2,0.3\n0,0.5,0.6,0.7\n100,1.2,1.5,1.8\n", encoding="utf-8")
    assert cli_main(["inspect", str(csv_path)]) == 0
    insp_out = json.loads(capsys.readouterr().out)
    assert insp_out["artifact_type"] == "waveforms"


def test_inspect_and_cli_inspect_defer_heavy_scientific_imports(tmp_path: Path) -> None:
    """Proof test for Insight f8cebaa1: brainplot.inspect & CLI inspect stay stdlib-only on Cartool/BIDS/BESA/MNE."""
    # Prepare lightweight fixtures for Cartool, BESA, MNE, and BIDS-EEG
    eph_path = tmp_path / "sample.eph"
    eph_path.write_text("2 2 250.0\n0.1 0.2\n0.3 0.4\n", encoding="utf-8")

    avr_path = tmp_path / "sample.avr"
    avr_path.write_text(
        "Npts= 2 TSB= 0.0 DI= 4.0 SB= 1.0 SC= 200.0 Nchan= 2\nFz Cz\n0.1 0.2\n0.3 0.4\n", encoding="utf-8"
    )

    ave_path = tmp_path / "sub01-ave.fif"
    ave_path.write_bytes(b"placeholder-fif")

    bids_dir = tmp_path / "bids_study"
    eeg_dir = bids_dir / "sub-01" / "ses-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (bids_dir / "dataset_description.json").write_text('{"Name": "Fast BIDS"}', encoding="utf-8")
    (eeg_dir / "sub-01_ses-01_task-rest_eeg.edf").write_bytes(b"placeholder-edf")

    forbidden = ("numpy", "pandas", "matplotlib", "scipy", "mne", "brainplot.ingest")
    targets = [
        ("cartool", eph_path),
        ("besa", avr_path),
        ("mne", ave_path),
        ("bids", bids_dir),
    ]

    for expected_sw, target in targets:
        for mode in ("api", "cli"):
            if mode == "api":
                stmt = f"rep = brainplot.inspect({str(target)!r})"
            else:
                stmt = (
                    "import brainplot.cli; "
                    f"assert brainplot.cli.main(['inspect', {str(target)!r}]) == 0; "
                    "rep = json.loads(buf.getvalue())"
                )
            code = (
                "import contextlib, io, json, sys, brainplot\n"
                "buf = io.StringIO()\n"
                "with contextlib.redirect_stdout(buf):\n"
                f"    {stmt}\n"
                "print(json.dumps({'software': rep['software'], 'loaded': sorted(sys.modules)}))\n"
            )
            data = _run_python_json(code)
            assert data["software"] == expected_sw
            loaded = set(data["loaded"])
            leaked = [m for m in forbidden if m in loaded or any(x.startswith(m + ".") for x in loaded)]
            assert not leaked, f"Unexpected heavy imports for {mode} inspect on {expected_sw}: {leaked}"
