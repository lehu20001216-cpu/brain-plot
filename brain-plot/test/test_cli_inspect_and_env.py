"""End-to-end tests for unified CLI `inspect` and stdlib-only `check-env` / `--help` / `--version`."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest.mock import patch

import mne
import numpy as np
import pytest
from scipy.io import savemat

import brainplot as bp
from brainplot import _check_env
from brainplot._readers.validation import IngestionValidationError
from brainplot._spec import compose as compose_mod
from brainplot.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_ROOT = Path(__file__).resolve().parent / "data" / "golden_ingestion"

CORE_PACKAGES = ("mne", "matplotlib", "numpy", "scipy", "pandas", "h5py")
BLOCKED_HEAVY_PACKAGES = (*CORE_PACKAGES, "PIL")


def _run_with_blocked_scientific_imports(code: str) -> subprocess.CompletedProcess[str]:
    """Run Python code in a fresh subprocess where third-party scientific imports are blocked."""
    wrapper = textwrap.dedent(
        f"""
        import sys
        from importlib.abc import MetaPathFinder

        _BLOCKED = {set(BLOCKED_HEAVY_PACKAGES)!r}

        class _BlockScientific(MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                root = fullname.split(".", 1)[0]
                if root in _BLOCKED:
                    raise ModuleNotFoundError(f"No module named {{fullname!r}}", name=root)
                return None

        sys.meta_path.insert(0, _BlockScientific())
        sys.path.insert(0, {str(REPO_ROOT)!r})
        """
    ) + textwrap.dedent(code)
    return subprocess.run(
        [sys.executable, "-c", wrapper],
        capture_output=True,
        text=True,
        check=False,
    )


def _make_grouped_mne_dir(root: Path) -> Path:
    """Create a minimal grouped MNE folder with two groups and two subjects per group."""
    info = mne.create_info(["Fz", "Cz", "Pz"], sfreq=100.0, ch_types="eeg")
    times_n = 40
    for grp in ("Control", "Patient"):
        gdir = root / grp
        gdir.mkdir(parents=True, exist_ok=True)
        for idx in (1, 2):
            ev_target = mne.EvokedArray(
                np.full((3, times_n), 1e-6 * idx),
                info,
                tmin=-0.1,
                comment="Target",
                nave=20,
            )
            ev_std = mne.EvokedArray(
                np.full((3, times_n), 0.5e-6 * idx),
                info,
                tmin=-0.1,
                comment="Standard",
                nave=20,
            )
            mne.write_evokeds(gdir / f"sub-{grp[:3].lower()}{idx:02d}-ave.fif", [ev_target, ev_std], overwrite=True)
    return root


def _make_eeglab_daterp(path: Path) -> Path:
    """Create a minimal EEGLAB .daterp MAT v5 file."""
    savemat(
        str(path),
        {
            "chan1": np.linspace(-1.0, 2.0, 25, dtype=np.float64),
            "chan2": np.linspace(0.5, -1.5, 25, dtype=np.float64),
            "times": np.linspace(-100.0, 380.0, 25, dtype=np.float64),
            "chanlabels": np.array(["Fz", "Pz"], dtype=object),
            "datatype": "ERP",
        },
    )
    return path


# ---------------------------------------------------------------------------
# Part 1: Unified `brainplot inspect` and `compose.main(["inspect", ...])`
# ---------------------------------------------------------------------------


class TestUnifiedCliInspect:
    @pytest.mark.parametrize(
        ("label", "rel_path", "expected_software", "expected_artifact"),
        [
            ("cartool_eph", "cartool/eegbci_erp.eph", "cartool", "waveforms"),
            ("fieldtrip_v5", "fieldtrip/eegbci_timelock_v5.mat", "fieldtrip", "waveforms"),
            ("fieldtrip_v73", "fieldtrip/eegbci_timelock_v73.mat", "fieldtrip", "waveforms"),
            ("besa_avr", "besa/eegbci_erp.avr", "besa", "waveforms"),
        ],
    )
    def test_cli_and_compose_match_python_inspect_for_universal_formats(
        self,
        capsys: pytest.CaptureFixture[str],
        label: str,
        rel_path: str,
        expected_software: str,
        expected_artifact: str,
    ) -> None:
        target = GOLDEN_ROOT / rel_path
        expected = bp.inspect(target)
        assert expected["software"] == expected_software
        assert expected["artifact_type"] == expected_artifact

        rc_cli = cli_main(["inspect", str(target)])
        cap_cli = capsys.readouterr()
        assert rc_cli == 0, cap_cli.err
        assert json.loads(cap_cli.out) == expected

        rc_erp = cli_main(["erp", "inspect", str(target)])
        cap_erp = capsys.readouterr()
        assert rc_erp == 0, cap_erp.err
        assert json.loads(cap_erp.out) == expected

        rc_compose = compose_mod.main(["inspect", str(target)])
        cap_compose = capsys.readouterr()
        assert rc_compose == 0, cap_compose.err
        assert json.loads(cap_compose.out) == expected

    def test_eeglab_daterp_cli_and_compose_parity(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        daterp = _make_eeglab_daterp(tmp_path / "design1.daterp")
        expected = bp.inspect(daterp)
        assert expected["software"] == "eeglab"

        rc_cli = cli_main(["inspect", str(daterp)])
        cap_cli = capsys.readouterr()
        assert rc_cli == 0, cap_cli.err
        assert json.loads(cap_cli.out) == expected

        rc_compose = compose_mod.main(["inspect", str(daterp)])
        cap_compose = capsys.readouterr()
        assert rc_compose == 0, cap_compose.err
        assert json.loads(cap_compose.out) == expected

    def test_grouped_mne_directory_returns_full_summary(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        mne_dir = _make_grouped_mne_dir(tmp_path / "study_mne")
        expected = bp.inspect(mne_dir)
        assert set(expected["groups"]) == {"Control", "Patient"}
        assert set(expected["conditions_trials_min_median_max"]) == {"Target", "Standard"}
        assert expected["n_channels"] == 3

        rc_cli = cli_main(["inspect", str(mne_dir)])
        cap_cli = capsys.readouterr()
        assert rc_cli == 0, cap_cli.err
        assert json.loads(cap_cli.out) == expected

        rc_compose = compose_mod.main(["inspect", str(mne_dir)])
        cap_compose = capsys.readouterr()
        assert rc_compose == 0, cap_compose.err
        assert json.loads(cap_compose.out) == expected

    def test_non_mne_and_empty_directories_use_universal_inspect(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from brainplot import cli as cli_mod

        csv_only_dir = tmp_path / "csv_only"
        csv_only_dir.mkdir()
        (csv_only_dir / "erp_table.csv").write_text("time_ms,Fz\n0,1.2\n10,1.5\n", encoding="utf-8")

        tabular_dir = tmp_path / "tabular_only"
        tabular_dir.mkdir()
        (tabular_dir / "erp_table.csv").write_text("time_ms,Fz\n0,1.2\n10,1.5\n", encoding="utf-8")
        np.save(tabular_dir / "signal.npy", np.zeros((2, 10)))

        empty_dir = tmp_path / "empty_dir"
        empty_dir.mkdir()

        for target in (csv_only_dir, tabular_dir, empty_dir):
            with (
                patch.object(
                    cli_mod,
                    "_run_spec_operation",
                    side_effect=AssertionError("non-MNE directory must not route to _run_spec_operation"),
                ) as mock_spec_op,
                patch.object(
                    bp,
                    "_worker",
                    side_effect=AssertionError("non-MNE directory must not route to _worker"),
                ) as mock_worker,
            ):
                expected = bp.inspect(target)
                assert "legacy_inspect" in expected.get("details", {})

                rc_cli = cli_main(["inspect", str(target)])
                cap_cli = capsys.readouterr()
                assert rc_cli == 0, cap_cli.err
                assert json.loads(cap_cli.out) == expected

                rc_erp = cli_main(["erp", "inspect", str(target)])
                cap_erp = capsys.readouterr()
                assert rc_erp == 0, cap_erp.err
                assert json.loads(cap_erp.out) == expected

                mock_spec_op.assert_not_called()
                mock_worker.assert_not_called()

    def test_legacy_csv_and_npz_fallback_parity(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        csv_path = tmp_path / "erp_table.csv"
        csv_path.write_text("time_ms,condition,Fz,Pz\n0,Target,1.2,2.3\n10,Target,1.5,2.6\n", encoding="utf-8")
        npz_path = tmp_path / "tfr_data.npz"
        np.savez(
            npz_path,
            times=np.linspace(-0.1, 0.5, 10),
            freqs=np.linspace(4.0, 30.0, 8),
            power=np.zeros((8, 10)),
        )

        for target in (csv_path, npz_path):
            expected = bp.inspect(target)
            assert "legacy_inspect" in expected.get("details", {})

            rc_cli = cli_main(["inspect", str(target)])
            cap_cli = capsys.readouterr()
            assert rc_cli == 0, cap_cli.err
            assert json.loads(cap_cli.out) == expected

            rc_compose = compose_mod.main(["inspect", str(target)])
            cap_compose = capsys.readouterr()
            assert rc_compose == 0, cap_compose.err
            assert json.loads(cap_compose.out) == expected

    def test_missing_path_clean_error_no_traceback(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        missing = tmp_path / "does_not_exist.eph"

        for label, runner in (
            ("cli inspect", lambda: cli_main(["inspect", str(missing)])),
            ("cli erp inspect", lambda: cli_main(["erp", "inspect", str(missing)])),
            ("compose inspect", lambda: compose_mod.main(["inspect", str(missing)])),
        ):
            rc = runner()
            cap = capsys.readouterr()
            assert rc == 1, f"{label}: expected exit code 1"
            assert cap.out == ""
            lines = [ln for ln in cap.err.strip().splitlines() if ln.strip()]
            assert len(lines) == 1, f"{label}: expected single error line, got {lines!r}"
            assert lines[0].startswith("ERROR: "), f"{label}: {lines[0]!r}"
            assert "Traceback" not in cap.err

    @pytest.mark.parametrize(
        "exc",
        [
            IngestionValidationError("corrupted export header"),
            OSError("permission denied"),
            FileNotFoundError("missing companion"),
        ],
    )
    def test_validation_and_os_errors_handled_cleanly(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        exc: Exception,
    ) -> None:
        target = tmp_path / "bad.eph"
        target.write_text("not valid", encoding="utf-8")

        with patch.object(bp, "inspect", side_effect=exc):
            for label, runner in (
                ("cli inspect", lambda: cli_main(["inspect", str(target)])),
                ("cli erp inspect", lambda: cli_main(["erp", "inspect", str(target)])),
                ("compose inspect", lambda: compose_mod.main(["inspect", str(target)])),
            ):
                rc = runner()
                cap = capsys.readouterr()
                assert rc == 1, f"{label}: expected exit code 1"
                assert cap.out == ""
                assert cap.err.strip().startswith("ERROR: ")
                assert "Traceback" not in cap.err


# ---------------------------------------------------------------------------
# Part 2: Stdlib-only `check-env`, `--help`, `--version`, and `h5py`
# ---------------------------------------------------------------------------


class TestStdlibOnlyCliAndCheckEnv:
    def test_check_env_need_includes_h5py_and_clean_docstring(self) -> None:
        assert _check_env.NEED.get("h5py") == (3, 8)
        for pkg in CORE_PACKAGES:
            assert pkg in _check_env.NEED
        doc = _check_env.__doc__ or ""
        assert "brainplot check-env" in doc
        for retired in ("check_env.py", "erp_plot.py", "microstate_plot.py"):
            assert retired not in doc

    def test_check_env_ok_in_full_environment(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = cli_main(["check-env"])
        cap = capsys.readouterr()
        assert rc == 0, cap.out + cap.err
        assert "h5py" in cap.out
        assert "OK" in cap.out.splitlines()[-1]

    def test_lazy_exports_and_dir_in_full_environment(self) -> None:
        from brainplot import (
            SELECTABLE_STYLE_PRESETS,
            VISUAL_TONES,
            AnalysisBundle,
            Display,
            active_style_context,
            erp,
            house_context,
            load,
            panel_label,
            set_style,
            theme,
        )

        assert callable(load)
        assert Display is not None
        assert AnalysisBundle is not None
        assert erp is not None
        assert callable(set_style)
        assert callable(active_style_context)
        assert callable(panel_label)
        assert callable(house_context)
        assert callable(theme)
        assert SELECTABLE_STYLE_PRESETS
        assert VISUAL_TONES

        exported = set(dir(bp))
        for name in bp.__all__:
            assert name in exported, f"{name!r} missing from dir(brainplot)"

    def test_help_and_version_work_without_scientific_deps(self) -> None:
        for argv, expected_substr in (
            (["--help"], "usage: brainplot"),
            (["--version"], f"brainplot {bp.__version__}"),
            (["version"], f"brainplot {bp.__version__}"),
        ):
            proc = _run_with_blocked_scientific_imports(
                f"""
                from brainplot.cli import main
                try:
                    rc = main({argv!r})
                except SystemExit as exc:
                    rc = int(exc.code or 0)
                assert rc == 0, f"unexpected exit {{rc}}"
                """
            )
            assert proc.returncode == 0, f"argv={argv}: stdout={proc.stdout!r} stderr={proc.stderr!r}"
            assert expected_substr in proc.stdout
            assert "Traceback" not in proc.stderr

    def test_cli_check_env_and_module_entrypoint_without_scientific_deps(self) -> None:
        proc = _run_with_blocked_scientific_imports(
            """
            import runpy, sys
            sys.argv = ["brainplot", "check-env"]
            try:
                runpy.run_module("brainplot.cli", run_name="__main__")
                code = 0
            except SystemExit as exc:
                code = int(exc.code if exc.code is not None else 0)
            sys.exit(code)
            """
        )
        assert proc.returncode == 1
        assert "Traceback" not in proc.stderr
        for pkg in CORE_PACKAGES:
            assert f"{pkg:11s} missing" in proc.stdout, f"missing {pkg} in:\n{proc.stdout}"
            assert f"install {pkg}" in proc.stdout

    def test_python_import_and_check_env_without_scientific_deps(self) -> None:
        proc = _run_with_blocked_scientific_imports(
            """
            import brainplot
            assert brainplot.__version__
            try:
                brainplot.check_env()
                raise AssertionError("expected BrainPlotError when core deps are missing")
            except brainplot.BrainPlotError as exc:
                assert "environment check failed" in str(exc)
            """
        )
        assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
        assert "Traceback" not in proc.stderr
        for pkg in CORE_PACKAGES:
            assert f"{pkg:11s} missing" in proc.stdout

    def test_plotting_subcommand_reports_missing_dep_cleanly(self) -> None:
        proc = _run_with_blocked_scientific_imports(
            """
            from brainplot.cli import main
            rc = main(["plot", "nonexistent.json"])
            raise SystemExit(rc)
            """
        )
        assert proc.returncode == 1
        assert "Traceback" not in proc.stderr
        assert proc.stderr.strip().startswith("ERROR: ")
        assert "brainplot check-env" in proc.stderr
