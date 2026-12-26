"""Proof and regression tests for the 3 P1 insights:

1. 20bb2c84-0a01-42d9-aaa3-411064e36aa7: plot_loaded 64-ch save + ERP/TFR spatial views.
2. 7c36d4bd-bb15-4377-a5e5-51dba8646b8c: pyproject.toml PEP 639 + brainplot.fonts wheel build.
3. 7eba2fc3-b9bb-4a83-ac67-cc0c5cfc920a: On-disk raster pixel/size & TIFF LZW QA + pre-commit routing.
"""

from __future__ import annotations

import importlib.machinery
import importlib.metadata
import importlib.util
from pathlib import Path
import subprocess
import sys
import tomllib
from unittest.mock import patch
import zipfile

import matplotlib.pyplot as plt
import mne
import numpy as np
from PIL import Image
import pytest

import brainplot as bp
from brainplot import _export, _qa
from brainplot._readers.schema import AnalysisBundle, ElectrodeMontage, PhysicalUnits, Provenance

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_64ch_info(sfreq: float = 250.0) -> mne.Info:
    montage = mne.channels.make_standard_montage(
        "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"
    )
    ch_names = montage.ch_names[:64]
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    info.set_montage(montage)
    return info


def _make_small_info(n_ch: int = 8, sfreq: float = 250.0) -> mne.Info:
    montage = mne.channels.make_standard_montage(
        "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"
    )
    picks = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4"][:n_ch]
    info = mne.create_info(ch_names=picks, sfreq=sfreq, ch_types="eeg")
    info.set_montage(montage)
    return info


# ---------------------------------------------------------------------------
# Insight 1: plot_loaded 64-ch saves, ERP spatial views, TFR spatial views
# ---------------------------------------------------------------------------


def test_plot_loaded_64ch_evoked_save_passes_strict_qa(tmp_path: Path) -> None:
    info = _make_64ch_info()
    rng = np.random.default_rng(7)
    t = np.linspace(-0.2, 0.8, 250)
    data = 1e-5 * np.sin(2 * np.pi * 3.0 * t)[None, :] + 1.5e-6 * rng.normal(size=(64, 250))
    evoked = mne.EvokedArray(data, info, tmin=-0.2, comment="64ch")
    fif_path = tmp_path / "sub01-ave.fif"
    evoked.save(fif_path, overwrite=True, verbose="error")

    bundle = bp.load(fif_path)
    out_png = tmp_path / "evoked_64ch.png"
    disp = bp.plot(bundle)
    try:
        saved = disp.save(out_png, dpi=150)
        assert saved == out_png and out_png.is_file()
        assert disp.meta["qa"]["fail_count"] == 0, disp.meta["qa"]
        assert disp.ax.get_legend() is None
    finally:
        disp.close()


@pytest.mark.parametrize(("kind", "options"), [("butterfly_topomap", {}), ("waveform", {"by": "electrode"})])
def test_plot_loaded_evoked_spatial_views_forward_info(tmp_path: Path, kind: str, options: dict) -> None:
    info = _make_small_info(8)
    rng = np.random.default_rng(11)
    t = np.linspace(-0.2, 0.6, 200)
    data = 1.2e-5 * np.exp(-((t - 0.25) ** 2) / 0.005)[None, :] + 1e-6 * rng.normal(size=(8, 200))
    evoked = mne.EvokedArray(data, info, tmin=-0.2, comment="spatial")
    fif_path = tmp_path / "sub02-ave.fif"
    evoked.save(fif_path, overwrite=True, verbose="error")

    bundle = bp.load(fif_path)
    out_png = tmp_path / f"evoked_{kind}.png"
    disp = bp.plot(bundle, kind=kind, **options)
    try:
        saved = disp.save(out_png, dpi=150)
        assert saved == out_png and out_png.is_file()
        assert disp.meta["qa"]["fail_count"] == 0, disp.meta["qa"]
    finally:
        disp.close()


@pytest.mark.parametrize(("kind", "options"), [("tfr_topomap", {}), ("tfr", {"by": "electrode"})])
@pytest.mark.parametrize("ndim", [3, 4])
def test_plot_loaded_tfr_spatial_views_receive_3d_data_and_info(
    tmp_path: Path, kind: str, options: dict, ndim: int
) -> None:
    info = _make_small_info(8)
    ch_names = list(info["ch_names"])
    pos = np.array([ch["loc"][:3] for ch in info["chs"]], dtype=np.float64)
    montage = ElectrodeMontage(ch_names=ch_names, positions=pos, coord_frame="head", coord_unit="m")
    rng = np.random.default_rng(19)
    freqs = np.linspace(4.0, 30.0, 10)
    times_ms = np.linspace(-200.0, 600.0, 41)
    if ndim == 3:
        arr = rng.normal(0.0, 1.0, size=(8, freqs.size, times_ms.size))
    else:
        arr = rng.normal(0.0, 1.0, size=(4, 8, freqs.size, times_ms.size))

    bundle = AnalysisBundle(
        data=arr,
        ch_names=ch_names,
        times_ms=times_ms,
        freqs_hz=freqs,
        sfreq=50.0,
        units=PhysicalUnits(power_unit="dB", time_unit="ms"),
        montage=montage,
        provenance=Provenance(source_software="mne", artifact_type="tfr"),
        aux={"measure": "power", "label": "dB"},
    )
    out_png = tmp_path / f"tfr_{ndim}d_{kind}.png"
    disp = bp.plot(bundle, kind=kind, **options)
    try:
        saved = disp.save(out_png, dpi=150)
        assert saved == out_png and out_png.is_file()
        assert disp.meta["qa"]["fail_count"] == 0, disp.meta["qa"]
    finally:
        disp.close()


def test_plot_loaded_mne_tfr_h5_preserves_montage_for_joint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = _make_small_info(8, sfreq=100.0)
    rng = np.random.default_rng(23)
    ep_data = 1e-5 * rng.normal(size=(5, 8, 81))
    epochs = mne.EpochsArray(ep_data, info, tmin=-0.2, verbose="error")
    freqs = np.array([6.0, 10.0, 14.0, 20.0])
    tfr = epochs.compute_tfr("morlet", freqs=freqs, n_cycles=2.0, average=True, return_itc=False, verbose="error")
    tfr_path = tmp_path / "sub03-tfr.h5"
    if importlib.util.find_spec("h5io") is not None:
        tfr.save(tfr_path, overwrite=True)
    else:
        tfr_path.write_bytes(b"HDF5_STUB")
        monkeypatch.setattr(mne.time_frequency, "read_tfrs", lambda _p: tfr)

    bundle = bp.load(tfr_path)
    assert bundle.info.get_montage() is not None
    out_png = tmp_path / "tfr_h5_joint.png"
    disp = bp.plot(bundle, kind="tfr_topomap")
    try:
        saved = disp.save(out_png, dpi=150)
        assert saved == out_png and out_png.is_file()
        assert disp.meta["qa"]["fail_count"] == 0, disp.meta["qa"]
    finally:
        disp.close()


# ---------------------------------------------------------------------------
# Insight 2: pyproject.toml PEP 639 + brainplot.fonts packaging
# ---------------------------------------------------------------------------


def test_pyproject_pep639_and_fonts_packaging_metadata() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requires = data["build-system"]["requires"]
    assert any(r.startswith("setuptools>=77") for r in requires), requires
    assert data["project"]["license"] == "MIT"
    licenses = data["project"]["license-files"]
    assert "LICENSE" in licenses
    for folder, notice, marker in (
        ("_data", "ERP-CORE.txt", "https://creativecommons.org/licenses/by/4.0/"),
        ("fonts", "OFL.txt", "SIL Open Font License"),
    ):
        directory = REPO_ROOT / "brainplot" / folder
        path = directory / notice
        assert path.relative_to(REPO_ROOT).as_posix() in licenses
        assert notice in data["tool"]["setuptools"]["package-data"][f"brainplot.{folder}"]
        attribution = path.read_text(encoding="utf-8")
        assert marker in attribution
        for asset in directory.rglob("*"):
            if asset.is_file() and asset != path and "__pycache__" not in asset.parts:
                name = asset.relative_to(directory).as_posix()
                if folder == "fonts":
                    assert name in {f"Arimo-{style}.ttf" for style in ("Regular", "Bold", "Italic", "BoldItalic")}
                    assert "Arimo" in attribution
                else:
                    assert name in attribution.split()
    assert "brainplot.fonts" in data["tool"]["setuptools"]["packages"]
    assert data["tool"]["setuptools"]["package-data"]["brainplot.fonts"] == ["*.ttf", "OFL.txt"]


def _has_local_setuptools_77() -> bool:
    try:
        raw_ver = importlib.metadata.version("setuptools")
    except importlib.metadata.PackageNotFoundError:
        return False
    try:
        from packaging.version import Version

        return Version(raw_ver) >= Version("77")
    except Exception:
        major = ""
        for ch in raw_ver.strip():
            if ch.isdigit():
                major += ch
            else:
                break
        return bool(major) and int(major) >= 77


@pytest.mark.slow
def test_wheel_build_zero_setuptools_warnings_and_contains_fonts_and_license(tmp_path: Path) -> None:
    cmd = [sys.executable, "-m", "pip", "wheel", "--no-deps"]
    if _has_local_setuptools_77():
        cmd.append("--no-build-isolation")
    cmd.extend([".", "-w", str(tmp_path)])
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode == 0, combined
    assert "BuildBackendWarning" not in combined, combined
    assert "SetuptoolsDeprecationWarning" not in combined, combined
    assert "project.license" not in combined, combined
    assert "brainplot.fonts" not in combined or "absent from" not in combined, combined

    wheels = list(tmp_path.glob("brainplot-*.whl"))
    assert len(wheels) == 1, wheels
    with zipfile.ZipFile(wheels[0]) as zf:
        names = set(zf.namelist())
        expected_data = {
            p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "brainplot/_data").glob("*") if p.is_file()
        }
        assert expected_data and expected_data <= names, expected_data - names
        expected_fonts = {
            "brainplot/fonts/Arimo-Regular.ttf",
            "brainplot/fonts/Arimo-Bold.ttf",
            "brainplot/fonts/Arimo-Italic.ttf",
            "brainplot/fonts/Arimo-BoldItalic.ttf",
            "brainplot/fonts/OFL.txt",
        }
        assert expected_fonts.issubset(names), expected_fonts - names
        license_entries = [n for n in names if n.endswith(".dist-info/licenses/LICENSE")]
        assert len(license_entries) == 1, names
        meta_entries = [n for n in names if n.endswith(".dist-info/METADATA")]
        assert len(meta_entries) == 1
        meta_txt = zf.read(meta_entries[0]).decode("utf-8")
        assert "License-Expression: MIT" in meta_txt
        assert "License-File: LICENSE" in meta_txt


# ---------------------------------------------------------------------------
# Insight 3: Export QA on-disk pixel/size & TIFF LZW checks + pre-commit hook
# ---------------------------------------------------------------------------


def _make_valid_fig():
    fig, ax = plt.subplots(figsize=(4.0, 2.5), dpi=100.0)
    x = np.linspace(0.0, 1.0, 50)
    ax.plot(x, np.sin(4.0 * x), color="#0072B2", lw=1.8)
    ax.set_title("Export QA Mutation Test")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    fig.tight_layout()
    return fig


def test_export_qa_rejects_1x1_png_even_with_tight_export(tmp_path: Path) -> None:
    fig = _make_valid_fig()
    try:
        tiny_png = tmp_path / "tiny.png"
        Image.new("RGB", (1, 1), (0, 0, 0)).save(tiny_png, format="PNG")

        with patch.object(fig.canvas, "draw", side_effect=AssertionError("Must not call fig.canvas.draw()")):
            qa = _qa.evaluate_exported_artifacts(fig, spec={"tight_export": True}, png_path=tiny_png, dpi=100)
        chk = {c["check_id"]: c for c in qa["checks"]}["physical_png_size"]
        assert chk["severity"] == "FAIL", qa
        assert qa["fail_count"] >= 1
    finally:
        plt.close(fig)


def test_export_qa_rejects_all_white_blank_png_without_redraw(tmp_path: Path) -> None:
    fig = _make_valid_fig()
    try:
        blank_png = tmp_path / "blank.png"
        Image.new("RGB", (400, 250), (255, 255, 255)).save(blank_png, format="PNG")

        with patch.object(fig.canvas, "draw", side_effect=AssertionError("Must not call fig.canvas.draw()")):
            qa_tight = _qa.evaluate_exported_artifacts(fig, spec={"tight_export": True}, png_path=blank_png, dpi=100)
            qa_exact = _qa.evaluate_exported_artifacts(fig, spec={"tight_export": False}, png_path=blank_png, dpi=100)
        assert qa_tight["fail_count"] >= 1, qa_tight
        assert qa_exact["fail_count"] >= 1, qa_exact
        assert {c["check_id"]: c for c in qa_tight["checks"]}["physical_png_size"]["severity"] == "FAIL"
        assert {c["check_id"]: c for c in qa_exact["checks"]}["physical_png_size"]["severity"] == "FAIL"
    finally:
        plt.close(fig)


def test_export_qa_passes_rgba_black_ink_on_transparent_bg(tmp_path: Path) -> None:
    fig = _make_valid_fig()
    try:
        rgba_png = tmp_path / "black_ink_transparent_bg.png"
        arr = np.zeros((250, 400, 4), dtype=np.uint8)
        arr[60:190, 80:320] = (0, 0, 0, 255)
        Image.fromarray(arr, mode="RGBA").save(rgba_png, format="PNG")

        with patch.object(fig.canvas, "draw", side_effect=AssertionError("Must not call fig.canvas.draw()")):
            qa = _qa.evaluate_exported_artifacts(fig, spec={"tight_export": True}, png_path=rgba_png, dpi=100)
        chk = {c["check_id"]: c for c in qa["checks"]}["physical_png_size"]
        assert chk["severity"] == "PASS", qa
        assert qa["fail_count"] == 0, qa
    finally:
        plt.close(fig)


def test_export_qa_rejects_fully_transparent_rgba_with_hidden_rgb_bytes(tmp_path: Path) -> None:
    fig = _make_valid_fig()
    try:
        hidden_png = tmp_path / "fully_transparent_hidden_rgb.png"
        arr = np.zeros((250, 400, 4), dtype=np.uint8)
        arr[..., 0] = np.linspace(0, 255, 400, dtype=np.uint8)[None, :]
        arr[..., 1] = np.linspace(255, 0, 250, dtype=np.uint8)[:, None]
        arr[..., 2] = 128
        arr[..., 3] = 0
        Image.fromarray(arr, mode="RGBA").save(hidden_png, format="PNG")

        with patch.object(fig.canvas, "draw", side_effect=AssertionError("Must not call fig.canvas.draw()")):
            qa = _qa.evaluate_exported_artifacts(fig, spec={"tight_export": True}, png_path=hidden_png, dpi=100)
        chk = {c["check_id"]: c for c in qa["checks"]}["physical_png_size"]
        assert chk["severity"] == "FAIL", qa
        assert qa["fail_count"] >= 1, qa
    finally:
        plt.close(fig)


def test_export_qa_rejects_uncompressed_raw_tiff(tmp_path: Path) -> None:
    fig = _make_valid_fig()
    try:
        raw_tiff = tmp_path / "raw.tiff"
        arr = np.full((250, 400, 3), 255, dtype=np.uint8)
        arr[50:200, 50:350] = (0, 114, 178)
        Image.fromarray(arr).save(raw_tiff, format="TIFF", compression="raw", dpi=(100.0, 100.0))

        with patch.object(fig.canvas, "draw", side_effect=AssertionError("Must not call fig.canvas.draw()")):
            qa = _qa.evaluate_exported_artifacts(fig, spec={"tight_export": True}, tiff_path=raw_tiff, dpi=100)
        chk = {c["check_id"]: c for c in qa["checks"]}["tiff_artifact"]
        assert chk["severity"] == "FAIL", qa
        assert "tiff_lzw" in chk["observed"]
    finally:
        plt.close(fig)


def test_export_qa_passes_valid_non_blank_png_and_lzw_tiff(tmp_path: Path) -> None:
    fig = _make_valid_fig()
    try:
        outputs = _export.export_figure(
            fig,
            tmp_path / "valid",
            formats=["png", "tiff"],
            dpi=120,
            savefig_kwargs={"bbox_inches": "tight"},
        )["outputs"]

        with patch.object(fig.canvas, "draw", side_effect=AssertionError("Must not call fig.canvas.draw()")):
            qa = _qa.evaluate_exported_artifacts(
                fig,
                spec={"tight_export": True},
                png_path=outputs["png"],
                tiff_path=outputs["tiff"],
                dpi=120,
            )
        assert qa["fail_count"] == 0, qa
        by_id = {c["check_id"]: c for c in qa["checks"]}
        assert by_id["physical_png_size"]["severity"] == "PASS"
        assert by_id["tiff_artifact"]["severity"] == "PASS"
    finally:
        plt.close(fig)


def test_display_save_blocks_mutated_blank_png_and_raw_tiff(tmp_path: Path) -> None:
    fig = _make_valid_fig()
    disp = bp.Display(fig, fig.axes, kind="erp")
    orig_export = _export.export_figure

    def _corrupt_png(*args, **kwargs):
        res = orig_export(*args, **kwargs)
        Image.new("RGB", (400, 250), (255, 255, 255)).save(res["outputs"]["png"], format="PNG")
        return res

    def _corrupt_tiff(*args, **kwargs):
        res = orig_export(*args, **kwargs)
        p = res["outputs"]["tiff"]
        with Image.open(p) as im:
            im.convert("RGB").save(p, format="TIFF", compression="raw", dpi=(120.0, 120.0))
        return res

    try:
        out_png = tmp_path / "blocked.png"
        with patch.object(_export, "export_figure", side_effect=_corrupt_png):
            with pytest.raises(ValueError, match="Hard-gate QA failed"):
                disp.save(out_png, dpi=120, validate_qa=True)
        assert not out_png.exists()

        out_tiff = tmp_path / "blocked.tiff"
        with patch.object(_export, "export_figure", side_effect=_corrupt_tiff):
            with pytest.raises(ValueError, match="Hard-gate QA failed"):
                disp.save(out_tiff, dpi=120, validate_qa=True)
        assert not out_tiff.exists()
    finally:
        disp.close()


def test_pre_commit_routes_four_previously_missing_regression_suites() -> None:
    hook_path = REPO_ROOT / ".githooks" / "pre-commit"
    loader = importlib.machinery.SourceFileLoader("brainplot_pre_commit_check", str(hook_path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)

    assert "tests/test_hard_gate_qa.py" in mod.route_tests(["brainplot/_qa.py"])
    assert "tests/test_erp_topo_grid.py" in mod.route_tests(["brainplot/_render/_scalp.py"])
    assert "tests/test_figure_baselines.py" in mod.route_tests(["brainplot/_render/_scalp.py"])
    assert "tests/test_short_segment_merge.py" in mod.route_tests(["brainplot/compute.py"])
    assert "tests/test_p1_plot_loaded_packaging_export_qa.py" in mod.route_tests(["pyproject.toml"])
