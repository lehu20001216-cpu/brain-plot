"""Proof tests for Insight e563cd36-2f78-47f9-87ab-bff65f971728:
Nilearn ortho and glass-brain renderers + .nii/.nii.gz ingestion.
"""

from __future__ import annotations

import builtins
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

import brainplot as bp


def _make_mni_stat_nifti() -> nib.Nifti1Image:
    """Create a realistic MNI-space 3-D stat volume with a focal activation peak."""
    shape = (24, 28, 24)
    affine = np.array(
        [
            [6.0, 0.0, 0.0, -72.0],
            [0.0, 6.0, 0.0, -108.0],
            [0.0, 0.0, 6.0, -54.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    grid = np.zeros(shape, dtype=np.float32)
    # Activation blob near MNI (0, -52, 26) -> voxel ~ (12, 9, 13)
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    blob = 4.5 * np.exp(-(((zz - 12) ** 2 + (yy - 9) ** 2 + (xx - 13) ** 2) / 6.0))
    neg_blob = -3.2 * np.exp(-(((zz - 8) ** 2 + (yy - 16) ** 2 + (xx - 11) ** 2) / 5.0))
    grid += blob + neg_blob
    img = nib.Nifti1Image(grid, affine)
    img.header.set_sform(affine, code=4)  # MNI152
    return img


def test_nifti_inspect_and_load_nii_gz(tmp_path: Path):
    img = _make_mni_stat_nifti()
    nii_path = tmp_path / "stat_map.nii.gz"
    nib.save(img, str(nii_path))

    report = bp.inspect(nii_path)
    assert report["software"] == "nifti"
    assert report["artifact_type"] == "nifti_volume"
    assert "brainplot.source" in report["recommended_modules"]

    bundle = bp.load(nii_path)
    assert bundle.software == "nifti"
    assert bundle.artifact_type == "nifti_volume"
    assert bundle.data.shape == img.shape
    assert np.allclose(bundle.aux["affine"], img.affine)
    assert bundle.aux["coord_space"] == "mni152"
    assert "nifti_img" in bundle.aux


def test_ortho_plot_and_bundle_dispatch_with_qa(tmp_path: Path):
    img = _make_mni_stat_nifti()
    nii_path = tmp_path / "stat_map.nii.gz"
    nib.save(img, str(nii_path))
    bundle = bp.load(nii_path)

    disp = bp.plot(bundle, kind="ortho", cut_coords=(0, -52, 26), threshold=1.5, title="MNI Ortho Stat Map")
    try:
        assert isinstance(disp, bp.Display)
        assert disp.kind == "ortho"
        assert len(disp.fig.axes) >= 3
        out_png = tmp_path / "ortho.png"
        disp.save(out_png, dpi=150, validate_qa=True)
        assert out_png.is_file() and out_png.stat().st_size > 1000
    finally:
        disp.close()


def test_ortho_custom_bg_img_and_array_affine(tmp_path: Path):
    img = _make_mni_stat_nifti()
    bg = nib.Nifti1Image(np.ones(img.shape, dtype=np.float32), img.affine)
    disp = bp.source.plot(
        np.asarray(img.get_fdata()),
        kind="ortho",
        affine=img.affine,
        bg_img=bg,
        cut_coords=(0, -52, 26),
        threshold=1.5,
    )
    try:
        assert isinstance(disp, bp.Display)
        assert disp.kind == "ortho"
        out_png = tmp_path / "ortho_arr.png"
        disp.save(out_png, dpi=150, validate_qa=True)
        assert out_png.is_file()
    finally:
        disp.close()


@pytest.mark.parametrize("display_mode", ["ortho", "lyrz", "lr"])
def test_glass_brain_layouts_and_qa(tmp_path: Path, display_mode: str):
    img = _make_mni_stat_nifti()
    disp = bp.source.plot(img, kind="glass_brain", display_mode=display_mode, threshold="auto")
    try:
        assert isinstance(disp, bp.Display)
        assert disp.kind == "glass_brain"
        out_png = tmp_path / f"glass_{display_mode}.png"
        disp.save(out_png, dpi=150, validate_qa=True)
        assert out_png.is_file() and out_png.stat().st_size > 1000
    finally:
        disp.close()


def test_missing_nilearn_raises_actionable_import_error(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "nilearn" or name.startswith("nilearn."):
            raise ModuleNotFoundError("No module named 'nilearn'", name="nilearn")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    img = _make_mni_stat_nifti()
    with pytest.raises(ImportError, match=r"brainplot\[neuro\]"):
        bp.source.plot(img, kind="ortho")
    with pytest.raises(ImportError, match=r"brainplot\[neuro\]"):
        bp.source.plot(img, kind="glass_brain")


def test_backward_compatible_neuro_map_still_works():
    rng = np.random.default_rng(7)
    vol = rng.normal(0.0, 1.0, size=(12, 12, 10))
    disp = bp.source.plot(vol, kind="neuro_map", axis=2, threshold=0.2)
    try:
        assert isinstance(disp, bp.Display)
        assert disp.kind == "neuro_map"
    finally:
        disp.close()
