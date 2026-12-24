"""Proof tests for Insight 27771d99-a9f0-4446-ba76-2b80210c3853:
Direct PyVista offscreen 3D cortical renderer in bp.source.
"""

from __future__ import annotations

import builtins
from pathlib import Path

import mne
import numpy as np
import pytest

import brainplot as bp
from brainplot._render.source_3d import (
    _camera_vectors,
    _crop_and_validate_screenshot,
    _smooth_vertex_values,
    threshold_cmap,
)
from brainplot.cli import main as cli_main


def _make_stc() -> mne.SourceEstimate:
    rng = np.random.default_rng(42)
    return mne.SourceEstimate(
        np.abs(rng.normal(0.0, 2.0, size=(20, 41))),
        vertices=[np.arange(10), np.arange(10)],
        tmin=-0.1,
        tstep=0.01,
        subject="fsaverage",
    )


class _MockBrainRenderer:
    """Deterministic mock renderer producing non-blank synthetic cortical hemisphere images."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def render(self, hemi, values, vertices, *, fmin, fmid, fmax, view="lateral", label=None):
        self.calls.append((hemi, view))
        img = np.full((120, 140, 3), 255, dtype=np.uint8)
        # Draw a colored cortical silhouette occupying >40% of the frame
        yy, xx = np.ogrid[:120, :140]
        ellipse = ((yy - 60) / 42.0) ** 2 + ((xx - 70) / 52.0) ** 2 <= 1.0
        img[ellipse] = [180, 180, 180]  # grey cortex
        hotspot = ((yy - 52) / 16.0) ** 2 + ((xx - (55 if hemi == "lh" else 85)) / 18.0) ** 2 <= 1.0
        img[hotspot] = [230, 80, 20]  # hot activation
        return _crop_and_validate_screenshot(img, label=label or f"{hemi}/{view}")


def test_source_3d_missing_pyvista_raises_import_error_without_v4_ref(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pyvista" or name.startswith("pyvista."):
            raise ModuleNotFoundError("No module named 'pyvista'", name="pyvista")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    stc = _make_stc()
    with pytest.raises(ImportError, match=r"brainplot\[source\]") as exc_info:
        bp.source.plot(stc, kind="cortex")
    assert "bp.source(spec)" not in str(exc_info.value)


def test_source_3d_missing_fsaverage_raises_file_not_found(monkeypatch, tmp_path: Path):
    import brainplot._render.source_3d as s3d

    monkeypatch.setattr(s3d, "_require_pyvista", lambda: object())
    stc = _make_stc()
    with pytest.raises(FileNotFoundError, match="fetch_fsaverage"):
        bp.source.cortex(stc, subjects_dir=tmp_path)


def test_blank_screenshot_detection_and_threshold_cmap():
    cmap = threshold_cmap("hot")
    assert cmap(0)[3] == pytest.approx(0.0)
    assert cmap(255)[3] == pytest.approx(1.0)

    all_white = np.full((100, 100, 3), 255, dtype=np.uint8)
    with pytest.raises(RuntimeError, match="Blank 3-D cortical brain render"):
        _crop_and_validate_screenshot(all_white, label="lh/lateral")

    all_black = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="Blank 3-D cortical brain render"):
        _crop_and_validate_screenshot(all_black, label="lh/lateral")

    uniform_grey = np.full((100, 100, 3), 128, dtype=np.uint8)
    with pytest.raises(RuntimeError, match="Blank 3-D cortical brain render"):
        _crop_and_validate_screenshot(uniform_grey, label="lh/lateral")

    uniform_float = np.zeros((100, 100, 3), dtype=np.float32)
    with pytest.raises(RuntimeError, match="Blank 3-D cortical brain render"):
        _crop_and_validate_screenshot(uniform_float, label="lh/lateral")


def test_source_cortical_composition_and_qa_with_mock_renderer(tmp_path: Path):
    stc = _make_stc()
    mock_r = _MockBrainRenderer()
    disp = bp.source.cortex(stc, hemi="both", views="lateral", time=0.1, title="Cortical dSPM", renderer=mock_r)
    try:
        assert isinstance(disp, bp.Display)
        assert disp.kind == "3d"
        assert mock_r.calls == [("lh", "lateral"), ("rh", "lateral")]
        titles = [ax.get_title() for ax in disp.fig.axes if ax.get_title()]
        assert "L" in titles and "R" in titles
        out_png = tmp_path / "cortical_3d.png"
        disp.save(out_png, dpi=150, validate_qa=True)
        assert out_png.is_file() and out_png.stat().st_size > 1000
    finally:
        disp.close()


def test_source_3d_mosaic_embedding_and_cli_list_types(capsys):
    stc = _make_stc()
    mock_r = _MockBrainRenderer()
    m = bp.mosaic([["brain", "env"]], figsize=(7.0, 2.8))
    try:
        d3 = bp.source.plot(stc, kind="cortex", ax=m.ax("brain"), renderer=mock_r)
        assert d3.ax is m.ax("brain")
        d2 = bp.source.plot(stc, kind="envelope", ax=m.ax("env"))
        assert d2.ax is m.ax("env")
    finally:
        import matplotlib.pyplot as plt

        plt.close(m.fig)

    rc = cli_main(["list-types"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "ortho" in out and "glassbrain" in out and "cortex" in out
    assert "raster_topomap" in out
    assert "bp.ica: topomap" in out


def test_signed_source_map_shows_both_directions_and_unsigned_warns():
    from brainplot._render.source_3d import signed_threshold_cmap

    cm = signed_threshold_cmap("RdBu_r", 2.0, 6.0)
    assert cm(0.5)[3] == 0.0 and cm(0.0)[3] == 1.0 and cm(1.0)[3] == 1.0
    assert cm(0.0)[2] > cm(0.0)[0] and cm(1.0)[0] > cm(1.0)[2]  # blue below, red above
    stc = _make_stc()
    stc.data = -np.abs(stc.data) - 5.0
    with pytest.warns(UserWarning, match="signed=True"):
        bp.source.plot(stc, kind="cortex", clim=(1, 6), renderer=_MockBrainRenderer()).close()
    d = bp.source.plot(stc, kind="cortex", clim=(1, 6), signed=True, cmap=None, renderer=_MockBrainRenderer())
    try:
        assert "−6" in " ".join(x.get_text() for a in d.fig.axes for x in a.get_xticklabels()).replace("-", "−")
    finally:
        d.close()


def test_smooth_vertex_values_and_camera_vectors():
    from scipy import sparse

    # Simple 4-vertex chain: 0 - 1 - 2 - 3
    adj = sparse.csr_matrix(
        [
            [0, 1, 0, 0],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
        ],
        dtype=float,
    )
    smoothed, active = _smooth_vertex_values(
        np.array([4.0]),
        np.array([0]),
        n_verts=4,
        adj=adj,
        smoothing_steps=2,
    )
    assert active.tolist() == [True, True, True, False]
    assert smoothed[0] == pytest.approx(4.0)
    assert smoothed[2] == pytest.approx(4.0)
    assert smoothed[3] == pytest.approx(0.0)

    assert _camera_vectors("lh", "lateral") == ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    assert _camera_vectors("rh", "lateral") == ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    assert _camera_vectors("lh", "medial") == ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    assert _camera_vectors("rh", "medial") == ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    assert _camera_vectors("lh", "dorsal") == ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0))
    assert _camera_vectors("rh", "ventral") == ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0))
