"""Proof tests for Insight c964dc89-a993-4e37-bb36-8ccb15dd9735:
Dedicated bp.ica namespace (components, properties), bp.plot(ica) dispatch, and *-ica.fif ingestion.
"""

from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import pytest

import brainplot as bp


def _make_fitted_ica_and_epochs() -> tuple[mne.preprocessing.ICA, mne.Epochs]:
    rng = np.random.default_rng(123)
    ch_names = ["Fp1", "Fp2", "F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "O2"]
    sfreq = 100.0
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    info.set_montage("colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020")

    n_epochs, n_ch, n_times = 12, len(ch_names), 100
    t = np.arange(n_times) / sfreq
    # Structured latent sources so ICA converges cleanly and quickly
    s0 = np.sin(2 * np.pi * 10.0 * t)[None, :] + 0.1 * rng.normal(size=(n_epochs, n_times))
    s1 = np.cos(2 * np.pi * 6.0 * t)[None, :] + 0.1 * rng.normal(size=(n_epochs, n_times))
    s2 = np.exp(-((t - 0.35) ** 2) / 0.005)[None, :] + 0.1 * rng.normal(size=(n_epochs, n_times))
    mixing = rng.normal(0.0, 1e-5, size=(n_ch, 3))
    data = np.einsum("cn,ent->ect", mixing, np.stack([s0, s1, s2], axis=1)) + rng.normal(
        0.0, 1e-6, size=(n_epochs, n_ch, n_times)
    )
    events = np.column_stack(
        [np.arange(n_epochs) * n_times, np.zeros(n_epochs, dtype=int), np.ones(n_epochs, dtype=int)]
    )
    epochs = mne.EpochsArray(data, info, events=events, tmin=-0.2, verbose="error")

    ica = mne.preprocessing.ICA(n_components=4, random_state=42, max_iter=200, verbose="error")
    ica.fit(epochs, verbose="error")
    ica.exclude = [1]
    return ica, epochs


def test_ica_lazy_export_and_cli_list_types():
    assert "ica" in bp.__all__
    assert hasattr(bp, "ica")
    assert hasattr(bp.ica, "plot")
    assert hasattr(bp.ica, "components")
    assert hasattr(bp.ica, "properties")


def test_ica_components_grid_and_exclude_styling(tmp_path: Path):
    ica, _ = _make_fitted_ica_and_epochs()
    disp = bp.plot(ica)
    try:
        assert isinstance(disp, bp.Display)
        assert disp.kind == "ica_components"
        titles = [ax.get_title() for ax in disp.fig.axes if ax.get_title()]
        assert any("ICA000" in t for t in titles)
        assert any("ICA001" in t and "excl" in t for t in titles)
        out_png = tmp_path / "ica_components.png"
        disp.save(out_png, dpi=150, validate_qa=True)
        assert out_png.is_file() and out_png.stat().st_size > 1000
    finally:
        disp.close()


def test_ica_properties_four_panel_mosaic_and_qa(tmp_path: Path):
    ica, epochs = _make_fitted_ica_and_epochs()
    disp = bp.plot(ica, inst=epochs, picks=[0])
    try:
        assert isinstance(disp, bp.Display)
        assert disp.kind == "ica_properties"
        # Topomap + ERP image (with bottom trace) + PSD + Variance (+ colorbars)
        assert len(disp.fig.axes) >= 4
        ylabels = [ax.get_ylabel() for ax in disp.fig.axes if ax.get_ylabel()]
        assert not any("µV" in lbl or "uV" in lbl for lbl in ylabels)
        assert any("a.u." in lbl for lbl in ylabels)
        out_png = tmp_path / "ica_properties.png"
        disp.save(out_png, dpi=150, validate_qa=True)
        assert out_png.is_file() and out_png.stat().st_size > 1000
    finally:
        disp.close()


def test_ica_properties_missing_inst_raises_value_error():
    ica, _ = _make_fitted_ica_and_epochs()
    with pytest.raises(ValueError, match=r"inst=.*Epochs.*Raw"):
        bp.ica.properties(ica)


def test_ica_fif_inspect_load_and_plot(tmp_path: Path):
    ica, _ = _make_fitted_ica_and_epochs()
    ica_path = tmp_path / "sub-01-ica.fif"
    ica.save(ica_path, overwrite=True, verbose="error")

    report = bp.inspect(ica_path)
    assert report["software"] == "mne"
    assert report["artifact_type"] == "ica"
    assert "brainplot.ica" in report["recommended_modules"]

    bundle = bp.load(ica_path)
    assert bundle.artifact_type == "ica"
    assert bundle.aux["n_components"] == 4
    assert bundle.aux["exclude"] == [1]

    disp = bp.plot(bundle)
    try:
        assert isinstance(disp, bp.Display)
        assert disp.kind == "ica_components"
        out_png = tmp_path / "ica_from_bundle.png"
        disp.save(out_png, dpi=150, validate_qa=True)
        assert out_png.is_file()
    finally:
        disp.close()
