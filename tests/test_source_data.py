"""Tests for CSV source-data export (d.save('*.csv')) and .pptx export guidance."""

from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest

import brainplot as bp


def _make_evoked(seed: int = 0, shift: float = 0.0) -> mne.EvokedArray:
    rng = np.random.default_rng(seed)
    ch_names = ["Fz", "Cz", "Pz", "PO8", "O1", "O2"]
    info = mne.create_info(ch_names, sfreq=100.0, ch_types="eeg")
    info.set_montage("easycap-M1", on_missing="ignore")
    times = np.arange(-0.1, 0.4, 0.01)
    peak = np.exp(-0.5 * ((times - 0.25) / 0.05) ** 2) * (5e-6 + shift * 1e-6)
    data = np.vstack([peak + rng.normal(0, 0.2e-6, times.size) for _ in ch_names])
    return mne.EvokedArray(data, info, tmin=-0.1)


def test_waveform_source_data_matches_numpy_with_ci(tmp_path: Path):
    evs_a = [_make_evoked(i, shift=0.0) for i in range(4)]
    evs_b = [_make_evoked(10 + i, shift=2.0) for i in range(4)]
    d = bp.erp.waveform({"Met": evs_a, "Lit": evs_b}, picks="PO8", ci="se")
    try:
        csv_path = d.save(tmp_path / "waveform.csv")
        assert csv_path.exists()
        df = pd.read_csv(csv_path)
        assert {"panel", "condition", "electrode", "time_ms", "value", "unit", "low", "high"}.issubset(df.columns)

        ch_idx = evs_a[0].ch_names.index("PO8")
        arr_a = np.vstack([e.data[ch_idx] * 1e6 for e in evs_a])
        mean_a = arr_a.mean(axis=0)
        se_a = arr_a.std(axis=0, ddof=1) / np.sqrt(arr_a.shape[0])

        sub_a = df[df["condition"] == "Met"].reset_index(drop=True)
        assert np.allclose(sub_a["time_ms"].to_numpy(), evs_a[0].times * 1000.0, atol=1e-6)
        assert np.allclose(sub_a["value"].to_numpy(), mean_a, atol=1e-6)
        assert np.allclose(sub_a["low"].to_numpy(), mean_a - se_a, atol=1e-6)
        assert np.allclose(sub_a["high"].to_numpy(), mean_a + se_a, atol=1e-6)
        assert (sub_a["electrode"] == "PO8").all()
    finally:
        d.close()


def test_difference_and_gfp_source_data_match_numpy(tmp_path: Path):
    ev_a = _make_evoked(1, shift=0.0)
    ev_b = _make_evoked(2, shift=2.0)
    d_diff = bp.erp.difference({"Met": ev_a, "Lit": ev_b}, picks="PO8")
    try:
        df_diff = pd.read_csv(d_diff.save(tmp_path / "diff.csv"))
        ch_idx = ev_a.ch_names.index("PO8")
        expected = (ev_a.data[ch_idx] - ev_b.data[ch_idx]) * 1e6
        assert np.allclose(df_diff["value"].to_numpy(), expected, atol=1e-6)
    finally:
        d_diff.close()

    d_gfp = bp.erp.gfp({"Met": ev_a, "Lit": ev_b})
    try:
        df_gfp = pd.read_csv(d_gfp.save(tmp_path / "gfp.csv"))
        expected_met = (ev_a.data * 1e6).std(axis=0)
        sub_met = df_gfp[df_gfp["condition"] == "Met"]
        assert np.allclose(sub_met["value"].to_numpy(), expected_met, atol=1e-6)
    finally:
        d_gfp.close()


def test_topomap_and_waveform_topomap_source_data_match_numpy(tmp_path: Path):
    ev_a = _make_evoked(1, shift=0.0)
    ev_b = _make_evoked(2, shift=2.0)

    dt = bp.topo.topomap(ev_a, times=0.25)
    try:
        df_t = pd.read_csv(dt.save(tmp_path / "topo.csv"))
        t_idx = int(np.argmin(np.abs(ev_a.times - 0.25)))
        expected = ev_a.data[:, t_idx] * 1e6
        assert list(df_t["electrode"]) == ev_a.ch_names
        assert np.allclose(df_t["value"].to_numpy(), expected, atol=1e-6)
    finally:
        dt.close()

    dc = bp.erp.waveform_topomap({"Met": ev_a, "Lit": ev_b}, picks="PO8", windows=(0.20, 0.30))
    try:
        df_c = pd.read_csv(dc.save(tmp_path / "combo.csv"))
        assert set(df_c["panel"].astype(str)) >= {"a", "b"}
        ch_idx = ev_a.ch_names.index("PO8")
        wf_met = df_c[(df_c["panel"] == "a") & (df_c["condition"] == "Met")]
        assert np.allclose(wf_met["value"].to_numpy(), ev_a.data[ch_idx] * 1e6, atol=1e-6)
        topo_b = df_c[df_c["panel"] == "b"]
        assert set(topo_b["electrode"]) == set(ev_a.ch_names)
    finally:
        dc.close()


def test_behavior_bar_points_raincloud_source_data_anonymized_and_exact(tmp_path: Path):
    df_in = pd.DataFrame(
        {
            "subject": ["Alice_01", "Bob_02", "Carol_03", "Dave_04"] * 2,
            "cond": ["Met"] * 4 + ["Lit"] * 4,
            "rt_ms": [410.0, 425.0, 390.0, 440.0, 510.0, 530.0, 495.0, 520.0],
        }
    )

    for kind in ("bar", "points", "raincloud"):
        fn = getattr(bp.behavior, kind)
        d = fn(df_in, x="cond", y="rt_ms")
        try:
            out = d.save(tmp_path / f"{kind}.csv")
            txt = out.read_text(encoding="utf-8")
            # Never leak real subject IDs or names
            for secret in ("Alice_01", "Bob_02", "Carol_03", "Dave_04"):
                assert secret not in txt
            df_out = pd.read_csv(out)
            people = df_out[df_out["person"].notna() & (df_out["person"] != "")]
            assert set(people["person"]) == {"person 1", "person 2", "person 3", "person 4"}
            met_vals = people[people["condition"] == "Met"]["value"].to_numpy()
            assert np.allclose(met_vals, np.array([410.0, 425.0, 390.0, 440.0]))
            # Check summary row matches numpy
            summary = df_out[df_out["person"].isna() | (df_out["person"] == "")]
            met_sum = float(summary[summary["condition"] == "Met"]["value"].iloc[0])
            expected_sum = (
                float(np.median([410.0, 425.0, 390.0, 440.0]))
                if kind == "raincloud"
                else float(np.mean([410.0, 425.0, 390.0, 440.0]))
            )
            assert np.isclose(met_sum, expected_sum, atol=1e-6)
        finally:
            d.close()


def test_raster_source_data_matches_numpy(tmp_path: Path):
    rng = np.random.default_rng(42)
    ch_names = ["Fz", "Cz", "Pz", "PO8"]
    times = np.linspace(-0.1, 0.3, 20)
    t_mat = rng.normal(0, 1.5, size=(len(ch_names), times.size))
    d = bp.stats.raster(t_mat, times=times, ch_names=ch_names, statistic="t")
    try:
        df = pd.read_csv(d.save(tmp_path / "raster.csv"))
        assert len(df) == len(ch_names) * times.size
        sub_pz = df[df["electrode"] == "Pz"]
        assert np.allclose(sub_pz["value"].to_numpy(), t_mat[2], atol=1e-6)
        assert np.allclose(sub_pz["time_ms"].to_numpy(), times * 1000.0, atol=1e-6)
    finally:
        d.close()


def test_unsupported_figure_csv_raises_clear_error_without_empty_file(tmp_path: Path):
    rng = np.random.default_rng(0)
    mat = rng.normal(0, 1.0, size=(5, 5))
    d = bp.stats.connectivity(mat, labels=["A", "B", "C", "D", "E"])
    try:
        dest = tmp_path / "unsupported.csv"
        with pytest.raises(ValueError, match="source data CSV"):
            d.save(dest)
        assert not dest.exists()
    finally:
        d.close()


def test_pptx_export_refused_with_svg_and_ppt_context_guidance(tmp_path: Path):
    ev = _make_evoked(1)
    d = bp.erp.waveform(ev, picks="PO8")
    try:
        dest = tmp_path / "slide.pptx"
        with pytest.raises(ValueError) as exc_info:
            d.save(dest)
        msg = str(exc_info.value)
        assert "SVG" in msg
        assert "Convert to Shape" in msg
        assert "ppt_context" in msg
        assert not dest.exists()
    finally:
        d.close()


def test_times_are_milliseconds_whatever_the_axis_is_called(tmp_path):
    face = bp.datasets.n170_average()["Face"]
    bp.erp.waveform(face, picks="PO8", xlabel="时间 (ms)").save(tmp_path / "wave.csv")
    assert np.allclose(pd.read_csv(tmp_path / "wave.csv")["time_ms"], face.times * 1000)


def test_a_spectrum_has_no_time_column(tmp_path):
    trials, _ = bp.datasets.n170_trials()
    bp.tfr.psd(trials.compute_psd(verbose="ERROR")).save(tmp_path / "psd.csv")
    table = pd.read_csv(tmp_path / "psd.csv")
    assert "time_ms" not in table and table["x"].max() == 128  # Hz


def test_an_mne_cluster_result_needs_no_picks():
    face = bp.datasets.n170_average()["Face"]
    result = (np.zeros(face.times.size), [(np.array([3, 4]),)], np.array([0.01]), np.zeros(100))
    assert len(bp.erp.waveform(face, mask=result).fig.axes) == len(bp.erp.waveform(face).fig.axes) == 3
