"""Comprehensive offline tests for the Universal Multi-Software Analysis Output Reader.

Covers Cartool (.ep, .eph, .seg, .xyz, .els), FieldTrip (.mat v5 timelock/freq/source/stat/elec
and v7.3 error handling), EEGLAB (.set embedded & external .fdt, .study/.daterp/.datersp/.datspec),
BESA (.avr, .mul, .tfc, .elp, BESA Statistics cluster projects), file-fingerprint auto-triage,
lossless numerical fidelity, strict zero-guess validation, and end-to-end plotting/handoff.
"""

from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import stats as scipy_stats
from scipy.io import savemat

import brainplot as bp
from brainplot.ingest import (
    AnalysisBundle,
    IngestionValidationError,
    InspectionReport,
    inspect_path,
    load_analysis,
    plot_loaded,
    read_besa,
    read_cartool,
    read_eeglab,
    read_fieldtrip,
)

# ---------------------------------------------------------------------------
# Deterministic offline fixture builders (stored in tmp_path, zero binary bloat)
# ---------------------------------------------------------------------------

CH_4 = ["Fz", "C3", "C4", "Pz"]
XYZ_MM_4 = np.array(
    [
        [0.0, 72.0, 62.0],
        [-58.0, 6.0, 75.0],
        [61.0, -5.0, 72.0],
        [2.0, -68.0, 66.0],
    ],
    dtype=np.float64,
)
ELP_SPHERICAL_4 = [
    "EEG Fz 45.000 90.000",
    "EEG C3 45.000 180.000",
    "EEG C4 45.000 0.000",
    "EEG Pz 45.000 -90.000",
]


def _write_cartool_xyz(path: Path, ch_names: list[str] = CH_4, coords_mm: np.ndarray = XYZ_MM_4) -> Path:
    lines = [f"{len(ch_names)} 95.0"]
    for name, (x, y, z) in zip(ch_names, coords_mm):
        lines.append(f"{x:.4f} {y:.4f} {z:.4f} {name}")
    path.write_text("\n".join(lines) + "\n", encoding="utf8")
    return path


def _write_cartool_els(path: Path, ch_names: list[str] = CH_4, coords_mm: np.ndarray = XYZ_MM_4) -> Path:
    mid = len(ch_names) // 2
    lines = [
        "ES01",
        str(len(ch_names)),
        "2",
        "Anterior",
        str(mid),
        "2",
    ]
    for name, (x, y, z) in zip(ch_names[:mid], coords_mm[:mid]):
        lines.append(f"{x:.4f} {y:.4f} {z:.4f} {name}")
    lines += ["Posterior", str(len(ch_names) - mid), "2"]
    for name, (x, y, z) in zip(ch_names[mid:], coords_mm[mid:]):
        lines.append(f"{x:.4f} {y:.4f} {z:.4f} {name}")
    path.write_text("\n".join(lines) + "\n", encoding="utf8")
    return path


def _write_cartool_ep(path: Path, data_time_chan: np.ndarray) -> Path:
    lines = [" ".join(f"{v:.8f}" for v in row) for row in data_time_chan]
    path.write_text("\n".join(lines) + "\n", encoding="utf8")
    return path


def _write_cartool_eph(path: Path, data_time_chan: np.ndarray, sfreq: float) -> Path:
    n_tf, n_ch = data_time_chan.shape
    lines = [f"{n_ch} {n_tf} {sfreq:g}"]
    lines += [" ".join(f"{v:.8f}" for v in row) for row in data_time_chan]
    path.write_text("\n".join(lines) + "\n", encoding="utf8")
    return path


def _write_cartool_seg(
    path: Path,
    gfp: np.ndarray,
    dis: np.ndarray,
    labels: np.ndarray,
    gev: np.ndarray,
    n_clusters: int = 4,
) -> Path:
    n_tf = len(labels)
    lines = [
        f"{n_clusters} 1 {n_tf}",
        "1_Gfp 1_Dis 1_Seg 1_Gev",
    ]
    for i in range(n_tf):
        lines.append(f"{gfp[i]:.6f} {dis[i]:.6f} {int(labels[i])} {gev[i]:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf8")
    return path


def _write_besa_cluster_project(root: Path) -> dict[str, Any]:
    """Deterministic BESA Statistics cluster project matching besa_to_run.py format."""
    rng = np.random.default_rng(42)
    n_subj, n_t, n_ch = 4, 8, len(CH_4)
    times = np.linspace(0.0, 14.0, n_t)
    go = rng.normal(0.0, 0.4, (n_subj, n_t, n_ch))
    nogo = go + rng.normal(0.0, 0.02, go.shape)
    nogo[:, 2:5, 1] += 2.2  # Cz
    nogo[:, 2:5, 2] += 2.2  # Pz
    nogo[:, 1, 0] += 1.0  # Fz

    t_stat = np.array(
        [[scipy_stats.ttest_rel(nogo[:, ti, ci], go[:, ti, ci]).statistic for ti in range(n_t)] for ci in range(n_ch)]
    )
    ids = np.full((n_ch, n_t), -1, dtype=int)
    ids[1, 2:5] = 0
    ids[2, 2:5] = 0
    ids[0, 1] = 1
    c_vals = [float(t_stat[ids == k].sum()) for k in (0, 1)]
    c_p = [0.008, 0.42]

    root.mkdir(parents=True, exist_ok=True)
    (root / "channels.elp").write_text("\n".join(ELP_SPHERICAL_4) + "\n", encoding="utf8")

    def _mat(vals: np.ndarray, fmt: str, dtype: str) -> str:
        body = "\n".join(";".join(fmt % v for v in row) for row in vals)
        return f'<Matrix DataType="{dtype}" DimsSizes="{vals.shape[0]};{vals.shape[1]}" NumDims="2">{body}</Matrix>'

    def _arr(vals: list[float]) -> str:
        return f'<Array DataType="float" ValidSize="{len(vals)}">' + ";".join(f"{v:g}" for v in vals) + "</Array>"

    (root / "Paired_Results.dat").write_text(
        "<StatResults>\n<TValues>\n"
        + _mat(t_stat, "%.8f", "float")
        + "\n</TValues>\n<ClusterValues>\n"
        + _arr(c_vals)
        + "\n</ClusterValues>\n<ClusterIDs>\n"
        + _mat(ids, "%d", "int")
        + "\n</ClusterIDs>\n<ClusterProbabilities>\n"
        + _arr(c_p)
        + "\n</ClusterProbabilities>\n</StatResults>\n",
        encoding="utf8",
    )

    table = [
        "sep=;",
        "BESA Statistics cluster summary report",
        "",
        "Project settings:",
        f"Start time = {times[0]:g}",
        f"End time = {times[-1]:g}",
        "Neighbor Distance = 4.6",
        "Cluster Alpha = 0.05",
        "Number of Permutations = 200",
        "Right-tail cluster threshold value = 1",
        "Left-tail cluster threshold value = -1",
        "",
        "Cluster ID;p-value;Cluster value;Mean for NoGO;Mean for GO;Start Time;End Time;"
        "maximum t-value;latency at maximum;channel at maximum",
    ]
    ch_rows = []
    for k, pval in ((1, c_p[0]), (2, c_p[1])):
        m = ids == (k - 1)
        flat, where = t_stat[m], np.argwhere(m)
        peak = int(np.argmax(flat) if c_vals[k - 1] > 0 else np.argmin(flat))
        span = times[m.any(0)]
        table.append(
            ";".join(
                [
                    f"Cluster {k}",
                    f"{pval:g}",
                    f"{c_vals[k - 1]:g}",
                    f"{nogo[:, m.T].mean():g}",
                    f"{go[:, m.T].mean():g}",
                    f"{span.min():g}",
                    f"{span.max():g}",
                    f"{flat[peak]:g}",
                    f"{times[where[peak][1]]:g}",
                    CH_4[where[peak][0]],
                ]
            )
        )
        ch_rows.append(
            f"Cluster {k};" + ";".join(c for c in CH_4 if c in {CH_4[ci] for ci in np.flatnonzero(m.any(1))})
        )
    (root / "cluster_summary.csv").write_text("\n".join(table) + "\n\n" + "\n".join(ch_rows) + "\n", encoding="utf8")
    return {"t_stat": t_stat, "ids": ids, "times": times, "cluster_p": c_p}


# ===========================================================================
# 1. Cartool Reader Tests
# ===========================================================================


class TestCartoolReader:
    def test_ep_with_xyz_lossless_and_evoked(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(1)
        raw_tc = rng.normal(0.0, 5.0, (50, 4))  # (time, chan)
        ep_path = _write_cartool_ep(tmp_path / "erp.ep", raw_tc)
        xyz_path = _write_cartool_xyz(tmp_path / "erp.xyz")

        bundle = read_cartool(ep_path, coords_path=xyz_path, sfreq=250.0, tmin_ms=-100.0)
        assert isinstance(bundle, AnalysisBundle)
        assert bundle.software == "cartool"
        assert bundle.artifact_type == "waveforms"
        assert bundle.provenance.recomputed is False
        assert bundle.data.shape == (4, 50)
        assert np.allclose(bundle.data, raw_tc.T, atol=1e-6)
        assert bundle.ch_names == CH_4
        assert bundle.montage is not None
        assert np.allclose(bundle.montage.positions, XYZ_MM_4 * 0.001, atol=1e-6)
        assert "transpose:time_chan->chan_time" in bundle.provenance.transforms
        assert any("coord_unit:mm->m" in t for t in bundle.provenance.transforms)

        evoked = bundle.to_mne_evoked()
        assert evoked.data.shape == (4, 50)
        assert np.allclose(evoked.data * 1e6, raw_tc.T, atol=1e-6)
        assert np.isclose(evoked.tmin, -0.1)

    def test_eph_waveforms_and_els_multi_cluster(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(2)
        raw_tc = rng.normal(0.0, 3.0, (40, 4))
        eph_path = _write_cartool_eph(tmp_path / "grand_avg.eph", raw_tc, sfreq=200.0)
        els_path = _write_cartool_els(tmp_path / "setup.els")

        bundle = load_analysis(eph_path, coords_path=els_path, tmin_ms=0.0)
        assert bundle.artifact_type == "waveforms"
        assert bundle.sfreq == 200.0
        assert bundle.ch_names == CH_4
        assert np.allclose(bundle.data, raw_tc.T, atol=1e-6)
        assert bundle.montage is not None and bundle.montage.positions.shape == (4, 3)

    def test_eph_templates_and_backfit_handoff(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(3)
        templates = rng.normal(0.0, 1.0, (4, 4))  # 4 microstates x 4 channels
        eph_path = _write_cartool_eph(tmp_path / "templates_k4.eph", templates, sfreq=0.0)
        _write_cartool_xyz(tmp_path / "templates_k4.xyz")

        # Auto-pair .xyz by stem
        bundle = load_analysis(eph_path)
        assert bundle.artifact_type == "templates"
        assert bundle.data.shape == (4, 4)
        assert np.allclose(bundle.data, templates, atol=1e-6)
        assert bundle.state_names == ["S1", "S2", "S3", "S4"]

        # Hand off directly to brainplot.microstate.segment()
        backfit = bundle.to_cartool_backfit_payload()
        assert backfit["recomputed"] is False
        assert np.allclose(backfit["centers"], templates, atol=1e-6)
        wave = rng.normal(0.0, 2.0, (4, 60))
        labels = bp.microstate.segment(wave, backfit["centers_unit"], sfreq=200.0, min_ms=10.0, sensitive=False)
        assert labels.shape == (60,)

    def test_seg_lossless_and_slide_payloads(self, tmp_path: Path) -> None:
        n_tf = 40
        gfp = np.linspace(1.0, 5.0, n_tf)
        dis = np.linspace(0.2, 0.9, n_tf)
        labels = np.array([(i // 10) + 1 for i in range(n_tf)], dtype=int)
        gev = np.full(n_tf, 0.72)
        seg_path = _write_cartool_seg(tmp_path / "backfit.seg", gfp, dis, labels, gev, n_clusters=4)

        bundle = read_cartool(seg_path, sfreq=250.0, tmin_ms=0.0)
        assert bundle.artifact_type == "segmentation"
        assert bundle.provenance.recomputed is False
        assert np.array_equal(bundle.data, labels)
        assert np.allclose(bundle.aux["gfp"], gfp, atol=1e-6)
        assert np.allclose(bundle.aux["dissimilarity"], dis, atol=1e-6)
        assert np.allclose(bundle.aux["gev"], gev, atol=1e-6)

        s14 = bundle.to_slide14_payload()
        assert s14["plugin"] == "microstate_approach_gfp"
        assert np.allclose(s14["gfp"], gfp, atol=1e-6)
        s15 = bundle.to_slide15_payload()
        assert s15["plugin"] == "microstate_approach_share"
        assert np.isclose(sum(s15["occupancy"].values()), 1.0)
        assert np.isclose(s15["occupancy"]["S1"], 0.25)

    def test_directory_auto_pairing(self, tmp_path: Path) -> None:
        cdir = tmp_path / "cartool_export"
        cdir.mkdir()
        raw_tc = np.ones((20, 4)) * 2.5
        _write_cartool_eph(cdir / "subj01.eph", raw_tc, sfreq=100.0)
        _write_cartool_xyz(cdir / "cap4.xyz")

        rep = inspect_path(cdir)
        assert rep.software == "cartool"
        assert rep.artifact_type == "waveforms"
        assert len(rep.companion_files) == 1

        bundle = load_analysis(cdir)
        assert bundle.ch_names == CH_4
        assert bundle.montage is not None
        assert np.allclose(bundle.data, raw_tc.T)

    def test_ep_vs_eph_contract_differences(self, tmp_path: Path) -> None:
        from brainplot._readers import read_ep, read_eph

        rng = np.random.default_rng(7)
        raw_tc = rng.normal(0.0, 2.0, (12, 4))
        ep_path = _write_cartool_ep(tmp_path / "wave.ep", raw_tc)
        eph_wave_path = _write_cartool_eph(tmp_path / "wave.eph", raw_tc, sfreq=250.0)
        eph_zero_path = _write_cartool_eph(tmp_path / "tpl.eph", raw_tc[:4], sfreq=0.0)
        xyz_4 = _write_cartool_xyz(tmp_path / "cap4.xyz")
        xyz_3 = _write_cartool_xyz(tmp_path / "cap3.xyz", ch_names=CH_4[:3], coords_mm=XYZ_MM_4[:3])

        # 1. Channel-count validation context strings
        with pytest.raises(IngestionValidationError, match=r"\.ep columns vs coordinate file"):
            read_ep(ep_path, coords_path=xyz_3, sfreq=250.0)
        with pytest.raises(IngestionValidationError, match=r"\.eph header vs coordinate file"):
            read_eph(eph_wave_path, coords_path=xyz_3)

        # 2. Companion file ordering: read_ep keeps companion .eph before coordinate files; read_eph has none
        ep_paired = read_ep(ep_path, header_path=eph_wave_path, coords_path=xyz_4)
        assert ep_paired.provenance.companion_files == [str(eph_wave_path), str(xyz_4)]
        eph_bundle = read_eph(eph_wave_path, coords_path=xyz_4)
        assert eph_bundle.provenance.companion_files == [str(xyz_4)]

        # 3. Template metadata: read_ep preserves positive sfreq without extra; read_eph sets sfreq=None + extra
        ep_tpl = read_ep(ep_path, sfreq=250.0, is_templates=True)
        assert ep_tpl.artifact_type == "templates"
        assert ep_tpl.sfreq == 250.0
        assert ep_tpl.provenance.extra == {}

        eph_tpl = read_eph(eph_wave_path, is_templates=True)
        assert eph_tpl.artifact_type == "templates"
        assert eph_tpl.sfreq is None
        assert eph_tpl.provenance.extra == {"eph_header_sfreq": 250.0}

        # 4. Waveform sfreq validation: read_ep allows sfreq=None; read_eph requires positive sfreq
        ep_no_sfreq = read_ep(ep_path, is_templates=False, sfreq=None)
        assert ep_no_sfreq.artifact_type == "waveforms"
        assert ep_no_sfreq.sfreq is None
        assert ep_no_sfreq.times_ms is None

        with pytest.raises(IngestionValidationError):
            read_eph(eph_zero_path, is_templates=False)


# ===========================================================================
# 2. FieldTrip Reader Tests
# ===========================================================================


class TestFieldTripReader:
    def test_timelock_with_elec_unit_calibration(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(10)
        avg = rng.normal(0.0, 4.0, (4, 50))
        time_s = np.linspace(-0.1, 0.39, 50)
        ft_struct = {
            "avg": avg,
            "var": np.abs(avg) * 0.1,
            "dof": np.full_like(avg, 20.0),
            "time": time_s,
            "label": np.array(CH_4, dtype=object),
            "fsample": 100.0,
            "dimord": "chan_time",
            "elec": {
                "elecpos": XYZ_MM_4,
                "label": np.array(CH_4, dtype=object),
                "unit": "mm",
            },
        }
        p = tmp_path / "timelock.mat"
        savemat(p, {"tl": ft_struct})

        bundle = load_analysis(p)
        assert bundle.software == "fieldtrip"
        assert bundle.artifact_type == "waveforms"
        assert bundle.provenance.recomputed is False
        assert np.allclose(bundle.data, avg)
        assert np.allclose(bundle.times_ms, time_s * 1000.0)
        assert "time_unit:s->ms(*1000)" in bundle.provenance.transforms
        assert "coord_unit:mm->m(*0.001)" in bundle.provenance.transforms
        assert bundle.montage is not None
        assert np.allclose(bundle.montage.positions, XYZ_MM_4 * 0.001)

    def test_freq_tfr_respects_permuted_dimord(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(11)
        # Store in non-canonical (time, freq, chan) order with explicit dimord
        n_t, n_f, n_ch = 30, 8, 4
        pow_tfc = rng.normal(0.0, 1.5, (n_t, n_f, n_ch))
        freqs = np.linspace(4.0, 32.0, n_f)
        times_s = np.linspace(0.0, 0.58, n_t)
        p = tmp_path / "freq_tfr.mat"
        savemat(
            p,
            {
                "tfr": {
                    "powspctrm": pow_tfc,
                    "freq": freqs,
                    "time": times_s,
                    "label": np.array(CH_4, dtype=object),
                    "dimord": "time_freq_chan",
                }
            },
        )

        bundle = read_fieldtrip(p)
        assert bundle.artifact_type == "tfr"
        assert bundle.data.shape == (n_ch, n_f, n_t)
        assert np.allclose(bundle.data, np.transpose(pow_tfc, (2, 1, 0)))
        assert "transpose:time_freq_chan->chan_freq_time" in bundle.provenance.transforms

    def test_source_and_stat_and_elec(self, tmp_path: Path) -> None:
        # Source
        pos_mm = np.array([[10.0, 20.0, 30.0], [-10.0, 20.0, 30.0], [0.0, -15.0, 40.0]])
        pow_src = np.linspace(0.5, 2.5, 3 * 12).reshape(3, 12)
        t_s = np.linspace(0.0, 0.22, 12)
        p_src = tmp_path / "source.mat"
        savemat(
            p_src,
            {
                "src": {
                    "pos": pos_mm,
                    "inside": np.array([1, 1, 1]),
                    "unit": "mm",
                    "time": t_s,
                    "avg": {"pow": pow_src},
                }
            },
        )
        b_src = load_analysis(p_src)
        assert b_src.artifact_type == "source"
        assert np.allclose(b_src.data, pow_src)
        assert np.allclose(b_src.aux["pos"], pos_mm * 0.001)

        # Stat
        stat_mat = np.linspace(-3.0, 3.5, 4 * 20).reshape(4, 20)
        mask = np.abs(stat_mat) > 2.0
        prob = np.where(mask, 0.01, 0.5)
        p_stat = tmp_path / "stat.mat"
        savemat(
            p_stat,
            {
                "stat": {
                    "stat": stat_mat,
                    "prob": prob,
                    "mask": mask.astype(np.uint8),
                    "time": np.linspace(0.0, 0.38, 20),
                    "label": np.array(CH_4, dtype=object),
                    "dimord": "chan_time",
                    "posclusters": {"prob": 0.01, "clusterstat": 42.5},
                    "posclusterslabelmat": mask.astype(int),
                }
            },
        )
        b_stat = load_analysis(p_stat)
        assert b_stat.artifact_type == "stats"
        assert np.allclose(b_stat.data, stat_mat)
        assert np.array_equal(b_stat.aux["sig_mask"], mask)
        assert len(b_stat.aux["posclusters"]) == 1

        # Standalone elec in cm -> m
        p_elec = tmp_path / "elec.mat"
        savemat(
            p_elec,
            {"elec": {"elecpos": XYZ_MM_4 * 0.1, "label": np.array(CH_4, dtype=object), "unit": "cm"}},
        )
        b_elec = load_analysis(p_elec)
        assert b_elec.artifact_type == "montage"
        assert np.allclose(b_elec.data, XYZ_MM_4 * 0.001)

    def test_v73_hdf5_missing_h5py_gives_clear_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_v73 = tmp_path / "v73.mat"
        fake_v73.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 120)

        real_import = builtins.__import__

        def _block_h5py(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "h5py":
                raise ImportError("No module named 'h5py'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _block_h5py)
        with pytest.raises(ImportError, match="MATLAB v7.3"):
            read_fieldtrip(fake_v73)


# ===========================================================================
# 3. EEGLAB Reader Tests
# ===========================================================================


class TestEEGLABReader:
    def _make_chanlocs(self) -> np.ndarray:
        dtype = [("labels", "O"), ("X", "f8"), ("Y", "f8"), ("Z", "f8")]
        arr = np.empty((4,), dtype=dtype)
        for i, name in enumerate(CH_4):
            # EEGLAB ALS: X=nose (MNE Y), Y=left (MNE -X), Z=up (MNE Z)
            arr[i] = (name, XYZ_MM_4[i, 1], -XYZ_MM_4[i, 0], XYZ_MM_4[i, 2])
        return arr

    def test_set_embedded_and_external_fdt(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(20)
        nbchan, pnts, trials = 4, 40, 6
        raw_ctt = rng.normal(0.0, 3.0, (nbchan, pnts, trials)).astype(np.float32)
        times_ms = np.linspace(-100.0, 290.0, pnts)
        chanlocs = self._make_chanlocs()

        # 1. Embedded .set
        p_emb = tmp_path / "embedded.set"
        savemat(
            p_emb,
            {
                "EEG": {
                    "nbchan": nbchan,
                    "pnts": pnts,
                    "trials": trials,
                    "srate": 100.0,
                    "times": times_ms,
                    "chanlocs": chanlocs,
                    "data": raw_ctt,
                }
            },
        )
        b_emb = load_analysis(p_emb)
        assert b_emb.software == "eeglab"
        assert b_emb.artifact_type == "epochs"
        assert b_emb.data.shape == (trials, nbchan, pnts)
        assert np.allclose(b_emb.data, np.transpose(raw_ctt, (2, 0, 1)), atol=1e-5)
        assert b_emb.ch_names == CH_4
        assert b_emb.montage is not None
        assert np.allclose(b_emb.montage.positions, XYZ_MM_4 * 0.001, atol=1e-6)

        # Averaged ERP view must not mutate raw epoched data
        erp_payload = b_emb.to_erp_payload()
        assert erp_payload["data"].shape == (nbchan, pnts)
        assert np.allclose(erp_payload["data"], b_emb.data.mean(axis=0))
        assert b_emb.data.shape == (trials, nbchan, pnts)

        # 2. Externalized .fdt (Fortran-order float32)
        fdt_path = tmp_path / "external.fdt"
        raw_ctt.ravel(order="F").tofile(fdt_path)
        p_ext = tmp_path / "external.set"
        savemat(
            p_ext,
            {
                "EEG": {
                    "nbchan": nbchan,
                    "pnts": pnts,
                    "trials": trials,
                    "srate": 100.0,
                    "xmin": -0.1,
                    "chanlocs": chanlocs,
                    "data": "external.fdt",
                }
            },
        )
        b_ext = read_eeglab(p_ext)
        assert str(fdt_path) in b_ext.provenance.companion_files
        assert "binary_read:fdt_float32_fortran" in b_ext.provenance.transforms
        assert np.allclose(b_ext.data, np.transpose(raw_ctt, (2, 0, 1)), atol=1e-6)

    def test_study_daterp_and_datersp(self, tmp_path: Path) -> None:
        times_ms = np.linspace(-50.0, 240.0, 30)
        erp_a = np.linspace(-2.0, 4.0, 4 * 30).reshape(4, 30)
        savemat(
            tmp_path / "condA.daterp",
            {
                "times": times_ms,
                "chanlabels": np.array(CH_4, dtype=object),
                "chan1": erp_a[0],
                "chan2": erp_a[1],
                "chan3": erp_a[2],
                "chan4": erp_a[3],
                "condition": "Target",
            },
        )
        b_erp = load_analysis(tmp_path / "condA.daterp")
        assert b_erp.artifact_type == "waveforms"
        assert np.allclose(b_erp.data, erp_a)
        assert b_erp.ch_names == CH_4

        freqs = np.linspace(4.0, 30.0, 6)
        ersp = np.ones((4, 6, 30)) * 1.5
        savemat(
            tmp_path / "condA.datersp",
            {
                "times": times_ms,
                "freqs": freqs,
                "chanlabels": np.array(CH_4, dtype=object),
                "ersp": ersp,
            },
        )
        b_tfr = load_analysis(tmp_path / "condA.datersp")
        assert b_tfr.artifact_type == "tfr"
        assert np.allclose(b_tfr.data, ersp)


# ===========================================================================
# 4. BESA Reader Tests
# ===========================================================================


class TestBESAReader:
    def test_avr_with_sb_calibration_and_elp(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(30)
        true_uv = rng.normal(0.0, 4.0, (4, 25))
        sb = 2.0  # raw file holds 2 bins per uV
        raw_bins = true_uv * sb
        avr_path = tmp_path / "cond.avr"
        header = "Npts= 25   TSB= -50.000 DI= 4.000000 SB= 2.000 SC= 200.0 Nchan= 4"
        body = "\n".join(" ".join(f"{v:.6f}" for v in row) for row in raw_bins)
        avr_path.write_text(header + "\n" + " ".join(CH_4) + "\n" + body + "\n", encoding="utf8")
        elp_path = tmp_path / "cond.elp"
        elp_path.write_text("\n".join(ELP_SPHERICAL_4) + "\n", encoding="utf8")

        bundle = load_analysis(avr_path)
        assert bundle.software == "besa"
        assert bundle.artifact_type == "waveforms"
        assert bundle.sfreq == 250.0
        assert np.isclose(bundle.times_ms[0], -50.0)
        assert np.allclose(bundle.data, true_uv, atol=1e-5)
        assert any("besa_avr_sb_scale" in t for t in bundle.provenance.transforms)
        assert bundle.montage is not None and bundle.montage.ch_names == CH_4

    def test_mul_and_tfc_and_cartesian_elp(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(31)
        true_uv = rng.normal(0.0, 2.0, (4, 20))  # canonical (ch, time)
        mul_path = tmp_path / "wave.mul"
        hdr = "TimePoints= 20  Channels= 4  BeginSweep[ms]= -20.0  SamplingInterval[ms]= 5.0  Bins/uV= 1.0"
        rows = "\n".join(" ".join(f"{v:.6f}" for v in row) for row in true_uv.T)
        mul_path.write_text(hdr + "\n" + " ".join(CH_4) + "\n" + rows + "\n", encoding="utf8")

        # Cartesian .elp
        elp_cart = tmp_path / "wave.elp"
        elp_cart.write_text(
            "\n".join(f"EEG {n} {x:.3f} {y:.3f} {z:.3f}" for n, (x, y, z) in zip(CH_4, XYZ_MM_4)) + "\n",
            encoding="utf8",
        )
        b_mul = read_besa(mul_path)
        assert np.allclose(b_mul.data, true_uv, atol=1e-5)
        assert "transpose:time_chan->chan_time" in b_mul.provenance.transforms
        assert b_mul.montage is not None
        assert np.allclose(b_mul.montage.positions, XYZ_MM_4 * 0.001, atol=1e-5)

        # .tfc TFR
        n_ch, n_f, n_t = 4, 5, 16
        cube = rng.normal(0.0, 1.0, (n_ch, n_f, n_t))
        tfc_path = tmp_path / "power.tfc"
        tfc_hdr = (
            f"NumberTimeSamples={n_t} TimeStartInMS=0.0 TimeIntervalInMS=10.0 "
            f"NumberFrequencies={n_f} FreqStartInHz=4.0 FreqIntervalInHz=2.0 NumberChannels={n_ch}"
        )
        tfc_rows = "\n".join(" ".join(f"{v:.6f}" for v in row) for row in cube.reshape(n_ch * n_f, n_t))
        tfc_path.write_text(tfc_hdr + "\n" + " ".join(CH_4) + "\n" + tfc_rows + "\n", encoding="utf8")
        b_tfc = load_analysis(tfc_path, coords_path=elp_cart)
        assert b_tfc.artifact_type == "tfr"
        assert b_tfc.data.shape == (n_ch, n_f, n_t)
        assert np.allclose(b_tfc.data, cube, atol=1e-5)

    def test_besa_cluster_project_directory(self, tmp_path: Path) -> None:
        proj_dir = tmp_path / "besa_stats_proj"
        expected = _write_besa_cluster_project(proj_dir)

        rep = inspect_path(proj_dir)
        assert rep.software == "besa"
        assert rep.artifact_type == "stats"
        assert "brainplot.stats" in rep.recommended_modules

        bundle = load_analysis(proj_dir)
        assert bundle.software == "besa"
        assert bundle.artifact_type == "stats"
        assert bundle.provenance.recomputed is False
        assert np.allclose(bundle.data, expected["t_stat"], atol=1e-6)
        assert bundle.ch_names == CH_4
        assert np.allclose(bundle.times_ms, expected["times"])
        # Cluster 0 has p=0.008 < 0.05; Cluster 1 has p=0.42 >= 0.05
        assert np.array_equal(bundle.aux["sig_mask"], expected["ids"] == 0)


# ===========================================================================
# 5. Strict Zero-Guess Validation Tests
# ===========================================================================


class TestZeroGuessValidation:
    def test_cartool_channel_count_mismatch_raises(self, tmp_path: Path) -> None:
        ep = _write_cartool_ep(tmp_path / "m.ep", np.zeros((10, 4)))
        xyz = _write_cartool_xyz(tmp_path / "m.xyz", ch_names=CH_4[:3], coords_mm=XYZ_MM_4[:3])
        with pytest.raises(IngestionValidationError, match="channel count mismatch"):
            read_cartool(ep, coords_path=xyz, sfreq=100.0)

    def test_cartool_truncated_row_raises(self, tmp_path: Path) -> None:
        bad_ep = tmp_path / "bad.ep"
        bad_ep.write_text("1.0 2.0 3.0 4.0\n1.0 2.0\n", encoding="utf8")
        with pytest.raises(IngestionValidationError, match="corrupt or truncated"):
            read_cartool(bad_ep, sfreq=100.0)

    def test_cartool_non_finite_raises(self, tmp_path: Path) -> None:
        bad_ep = tmp_path / "nan.ep"
        bad_ep.write_text("1.0 2.0 nan 4.0\n1.0 2.0 3.0 4.0\n", encoding="utf8")
        with pytest.raises(IngestionValidationError, match="non-finite"):
            read_cartool(bad_ep, sfreq=100.0)

    def test_fieldtrip_dimord_mismatch_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "bad_dimord.mat"
        savemat(
            p,
            {
                "tl": {
                    "avg": np.zeros((4, 20)),
                    "time": np.linspace(0.0, 0.19, 20),
                    "label": np.array(CH_4, dtype=object),
                    "dimord": "rpt_chan_time",  # 3D dimord for 2D array!
                }
            },
        )
        with pytest.raises(IngestionValidationError, match="dimord"):
            read_fieldtrip(p)

    def test_fieldtrip_non_monotonic_time_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "bad_time.mat"
        savemat(
            p,
            {
                "tl": {
                    "avg": np.zeros((4, 5)),
                    "time": np.array([0.0, 0.1, 0.1, 0.2, 0.3]),
                    "label": np.array(CH_4, dtype=object),
                    "dimord": "chan_time",
                }
            },
        )
        with pytest.raises(IngestionValidationError, match="monotonic"):
            read_fieldtrip(p)

    def test_eeglab_fdt_missing_and_size_mismatch_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "missing_fdt.set"
        savemat(p, {"EEG": {"nbchan": 4, "pnts": 20, "trials": 2, "srate": 100.0, "data": "absent.fdt"}})
        with pytest.raises(IngestionValidationError, match="does not exist"):
            read_eeglab(p)

        # Wrong byte size
        (tmp_path / "absent.fdt").write_bytes(b"\x00" * 16)
        with pytest.raises(IngestionValidationError, match="byte size mismatch"):
            read_eeglab(p)

    def test_besa_channel_name_mismatch_and_summary_mismatch_raises(self, tmp_path: Path) -> None:
        avr = tmp_path / "a.avr"
        avr.write_text(
            "Npts= 4 TSB= 0.0 DI= 2.0 SB= 1.0 Nchan= 4\nFz C3 C4 WrongName\n0 1 2 3\n0 1 2 3\n0 1 2 3\n0 1 2 3\n",
            encoding="utf8",
        )
        elp = tmp_path / "a.elp"
        elp.write_text("\n".join(ELP_SPHERICAL_4) + "\n", encoding="utf8")
        with pytest.raises(IngestionValidationError, match="channel name mismatch"):
            read_besa(avr, coords_path=elp)

        # Corrupt BESA cluster summary p-value vs Results.dat
        proj = tmp_path / "bad_besa"
        _write_besa_cluster_project(proj)
        csv_path = proj / "cluster_summary.csv"
        csv_path.write_text(csv_path.read_text(encoding="utf8").replace("0.008", "0.099"), encoding="utf8")
        with pytest.raises(IngestionValidationError, match="p-value/mass disagrees"):
            read_besa(proj)


# ===========================================================================
# 6. Auto-Triage & Legacy Delegation Tests
# ===========================================================================


class TestInspectPathTriage:
    def test_legacy_npz_delegation(self, tmp_path: Path) -> None:
        npz_path = tmp_path / "templates.npz"
        np.savez(npz_path, centers=np.zeros((4, 4)), ch_names=np.array(CH_4))
        rep = inspect_path(npz_path)
        assert isinstance(rep, InspectionReport)
        assert rep.software == "brainplot_npz"
        assert rep.artifact_type == "templates"
        assert "legacy_inspect" in rep.details

    def test_cartool_templates_plugin_recommendations(self, tmp_path: Path) -> None:
        eph = _write_cartool_eph(tmp_path / "maps.eph", np.ones((4, 4)), sfreq=0.0)
        rep = inspect_path(eph)
        assert rep.software == "cartool"
        assert rep.artifact_type == "templates"
        assert "brainplot.microstate" in rep.recommended_modules
        # Standalone template file lacks GFP/segmentation/approach data, so Slide 14/15 must not be recommended
        assert "microstate_approach_gfp" not in rep.recommended_plugins
        assert "microstate_approach_share" not in rep.recommended_plugins


# ===========================================================================
# 7. End-to-End Plotting & Plugin Smoke Tests
# ===========================================================================


class TestEndToEndPlotting:
    def test_plot_loaded_across_all_four_softwares(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(99)

        # 1. Cartool waveforms + templates + .seg + Slide 14/15 + PPT
        ep_path = _write_cartool_ep(tmp_path / "c_erp.ep", rng.normal(0, 3, (40, 4)))
        xyz_path = _write_cartool_xyz(tmp_path / "c_erp.xyz")
        b_c_erp = load_analysis(ep_path, coords_path=xyz_path, sfreq=200.0, tmin_ms=-50.0)
        d1 = plot_loaded(b_c_erp, ppt=True)
        assert d1.fig is not None
        assert np.isclose(d1.fig.get_size_inches()[0], 13.333, atol=0.05)
        plt.close(d1.fig)

        eph_tpl = _write_cartool_eph(tmp_path / "c_tpl.eph", rng.normal(0, 1, (4, 4)), sfreq=0.0)
        b_tpl = load_analysis(eph_tpl, coords_path=xyz_path)
        d_tpl = b_tpl.plot()
        assert len(d_tpl.axes) == 4
        plt.close(d_tpl.fig)

        seg_path = _write_cartool_seg(
            tmp_path / "c.seg",
            np.linspace(1.0, 4.0, 40),
            np.linspace(0.1, 0.8, 40),
            np.array([(i // 10) + 1 for i in range(40)]),
            np.full(40, 0.7),
        )
        b_seg = load_analysis(seg_path, sfreq=200.0)
        for disp in (
            plot_loaded(b_seg, kind="ribbon"),
            plot_loaded(b_seg, kind="gfp"),
        ):
            assert disp.fig is not None
            plt.close(disp.fig)
        for pname in ("microstate_approach_gfp", "microstate_approach_share"):
            with pytest.raises(IngestionValidationError, match="kind='gfp'"):
                plot_loaded(b_seg, plugin=pname)

        # 2. FieldTrip TFR + Source + Stat
        p_tfr = tmp_path / "ft_tfr.mat"
        savemat(
            p_tfr,
            {
                "tfr": {
                    "powspctrm": rng.normal(0, 1, (4, 8, 25)),
                    "freq": np.linspace(4.0, 32.0, 8),
                    "time": np.linspace(0.0, 0.48, 25),
                    "label": np.array(CH_4, dtype=object),
                    "dimord": "chan_freq_time",
                }
            },
        )
        d_tfr = plot_loaded(load_analysis(p_tfr))
        assert d_tfr.fig is not None
        plt.close(d_tfr.fig)

        p_src = tmp_path / "ft_src.mat"
        savemat(
            p_src,
            {
                "src": {
                    "pos": np.array([[0.01, 0.02, 0.03], [-0.01, 0.02, 0.03], [0.0, -0.02, 0.04]]),
                    "time": np.linspace(0.0, 0.2, 10),
                    "avg": {"pow": np.abs(rng.normal(1.0, 0.3, (3, 10)))},
                }
            },
        )
        d_src = plot_loaded(load_analysis(p_src))
        assert d_src.fig is not None
        plt.close(d_src.fig)

        # 3. EEGLAB .set ERP image
        p_set = tmp_path / "e_ep.set"
        savemat(
            p_set,
            {
                "EEG": {
                    "nbchan": 4,
                    "pnts": 30,
                    "trials": 8,
                    "srate": 100.0,
                    "times": np.linspace(-50.0, 240.0, 30),
                    "data": rng.normal(0, 2, (4, 30, 8)),
                }
            },
        )
        d_img = plot_loaded(load_analysis(p_set), kind="image")
        assert d_img.fig is not None
        plt.close(d_img.fig)

        # 4. BESA Statistics cluster raster
        besa_dir = tmp_path / "b_stats"
        _write_besa_cluster_project(besa_dir)
        d_stat = plot_loaded(load_analysis(besa_dir))
        assert d_stat.fig is not None
        plt.close(d_stat.fig)


# ===========================================================================
# 8. Round 1 Review Regression Tests (5 Blockers + 6 Edge-Case Improvements)
# ===========================================================================


class TestRound1ReviewRegressions:
    def test_blocker1_pyproject_includes_readers_package(self) -> None:
        import tomllib

        import brainplot._readers  # noqa: F401

        repo_root = Path(__file__).resolve().parents[1]
        pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf8"))
        packages = pyproject["tool"]["setuptools"]["packages"]
        assert "brainplot._readers" in packages

    def test_blocker2_fieldtrip_timelock_keeptrials_yes(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(101)
        trial = rng.normal(0.0, 2.0, (6, 4, 20))
        avg = trial.mean(axis=0)
        time_s = np.linspace(0.0, 0.19, 20)
        p = tmp_path / "keeptrials.mat"
        savemat(
            p,
            {
                "tl": {
                    "avg": avg,
                    "trial": trial,
                    "time": time_s,
                    "label": np.array(CH_4, dtype=object),
                    "fsample": 100.0,
                    "dimord": "rpt_chan_time",
                }
            },
        )

        # prefer_trial=False must load 2-D avg cleanly
        b_avg = read_fieldtrip(p, prefer_trial=False)
        assert b_avg.artifact_type == "waveforms"
        assert b_avg.data.shape == (4, 20)
        assert np.allclose(b_avg.data, avg)
        assert b_avg.provenance.original_dimord == "rpt_chan_time"

        # prefer_trial=True must load 3-D trial cleanly
        b_trl = read_fieldtrip(p, prefer_trial=True)
        assert b_trl.artifact_type == "epochs"
        assert b_trl.data.shape == (6, 4, 20)
        assert np.allclose(b_trl.data, trial)

    def test_blocker3_fieldtrip_v73_hdf5_char_roundtrip(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(102)
        avg = rng.normal(0.0, 3.0, (4, 15))
        time_s = np.linspace(-0.05, 0.09, 15)
        p = tmp_path / "timelock_v73.mat"

        with h5py.File(p, "w") as fh:
            refs_grp = fh.create_group("#refs#")
            tl = fh.create_group("tl")
            # MATLAB HDF5 stores column-major (reversed axes)
            tl.create_dataset("avg", data=avg.T)
            tl.create_dataset("time", data=time_s.reshape(-1, 1))
            tl.create_dataset("fsample", data=np.array([[100.0]]))

            # dimord stored as uint16 with MATLAB_class as Python str "char"
            dim_codes = np.array([ord(c) for c in "chan_time"], dtype=np.uint16).reshape(-1, 1)
            ds_dim = tl.create_dataset("dimord", data=dim_codes)
            ds_dim.attrs["MATLAB_class"] = "char"

            # label cell array via HDF5 object references (mix str "char" and bytes b"char")
            ref_arr = np.empty((1, len(CH_4)), dtype=h5py.ref_dtype)
            for idx, name in enumerate(CH_4):
                codes = np.array([ord(c) for c in name], dtype=np.uint16).reshape(-1, 1)
                ds_lbl = refs_grp.create_dataset(f"ch_{idx}", data=codes)
                ds_lbl.attrs["MATLAB_class"] = "char" if idx % 2 == 0 else b"char"
                ref_arr[0, idx] = ds_lbl.ref
            tl.create_dataset("label", data=ref_arr, dtype=h5py.ref_dtype)

        bundle = read_fieldtrip(p)
        assert bundle.software == "fieldtrip"
        assert bundle.artifact_type == "waveforms"
        assert bundle.ch_names == CH_4
        assert bundle.data.shape == (4, 15)
        assert np.allclose(bundle.data, avg)
        assert np.allclose(bundle.times_ms, time_s * 1000.0)
        assert bundle.provenance.original_dimord == "chan_time"

    def test_blocker4_eeglab_continuous_empty_times(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(103)
        data = rng.normal(0.0, 2.0, (4, 20))
        p = tmp_path / "continuous_empty_times.set"
        savemat(
            p,
            {
                "EEG": {
                    "nbchan": 4,
                    "pnts": 20,
                    "trials": 1,
                    "srate": 250.0,
                    "xmin": 0.0,
                    "xmax": 0.076,
                    "times": np.array([], dtype=np.float64),
                    "data": data,
                }
            },
        )
        bundle = read_eeglab(p)
        assert bundle.artifact_type == "waveforms"
        assert bundle.data.shape == (4, 20)
        assert np.allclose(bundle.data, data)
        assert np.allclose(bundle.times_ms, np.arange(20, dtype=np.float64) * 4.0)

        # Non-empty mismatched times must still raise IngestionValidationError
        p_bad = tmp_path / "bad_times.set"
        savemat(
            p_bad,
            {
                "EEG": {
                    "nbchan": 4,
                    "pnts": 20,
                    "trials": 1,
                    "srate": 250.0,
                    "times": np.array([0.0, 4.0, 8.0, 12.0, 16.0]),
                    "data": data,
                }
            },
        )
        with pytest.raises(IngestionValidationError, match="times length"):
            read_eeglab(p_bad)

    def test_blocker5_single_channel_squeezed_fieldtrip_and_eeglab(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(104)

        # 1. Single-channel FieldTrip timelock (chan_time and time_chan)
        avg_1ch = rng.normal(0.0, 2.0, (1, 11))
        t_11 = np.linspace(0.0, 0.1, 11)
        p_ft = tmp_path / "ft_1ch.mat"
        savemat(
            p_ft,
            {
                "tl": {
                    "avg": avg_1ch,
                    "time": t_11,
                    "label": np.array(["Cz"], dtype=object),
                    "dimord": "chan_time",
                }
            },
        )
        b_ft = read_fieldtrip(p_ft)
        assert b_ft.data.shape == (1, 11)
        assert b_ft.ch_names == ["Cz"]
        assert np.allclose(b_ft.data, avg_1ch)

        p_ft_tc = tmp_path / "ft_1ch_tc.mat"
        savemat(
            p_ft_tc,
            {
                "tl": {
                    "avg": avg_1ch.T,
                    "time": t_11,
                    "label": np.array(["Cz"], dtype=object),
                    "dimord": "time_chan",
                }
            },
        )
        b_ft_tc = read_fieldtrip(p_ft_tc)
        assert b_ft_tc.data.shape == (1, 11)
        assert np.allclose(b_ft_tc.data, avg_1ch)

        # 2. Single-channel epoched EEGLAB .set: (1, 10, 4) squeezed to (10, 4) by loadmat
        raw_1ch_ep = rng.normal(0.0, 1.5, (1, 10, 4))
        ch1 = np.empty((1,), dtype=[("labels", "O"), ("X", "f8"), ("Y", "f8"), ("Z", "f8")])
        ch1[0] = ("Cz", 0.0, 0.0, 95.0)
        p_eeg = tmp_path / "eeg_1ch_ep.set"
        savemat(
            p_eeg,
            {
                "EEG": {
                    "nbchan": 1,
                    "pnts": 10,
                    "trials": 4,
                    "srate": 100.0,
                    "xmin": 0.0,
                    "chanlocs": ch1,
                    "data": raw_1ch_ep,
                }
            },
        )
        b_eeg = read_eeglab(p_eeg)
        assert b_eeg.artifact_type == "epochs"
        assert b_eeg.data.shape == (4, 1, 10)
        assert b_eeg.ch_names == ["Cz"]
        assert np.allclose(b_eeg.data, np.transpose(raw_1ch_ep, (2, 0, 1)))

        # Wrong transposed shape (4, 10) must still fail validation
        p_eeg_bad = tmp_path / "eeg_1ch_bad.set"
        savemat(
            p_eeg_bad,
            {
                "EEG": {
                    "nbchan": 1,
                    "pnts": 10,
                    "trials": 4,
                    "srate": 100.0,
                    "xmin": 0.0,
                    "data": rng.normal(0.0, 1.0, (4, 10)),
                }
            },
        )
        with pytest.raises(IngestionValidationError, match="disagrees"):
            read_eeglab(p_eeg_bad)

    def test_improvement1_fieldtrip_directory_auto_pairing_priority(self, tmp_path: Path) -> None:
        ft_dir = tmp_path / "ft_alphabetical"
        ft_dir.mkdir()
        # Alphabetically, a_elec.mat comes BEFORE z_timelock.mat
        savemat(
            ft_dir / "a_elec.mat",
            {"elec": {"elecpos": XYZ_MM_4, "label": np.array(CH_4, dtype=object), "unit": "mm"}},
        )
        avg = np.linspace(-1.0, 2.0, 4 * 12).reshape(4, 12)
        savemat(
            ft_dir / "z_timelock.mat",
            {
                "tl": {
                    "avg": avg,
                    "time": np.linspace(0.0, 0.11, 12),
                    "label": np.array(CH_4, dtype=object),
                    "dimord": "chan_time",
                }
            },
        )

        rep = inspect_path(ft_dir)
        assert rep.software == "fieldtrip"
        assert rep.artifact_type == "waveforms"
        assert rep.details["primary_file"].endswith("z_timelock.mat")
        assert any(c.endswith("a_elec.mat") for c in rep.companion_files)

        bundle = load_analysis(ft_dir)
        assert bundle.artifact_type == "waveforms"
        assert np.allclose(bundle.data, avg)
        assert bundle.montage is not None
        assert np.allclose(bundle.montage.positions, XYZ_MM_4 * 0.001)

    def test_improvement2_eeglab_stale_absolute_fdt_path(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(105)
        raw_ct = rng.normal(0.0, 2.0, (4, 16)).astype(np.float32)
        fdt_file = tmp_path / "subj01.fdt"
        raw_ct.ravel(order="F").tofile(fdt_file)

        for tag, stale_ref in (
            ("posix", "/Users/other/machine/subj01.fdt"),
            ("win", r"C:\Users\other\machine\subj01.fdt"),
        ):
            p_set = tmp_path / f"stale_{tag}.set"
            savemat(
                p_set,
                {
                    "EEG": {
                        "nbchan": 4,
                        "pnts": 16,
                        "trials": 1,
                        "srate": 100.0,
                        "xmin": 0.0,
                        "data": stale_ref,
                    }
                },
            )
            bundle = read_eeglab(p_set)
            assert np.allclose(bundle.data, raw_ct, atol=1e-6)
            assert str(fdt_file) in bundle.provenance.companion_files

    def test_improvement3_pr8_dynamic_ppt_and_plugin_hooks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import types

        from brainplot._display import Display

        calls: list[str] = []

        def fake_apply_ppt_figure(fig: Any) -> Any:
            calls.append("apply_ppt_figure")
            fig.set_size_inches(13.333, 7.5, forward=True)
            return fig

        def fake_render_plugin(name: str, payload: dict[str, Any], **kwargs: Any) -> Display:
            calls.append(f"render_plugin:{name}")
            fig, ax = plt.subplots()
            return Display(fig, ax, kind=name)

        monkeypatch.setattr(bp, "ppt", types.SimpleNamespace(apply_ppt_figure=fake_apply_ppt_figure), raising=False)
        monkeypatch.setattr(bp.plugins, "render_plugin", fake_render_plugin)

        seg_path = _write_cartool_seg(
            tmp_path / "hook.seg",
            np.linspace(1.0, 3.0, 20),
            np.linspace(0.1, 0.5, 20),
            np.array([(i // 5) + 1 for i in range(20)]),
            np.full(20, 0.75),
        )
        xyz_path = _write_cartool_xyz(tmp_path / "hook.xyz")
        bundle = read_cartool(seg_path, sfreq=100.0)
        montage_bundle = read_cartool(xyz_path)
        bundle.ch_names = list(montage_bundle.ch_names)
        bundle.montage = montage_bundle.montage
        bundle.aux["templates"] = np.random.default_rng(7).normal(0.0, 1.0, (4, 4))
        disp = plot_loaded(bundle, plugin="microstate_approach_gfp", ppt=True)
        assert "render_plugin:microstate_approach_gfp" in calls
        assert "apply_ppt_figure" in calls
        plt.close(disp.fig)

    def test_improvement4_fieldtrip_var_dof_transposed_under_time_chan(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(106)
        avg_tc = rng.normal(0.0, 2.0, (20, 4))
        var_tc = np.abs(rng.normal(0.5, 0.1, (20, 4)))
        dof_tc = np.full((20, 4), 18.0)
        p = tmp_path / "timelock_tc.mat"
        savemat(
            p,
            {
                "tl": {
                    "avg": avg_tc,
                    "var": var_tc,
                    "dof": dof_tc,
                    "time": np.linspace(0.0, 0.19, 20),
                    "label": np.array(CH_4, dtype=object),
                    "dimord": "time_chan",
                }
            },
        )
        bundle = read_fieldtrip(p)
        assert bundle.data.shape == (4, 20)
        assert np.allclose(bundle.data, avg_tc.T)
        assert bundle.aux["var"].shape == (4, 20)
        assert np.allclose(bundle.aux["var"], var_tc.T)
        assert bundle.aux["dof"].shape == (4, 20)
        assert np.allclose(bundle.aux["dof"], dof_tc.T)

    def test_improvement5_fieldtrip_freq_psd_without_time(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(107)
        psd = np.abs(rng.normal(1.0, 0.3, (4, 12)))
        freqs = np.linspace(2.0, 24.0, 12)
        p = tmp_path / "freq_psd.mat"
        savemat(
            p,
            {
                "freq": {
                    "powspctrm": psd,
                    "freq": freqs,
                    "label": np.array(CH_4, dtype=object),
                    "dimord": "chan_freq",
                }
            },
        )
        bundle = read_fieldtrip(p)
        assert bundle.artifact_type == "tfr"
        assert bundle.aux["measure"] == "psd"
        assert np.allclose(bundle.aux["psd_2d"], psd)
        disp = plot_loaded(bundle)
        assert disp.fig is not None
        plt.close(disp.fig)

        # Missing time when dimord explicitly requires time must raise clear IngestionValidationError
        p_missing = tmp_path / "freq_missing_time.mat"
        savemat(
            p_missing,
            {
                "freq": {
                    "powspctrm": np.ones((4, 12, 10)),
                    "freq": freqs,
                    "label": np.array(CH_4, dtype=object),
                    "dimord": "chan_freq_time",
                }
            },
        )
        with pytest.raises(IngestionValidationError, match="missing required 'time'"):
            read_fieldtrip(p_missing)

    def test_improvement6_plot_loaded_cartool_ep_without_sfreq_raises_clear_error(self, tmp_path: Path) -> None:
        ep_path = _write_cartool_ep(tmp_path / "no_sfreq.ep", np.ones((20, 4)))
        bundle = read_cartool(ep_path)
        assert bundle.times_ms is None
        with pytest.raises(IngestionValidationError, match="sfreq="):
            plot_loaded(bundle)


# ===========================================================================
# 9. Round 2 Review Regression Tests (2 Blockers + PR #8 PPT Layout Hook)
# ===========================================================================


class TestRound2ReviewRegressions:
    def test_blocker1_single_channel_timelock_avg_without_trial_rejects_rpt_dimord(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(201)
        p = tmp_path / "ft_1ch_bad_rpt_avg.mat"
        savemat(
            p,
            {
                "tl": {
                    "avg": rng.normal(0.0, 1.0, (5, 12)),
                    "time": np.linspace(0.0, 0.11, 12),
                    "label": np.array(["Cz"], dtype=object),
                    "dimord": "rpt_chan_time",
                }
            },
        )
        with pytest.raises(IngestionValidationError, match="repetition dimord"):
            read_fieldtrip(p)

    def test_blocker2_fieldtrip_source_outside_brain_nan_preserves_and_plots(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(202)
        pow_arr = np.abs(rng.normal(1.0, 0.2, (4, 10)))
        pow_arr[2, :] = np.nan  # outside-brain voxel
        pos = np.array(
            [
                [0.01, 0.02, 0.03],
                [-0.01, 0.02, 0.03],
                [0.10, 0.10, 0.10],
                [0.0, -0.02, 0.04],
            ]
        )
        inside = np.array([True, True, False, True])
        p = tmp_path / "ft_source_nan.mat"
        savemat(
            p,
            {
                "src": {
                    "pos": pos,
                    "time": np.linspace(0.0, 0.18, 10),
                    "inside": inside,
                    "avg": {"pow": pow_arr},
                }
            },
        )

        bundle = read_fieldtrip(p)
        assert bundle.artifact_type == "source"
        assert bundle.provenance.recomputed is False
        assert bundle.data.shape == (4, 10)
        assert np.all(np.isnan(bundle.data[2]))
        assert np.allclose(bundle.data[[0, 1, 3]], pow_arr[[0, 1, 3]])
        assert np.array_equal(bundle.aux["inside"], inside)

        disp = plot_loaded(bundle)
        assert disp.fig is not None
        plt.close(disp.fig)

        # Partial NaN inside an inside-brain voxel must still raise IngestionValidationError (no silent zero-fill)
        pow_partial = pow_arr.copy()
        pow_partial[0, 3] = np.nan
        p_partial = tmp_path / "ft_source_partial_nan.mat"
        savemat(
            p_partial,
            {
                "src": {
                    "pos": pos,
                    "time": np.linspace(0.0, 0.18, 10),
                    "inside": inside,
                    "avg": {"pow": pow_partial},
                }
            },
        )
        b_partial = read_fieldtrip(p_partial)
        with pytest.raises(IngestionValidationError, match="non-finite"):
            plot_loaded(b_partial)

        # Zero inside-brain voxels remaining after mask filtering must raise IngestionValidationError
        p_no_inside = tmp_path / "ft_source_no_inside.mat"
        savemat(
            p_no_inside,
            {
                "src": {
                    "pos": pos,
                    "time": np.linspace(0.0, 0.18, 10),
                    "inside": np.array([False, False, False, False]),
                    "avg": {"pow": pow_arr},
                }
            },
        )
        b_no_inside = read_fieldtrip(p_no_inside)
        with pytest.raises(IngestionValidationError, match="no finite inside-brain voxels"):
            plot_loaded(b_no_inside)

    def test_pr8_apply_ppt_figure_with_compute_ppt_layout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import types

        calls: list[tuple[str, Any]] = []
        sentinel_layout = object()

        def fake_compute_ppt_layout() -> Any:
            calls.append(("compute_ppt_layout", None))
            return sentinel_layout

        def fake_apply_ppt_figure(fig: Any, layout: Any) -> Any:
            calls.append(("apply_ppt_figure", layout))
            fig.set_size_inches(13.333, 7.5, forward=True)
            return fig

        monkeypatch.setattr(
            bp,
            "ppt",
            types.SimpleNamespace(
                compute_ppt_layout=fake_compute_ppt_layout,
                apply_ppt_figure=fake_apply_ppt_figure,
            ),
            raising=False,
        )

        ep_path = _write_cartool_ep(tmp_path / "ppt_layout.ep", np.ones((20, 4)))
        bundle = read_cartool(ep_path, sfreq=100.0)
        disp = plot_loaded(bundle, ppt=True)
        assert calls == [("compute_ppt_layout", None), ("apply_ppt_figure", sentinel_layout)]
        plt.close(disp.fig)


class TestMNEAndTabularIngestion:
    def test_load_mne_evoked_epochs_and_tfr(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import importlib.util
        import mne

        rng = np.random.default_rng(123)
        info = mne.create_info(["Fz", "Cz", "Pz", "Oz"], sfreq=100.0, ch_types="eeg")
        montage = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"
        info.set_montage(montage)

        # 1. Evoked (*-ave.fif)
        ev_data = rng.normal(0, 2e-6, (4, 100))
        ev = mne.EvokedArray(ev_data, info, tmin=-0.2, comment="Go", nave=12)
        ave_path = tmp_path / "sub01-ave.fif"
        ev.save(ave_path, overwrite=True, verbose="error")

        b_ave = bp.load(ave_path)
        assert b_ave.software == "mne"
        assert b_ave.artifact_type == "waveforms"
        assert b_ave.provenance.recomputed is False
        assert b_ave.waveforms.shape == (4, 100)
        assert np.allclose(b_ave.waveforms, ev_data * 1e6, rtol=1e-5, atol=1e-6)
        assert b_ave.montage is not None
        d_ave = plot_loaded(b_ave)
        assert d_ave.fig is not None
        plt.close(d_ave.fig)

        # 2. Epochs (*-epo.fif)
        epo_data = rng.normal(0, 3e-6, (5, 4, 100))
        epochs = mne.EpochsArray(epo_data, info, tmin=-0.2, verbose="error")
        epo_path = tmp_path / "sub01-epo.fif"
        epochs.save(epo_path, overwrite=True, verbose="error")

        b_epo = bp.load(epo_path)
        assert b_epo.software == "mne"
        assert b_epo.artifact_type == "epochs"
        assert b_epo.provenance.recomputed is False
        assert b_epo.data.shape == (5, 4, 100)
        assert b_epo.waveforms.shape == (4, 100)
        d_epo = plot_loaded(b_epo)
        assert d_epo.fig is not None
        plt.close(d_epo.fig)

        # 3. TFR (*-tfr.h5)
        freqs = np.array([8.0, 12.0, 16.0])
        tfr = epochs.compute_tfr("morlet", freqs=freqs, n_cycles=2.0, average=True, return_itc=False, verbose="error")
        tfr_path = tmp_path / "sub01-tfr.h5"
        if importlib.util.find_spec("h5io") is not None:
            tfr.save(tfr_path, overwrite=True)
        else:
            tfr_path.write_bytes(b"HDF5_STUB")
            monkeypatch.setattr(mne.time_frequency, "read_tfrs", lambda _p: tfr)

        b_tfr = bp.load(tfr_path)
        assert b_tfr.software == "mne"
        assert b_tfr.artifact_type == "tfr"
        assert b_tfr.provenance.recomputed is False
        assert b_tfr.data.shape == (4, 3, 100)
        d_tfr = plot_loaded(b_tfr)
        assert d_tfr.fig is not None
        plt.close(d_tfr.fig)

    def test_load_tabular_csv_and_tsv(self, tmp_path: Path) -> None:
        # 1. Tidy ERP CSV
        rows = ["time_ms,channel,condition,value"]
        for t in (-100.0, 0.0, 100.0, 200.0):
            for ch, offset in (("Fz", 1.0), ("Cz", 2.0), ("Pz", 3.0)):
                rows.append(f"{t},{ch},Go,{offset + t * 0.01}")
                rows.append(f"{t},{ch},NoGo,{offset - t * 0.01}")
        csv_path = tmp_path / "erp.csv"
        csv_path.write_text("\n".join(rows) + "\n", encoding="utf8")

        b_csv = bp.load(csv_path)
        assert b_csv.software == "tabular"
        assert b_csv.artifact_type == "waveforms"
        assert b_csv.provenance.recomputed is False
        assert b_csv.ch_names == ["Fz", "Cz", "Pz"]
        assert b_csv.waveforms.shape == (3, 4)
        assert b_csv.conditions is not None and set(b_csv.conditions) == {"Go", "NoGo"}
        d_csv = plot_loaded(b_csv)
        assert d_csv.fig is not None
        plt.close(d_csv.fig)

        # 2. Wide ERP TSV
        tsv_path = tmp_path / "erp_wide.tsv"
        tsv_path.write_text(
            "time_ms\tFz\tCz\n-100\t0.1\t0.2\n0\t1.0\t1.5\n100\t2.5\t2.0\n",
            encoding="utf8",
        )
        b_tsv = bp.load(tsv_path)
        assert b_tsv.software == "tabular"
        assert b_tsv.artifact_type == "waveforms"
        assert b_tsv.provenance.recomputed is False
        assert b_tsv.ch_names == ["Fz", "Cz"]
        assert b_tsv.waveforms.shape == (2, 3)
        d_tsv = plot_loaded(b_tsv)
        assert d_tsv.fig is not None
        plt.close(d_tsv.fig)

        # 3. Generic stats CSV
        stats_path = tmp_path / "stats.csv"
        stats_path.write_text("subject_id,rt_ms,acc\nS1,320,0.95\nS2,350,0.90\n", encoding="utf8")
        b_stats = bp.load(stats_path)
        assert b_stats.software == "tabular"
        assert b_stats.artifact_type == "table"
        assert b_stats.provenance.recomputed is False
        d_stats = plot_loaded(b_stats)
        assert d_stats.fig is not None
        plt.close(d_stats.fig)

        # 4. Strict validation rejects NaN in tabular ERP
        bad_csv = tmp_path / "bad_erp.csv"
        bad_csv.write_text("time_ms,channel,value\n0,Cz,1.0\n100,Cz,nan\n", encoding="utf8")
        with pytest.raises(IngestionValidationError):
            bp.load(bad_csv)


# ===========================================================================
# 7. Real External-Ecosystem Golden Fixtures (Checked-in Repo Data)
# ===========================================================================

_DATA_ROOT = Path(__file__).resolve().parent / "data"
_GOLDEN_ROOT = _DATA_ROOT / "golden_ingestion"
_EEGLAB_NATIVE_ROOT = _DATA_ROOT / "eeglab"
_EEGBCI_NPZ = Path(__file__).resolve().parents[1] / "examples" / "data" / "eegbci_real_fixture.npz"


class TestRealGoldenFixtures:
    """Verify ingestion, inspection, and plotting against checked-in real-EEG golden fixtures."""

    def test_manifest_documents_provenance_honestly(self) -> None:
        manifest = (_GOLDEN_ROOT / "MANIFEST.md").read_text(encoding="utf8")
        assert "Native Desktop-Software Verified" in manifest
        assert "Real-EEG-Backed Standards-Compliant Fixtures" in manifest
        assert "Pending Native Desktop Software Export Checklist" in manifest
        assert "eegbci_real_fixture.npz" in manifest

    def test_native_eeglab_embedded_and_split_fdt(self) -> None:
        # Native MATLAB + EEGLAB 2025.0.0 exports (read-only)
        sub01 = _EEGLAB_NATIVE_ROOT / "G1" / "sub01.set"
        sub02 = _EEGLAB_NATIVE_ROOT / "G1" / "sub02.set"
        assert sub01.is_file() and sub02.is_file() and sub02.with_suffix(".fdt").is_file()

        for path in (sub01, sub02):
            rep = inspect_path(path)
            assert rep.software == "eeglab"
            bundle = bp.load(path)
            assert bundle.software == "eeglab"
            assert bundle.provenance.recomputed is False
            assert bundle.data.ndim in (2, 3)
            assert len(bundle.ch_names) > 0
            assert bundle.sfreq is not None and bundle.sfreq > 0
            disp = plot_loaded(bundle)
            assert disp.fig is not None
            plt.close(disp.fig)

    def test_golden_cartool_ep_eph_sef_templates_and_xyz(self) -> None:
        cdir = _GOLDEN_ROOT / "cartool"
        xyz = cdir / "eegbci_16ch.xyz"
        ep = cdir / "eegbci_erp.ep"
        eph = cdir / "eegbci_erp.eph"
        sef = cdir / "eegbci_erp.sef"
        tpl = cdir / "eegbci_templates.eph"

        with np.load(_EEGBCI_NPZ, allow_pickle=False) as z:
            all_ch = [str(c) for c in z["ch_names"]]
            ev_ref_all = np.asarray(z["ev_left"], dtype=np.float64).mean(axis=0) * 1e6
            tpl_ref_all = np.asarray(z["ms_templates"], dtype=np.float64)

        # .eph + .xyz
        rep_eph = inspect_path(eph)
        assert rep_eph.software == "cartool" and rep_eph.artifact_type == "waveforms"
        b_eph = bp.load(eph, coords_path=xyz, tmin_ms=-200.0)
        assert b_eph.software == "cartool" and b_eph.artifact_type == "waveforms"
        assert b_eph.provenance.recomputed is False
        assert b_eph.data.shape == (16, 161)
        idx = [all_ch.index(c) for c in b_eph.ch_names]
        assert np.allclose(b_eph.data, ev_ref_all[idx, :], atol=1e-4)

        # .ep + .xyz
        b_ep = bp.load(ep, coords_path=xyz, sfreq=160.0, tmin_ms=-200.0)
        assert np.allclose(b_ep.data, b_eph.data, atol=1e-5)

        # .sef (binary SE01) + .xyz
        rep_sef = inspect_path(sef)
        assert rep_sef.software == "cartool" and rep_sef.artifact_type == "waveforms"
        assert rep_sef.n_channels == 16 and rep_sef.n_times == 161
        b_sef = bp.load(sef, coords_path=xyz, tmin_ms=-200.0)
        assert b_sef.software == "cartool" and b_sef.artifact_type == "waveforms"
        assert b_sef.provenance.recomputed is False
        assert np.allclose(b_sef.data, b_eph.data, atol=1e-4)
        disp_sef = plot_loaded(b_sef)
        assert disp_sef.fig is not None
        plt.close(disp_sef.fig)

        # .eph templates (sfreq == 0)
        rep_tpl = inspect_path(tpl)
        assert rep_tpl.software == "cartool" and rep_tpl.artifact_type == "templates"
        b_tpl = bp.load(tpl, coords_path=xyz)
        assert b_tpl.artifact_type == "templates" and b_tpl.data.shape == (4, 16)
        assert np.allclose(b_tpl.data, tpl_ref_all[:, idx], atol=1e-4)
        disp_tpl = plot_loaded(b_tpl)
        assert disp_tpl.fig is not None
        plt.close(disp_tpl.fig)

    def test_golden_fieldtrip_v5_v73_hdf5_and_freq(self) -> None:
        fdir = _GOLDEN_ROOT / "fieldtrip"
        v5 = fdir / "eegbci_timelock_v5.mat"
        v73 = fdir / "eegbci_timelock_v73.mat"
        freq = fdir / "eegbci_freq_v5.mat"

        # v5 timelock
        rep_v5 = inspect_path(v5)
        assert rep_v5.software == "fieldtrip" and rep_v5.artifact_type == "waveforms"
        b_v5 = bp.load(v5)
        assert b_v5.data.shape == (16, 161) and b_v5.montage is not None

        # v7.3 HDF5 timelock (requires real h5py, no importorskip!)
        rep_v73 = inspect_path(v73)
        assert rep_v73.software == "fieldtrip" and rep_v73.artifact_type == "waveforms"
        b_v73 = bp.load(v73)
        assert b_v73.software == "fieldtrip" and b_v73.artifact_type == "waveforms"
        assert b_v73.provenance.recomputed is False
        assert b_v73.ch_names == b_v5.ch_names
        assert np.allclose(b_v73.data, b_v5.data, atol=1e-6)
        assert np.allclose(b_v73.times_ms, b_v5.times_ms, atol=1e-6)
        assert b_v73.montage is not None
        disp_v73 = plot_loaded(b_v73)
        assert disp_v73.fig is not None
        plt.close(disp_v73.fig)

        # v5 freq (TFR)
        rep_f = inspect_path(freq)
        assert rep_f.software == "fieldtrip" and rep_f.artifact_type == "tfr"
        b_f = bp.load(freq)
        assert b_f.artifact_type == "tfr" and b_f.data.shape == (5, 20, 193)
        disp_f = plot_loaded(b_f)
        assert disp_f.fig is not None
        plt.close(disp_f.fig)

    def test_golden_besa_avr_mul_and_elp(self) -> None:
        bdir = _GOLDEN_ROOT / "besa"
        elp = bdir / "eegbci_16ch.elp"
        avr = bdir / "eegbci_erp.avr"
        mul = bdir / "eegbci_erp.mul"

        rep_avr = inspect_path(avr)
        assert rep_avr.software == "besa" and rep_avr.artifact_type == "waveforms"
        b_avr = bp.load(avr, coords_path=elp)
        assert b_avr.data.shape == (16, 161) and b_avr.montage is not None
        assert b_avr.provenance.recomputed is False

        rep_mul = inspect_path(mul)
        assert rep_mul.software == "besa" and rep_mul.artifact_type == "waveforms"
        b_mul = bp.load(mul, coords_path=elp)
        assert np.allclose(b_mul.data, b_avr.data, atol=1e-5)
        assert np.allclose(b_mul.times_ms, b_avr.times_ms, atol=1e-5)
        disp_avr = plot_loaded(b_avr)
        assert disp_avr.fig is not None
        plt.close(disp_avr.fig)


# ===========================================================================
# 10. Lightweight Metadata-Only Inspection & Resolved Path Handoff Regressions
# ===========================================================================


class TestLightweightMetadataInspection:
    """Verify metadata-only sniffing and resolved path handoff eliminate redundant full-file reads."""

    def test_fieldtrip_v5_compressed_directory_read_counts_and_handoff(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import brainplot._readers.fieldtrip as ft_mod

        rng = np.random.default_rng(301)
        ft_dir = tmp_path / "ft_comp_dir"
        ft_dir.mkdir()

        savemat(
            ft_dir / "a_elec.mat",
            {"elec": {"elecpos": XYZ_MM_4, "label": np.array(CH_4, dtype=object), "unit": "mm"}},
            do_compression=True,
        )
        avg_1 = rng.normal(0.0, 2.0, (4, 40))
        for idx, arr in enumerate((avg_1, rng.normal(0.0, 2.0, (4, 40)), rng.normal(0.0, 2.0, (4, 40))), start=1):
            savemat(
                ft_dir / f"cond{idx}_timelock.mat",
                {
                    "tl": {
                        "avg": arr,
                        "time": np.linspace(0.0, 0.39, 40),
                        "label": np.array(CH_4, dtype=object),
                        "dimord": "chan_time",
                    }
                },
                do_compression=True,
            )

        calls: list[Path] = []
        real_load = ft_mod.load_mat_file

        def _counted_load(path: str | Path) -> dict[str, Any]:
            calls.append(Path(path))
            return real_load(path)

        monkeypatch.setattr(ft_mod, "load_mat_file", _counted_load)

        # Standalone inspect_path must deserialize 0 full .mat files
        rep = inspect_path(ft_dir)
        assert calls == []
        assert rep.software == "fieldtrip"
        assert rep.artifact_type == "waveforms"
        assert rep.details["primary_file"].endswith("cond1_timelock.mat")
        assert rep.details["coords_file"].endswith("a_elec.mat")
        assert rep.details["var_name"] == "tl"
        assert rep.details["ft_type"] == "timelock"
        assert rep.details["dimord"] == "chan_time"

        # Auto-detected load_analysis on M=4 directory must perform exactly 2 full .mat reads (target + coords)
        bundle = load_analysis(ft_dir)
        assert len(calls) == 2
        assert {c.name for c in calls} == {"cond1_timelock.mat", "a_elec.mat"}
        assert np.allclose(bundle.data, avg_1)
        assert bundle.montage is not None
        assert np.allclose(bundle.montage.positions, XYZ_MM_4 * 0.001)

    def test_fieldtrip_v5_uncompressed_and_flat_struct_zero_full_reads(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import brainplot._readers.fieldtrip as ft_mod

        rng = np.random.default_rng(302)
        p_uncomp = tmp_path / "uncomp_freq.mat"
        savemat(
            p_uncomp,
            {
                "tfr": {
                    "powspctrm": rng.normal(0.0, 1.0, (4, 8, 25)),
                    "freq": np.linspace(4.0, 32.0, 8),
                    "time": np.linspace(0.0, 0.48, 25),
                    "label": np.array(CH_4, dtype=object),
                    "dimord": "chan_freq_time",
                }
            },
            do_compression=False,
        )

        p_flat = tmp_path / "flat_timelock.mat"
        savemat(
            p_flat,
            {
                "avg": rng.normal(0.0, 1.0, (4, 25)),
                "time": np.linspace(0.0, 0.24, 25),
                "label": np.array(CH_4, dtype=object),
                "dimord": "chan_time",
            },
            do_compression=True,
        )

        p_source = tmp_path / "comp_source.mat"
        savemat(
            p_source,
            {
                "src": {
                    "pos": np.array([[0.01, 0.02, 0.03], [-0.01, 0.02, 0.03]]),
                    "avg": {"pow": np.ones((2, 10))},
                }
            },
            do_compression=True,
        )

        def _forbid_load(path: str | Path) -> dict[str, Any]:
            raise AssertionError(f"load_mat_file should not be called during sniffing: {path}")

        monkeypatch.setattr(ft_mod, "load_mat_file", _forbid_load)

        rep_u = inspect_path(p_uncomp)
        assert rep_u.software == "fieldtrip"
        assert rep_u.artifact_type == "tfr"
        assert rep_u.details["var_name"] == "tfr"
        assert rep_u.details["ft_type"] == "freq"
        assert rep_u.details["dimord"] == "chan_freq_time"

        rep_f = inspect_path(p_flat)
        assert rep_f.software == "fieldtrip"
        assert rep_f.artifact_type == "waveforms"
        assert rep_f.details["var_name"] == "<root>"
        assert rep_f.details["ft_type"] == "timelock"
        assert rep_f.details["dimord"] == "chan_time"

        rep_s = inspect_path(p_source)
        assert rep_s.software == "fieldtrip"
        assert rep_s.artifact_type == "source"
        assert rep_s.details["var_name"] == "src"
        assert rep_s.details["ft_type"] == "source"

    def test_fieldtrip_v73_hdf5_inspect_skips_h5_to_python(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import brainplot._readers.fieldtrip as ft_mod

        p_v73 = tmp_path / "timelock_v73_light.mat"
        with h5py.File(p_v73, "w") as fh:
            tl = fh.create_group("tl")
            tl.create_dataset("avg", data=np.zeros((20, 4), dtype=np.float64))
            tl.create_dataset("time", data=np.linspace(0.0, 0.19, 20).reshape(-1, 1))
            tl.create_dataset("label", data=np.zeros((1, 4), dtype=np.uint16))
            ds_dim = tl.create_dataset("dimord", data=np.array([ord(c) for c in "chan_time"], dtype=np.uint16))
            ds_dim.attrs["MATLAB_class"] = "char"

        p_src_v73 = tmp_path / "source_v73_light.mat"
        with h5py.File(p_src_v73, "w") as fh:
            src = fh.create_group("src")
            src.create_dataset("pos", data=np.zeros((3, 5), dtype=np.float64))
            avg_grp = src.create_group("avg")
            avg_grp.create_dataset("pow", data=np.ones((10, 5), dtype=np.float64))

        def _forbid_h5(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("_h5_to_python must not be called during HDF5 sniffing")

        def _forbid_load(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("load_mat_file must not be called during HDF5 sniffing")

        monkeypatch.setattr(ft_mod, "_h5_to_python", _forbid_h5)
        monkeypatch.setattr(ft_mod, "load_mat_file", _forbid_load)

        rep = inspect_path(p_v73)
        assert rep.software == "fieldtrip"
        assert rep.artifact_type == "waveforms"
        assert rep.details["var_name"] == "tl"
        assert rep.details["ft_type"] == "timelock"
        assert rep.details["dimord"] == "chan_time"

        rep_src = inspect_path(p_src_v73)
        assert rep_src.software == "fieldtrip"
        assert rep_src.artifact_type == "source"
        assert rep_src.details["var_name"] == "src"
        assert rep_src.details["ft_type"] == "source"

    def test_eeglab_external_fdt_and_embedded_set_fromfile_counts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rng = np.random.default_rng(303)
        nbchan, pnts, trials = 4, 30, 5
        raw_ctt = rng.normal(0.0, 2.0, (nbchan, pnts, trials)).astype(np.float32)

        # 1. External .fdt pair
        fdt_path = tmp_path / "sub01.fdt"
        raw_ctt.ravel(order="F").tofile(fdt_path)
        set_ext = tmp_path / "sub01.set"
        savemat(
            set_ext,
            {
                "EEG": {
                    "nbchan": nbchan,
                    "pnts": pnts,
                    "trials": trials,
                    "srate": 250.0,
                    "xmin": -0.1,
                    "data": "sub01.fdt",
                }
            },
        )

        # 2. Embedded .set (continuous, flat -struct like native EEGLAB)
        set_emb = tmp_path / "sub_emb.set"
        savemat(
            set_emb,
            {
                "nbchan": nbchan,
                "pnts": pnts,
                "trials": 1,
                "srate": 200.0,
                "xmin": 0.0,
                "data": raw_ctt[:, :, 0],
            },
        )

        fromfile_calls = 0
        real_fromfile = np.fromfile

        def _counted_fromfile(*args: Any, **kwargs: Any) -> Any:
            nonlocal fromfile_calls
            fromfile_calls += 1
            return real_fromfile(*args, **kwargs)

        monkeypatch.setattr(np, "fromfile", _counted_fromfile)

        # inspect_path on external .set/.fdt must call np.fromfile 0 times
        rep_ext = inspect_path(set_ext)
        assert fromfile_calls == 0
        assert rep_ext.software == "eeglab"
        assert rep_ext.artifact_type == "epochs"
        assert rep_ext.n_channels == nbchan
        assert rep_ext.n_times == pnts
        assert rep_ext.sfreq == 250.0
        assert rep_ext.companion_files == [str(fdt_path)]

        # load_analysis on external .set/.fdt must call np.fromfile exactly 1 time
        bundle_ext = load_analysis(set_ext)
        assert fromfile_calls == 1
        assert bundle_ext.artifact_type == "epochs"
        assert np.allclose(bundle_ext.data, np.transpose(raw_ctt, (2, 0, 1)), atol=1e-6)

        # inspect_path on embedded .set (and real native EEGLAB fixtures) must call np.fromfile 0 times
        fromfile_calls = 0
        rep_emb = inspect_path(set_emb)
        assert fromfile_calls == 0
        assert rep_emb.software == "eeglab"
        assert rep_emb.artifact_type == "waveforms"
        assert rep_emb.n_channels == nbchan
        assert rep_emb.n_times == pnts
        assert rep_emb.sfreq == 200.0
        assert rep_emb.companion_files == []

        for native_set in (_EEGLAB_NATIVE_ROOT / "G1" / "sub01.set", _EEGLAB_NATIVE_ROOT / "G1" / "sub02.set"):
            fromfile_calls = 0
            rep_nat = inspect_path(native_set)
            assert fromfile_calls == 0
            assert rep_nat.software == "eeglab"
            assert rep_nat.n_channels == 32
            assert rep_nat.n_times == 128
            assert rep_nat.sfreq == 128.0

    def test_error_handling_preserved_for_corrupt_and_missing_files(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            inspect_path(tmp_path / "does_not_exist.mat")

        corrupt = tmp_path / "corrupt.mat"
        corrupt.write_bytes(b"not a valid mat file payload")
        with pytest.raises(IngestionValidationError):
            inspect_path(corrupt)


# ===========================================================================
# 11. Strict Plugin Contracts & Artifact-Aware Payload Adapter Regressions
# ===========================================================================


class TestStrictPluginContractsAndAdapters:
    def _build_complete_microstate_bundle(self, tmp_path: Path, *, gev: float = 0.78) -> AnalysisBundle:
        rng = np.random.default_rng(2026)
        n_tf = 40
        gfp = np.linspace(1.2, 4.2, n_tf)
        dis = np.linspace(0.15, 0.75, n_tf)
        labels = np.array([(i // 10) + 1 for i in range(n_tf)], dtype=int)
        gev_vec = np.full(n_tf, gev)
        seg_path = _write_cartool_seg(tmp_path / "complete.seg", gfp, dis, labels, gev_vec, n_clusters=4)
        xyz_path = _write_cartool_xyz(tmp_path / "complete.xyz")

        bundle = read_cartool(seg_path, sfreq=200.0, tmin_ms=0.0)
        montage_bundle = read_cartool(xyz_path)
        bundle.ch_names = list(montage_bundle.ch_names)
        bundle.montage = montage_bundle.montage
        bundle.aux["templates"] = rng.normal(0.0, 1.0, (4, 4))
        bundle.aux["correlations"] = np.array([0.85, 0.78, 0.82, 0.74])
        bundle.aux["subject_sequences"] = np.vstack(
            [
                (labels - 1),
                np.roll(labels - 1, 3),
                np.roll(labels - 1, 7),
            ]
        )
        bundle.aux["title"] = "Cartool Complete Bundle"
        return bundle

    def test_unknown_plugin_raises_with_registered_list(self, tmp_path: Path) -> None:
        ep_path = _write_cartool_ep(tmp_path / "u.ep", np.ones((10, 4)))
        bundle = read_cartool(ep_path, sfreq=100.0)
        with pytest.raises(IngestionValidationError) as exc_info:
            plot_loaded(bundle, plugin="nonexistent_plugin_xyz")
        msg = str(exc_info.value)
        assert "nonexistent_plugin_xyz" in msg
        assert "microstate_approach_gfp" in msg
        assert "microstate_approach_share" in msg

    def test_custom_plugins_across_all_artifact_types_and_error_propagation(self, tmp_path: Path) -> None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        from brainplot import plugins as plugins_mod

        rng = np.random.default_rng(42)
        xyz_path = _write_cartool_xyz(tmp_path / "cap4.xyz")
        montage_b = read_cartool(xyz_path)
        ep_b = read_cartool(
            _write_cartool_ep(tmp_path / "w.ep", rng.normal(0, 1, (20, 4))), coords_path=xyz_path, sfreq=100.0
        )
        tpl_b = read_cartool(
            _write_cartool_eph(tmp_path / "t.eph", rng.normal(0, 1, (4, 4)), sfreq=0.0), coords_path=xyz_path
        )
        seg_b = read_cartool(
            _write_cartool_seg(
                tmp_path / "s.seg",
                np.linspace(1.0, 3.0, 20),
                np.linspace(0.1, 0.5, 20),
                np.array([(i // 5) + 1 for i in range(20)]),
                np.full(20, 0.7),
            ),
            sfreq=100.0,
        )

        p_set = tmp_path / "ep.set"
        savemat(
            p_set,
            {
                "EEG": {
                    "nbchan": 4,
                    "pnts": 20,
                    "trials": 3,
                    "srate": 100.0,
                    "times": np.linspace(0.0, 190.0, 20),
                    "data": rng.normal(0, 1, (4, 20, 3)),
                }
            },
        )
        epochs_b = read_eeglab(p_set)

        p_tfr = tmp_path / "tfr.mat"
        savemat(
            p_tfr,
            {
                "tfr": {
                    "powspctrm": rng.normal(0, 1, (4, 6, 15)),
                    "freq": np.linspace(4.0, 24.0, 6),
                    "time": np.linspace(0.0, 0.28, 15),
                    "label": np.array(CH_4, dtype=object),
                    "dimord": "chan_freq_time",
                }
            },
        )
        tfr_b = read_fieldtrip(p_tfr)

        besa_dir = tmp_path / "stats_proj"
        _write_besa_cluster_project(besa_dir)
        stats_b = read_besa(besa_dir)

        p_src = tmp_path / "src.mat"
        savemat(
            p_src,
            {
                "src": {
                    "pos": np.array([[0.01, 0.02, 0.03], [-0.01, 0.02, 0.03], [0.0, -0.02, 0.04]]),
                    "time": np.linspace(0.0, 0.2, 10),
                    "avg": {"pow": np.abs(rng.normal(1.0, 0.2, (3, 10)))},
                }
            },
        )
        src_b = read_fieldtrip(p_src)

        captured: dict[str, dict[str, Any]] = {}

        def _custom_ok(data: dict[str, Any], *, ax=None, fig=None, ppt=None, **kwargs):
            del ax, ppt, kwargs
            captured[data["artifact_type"]] = data
            fig = fig or Figure(figsize=(4.0, 2.5), dpi=100)
            FigureCanvasAgg(fig)
            ax0 = fig.add_subplot(111)
            ax0.plot([0, 1], [0, 1])
            return fig

        def _custom_boom(data: dict[str, Any], *, ax=None, fig=None, ppt=None, **kwargs):
            del data, ax, fig, ppt, kwargs
            raise RuntimeError("custom plugin exploded intentionally")

        ok_name = "test_artifact_dispatch_ok"
        boom_name = "test_artifact_dispatch_boom"
        plugins_mod.register_plugin(
            plugins_mod.PlotPlugin(
                name=ok_name,
                title="Test Artifact Dispatch",
                description="Verifies artifact-aware payload dispatch.",
                domain="test",
                data_formats=("dict",),
                required_fields=("provenance",),
                renderer=_custom_ok,
            ),
            overwrite=True,
        )
        plugins_mod.register_plugin(
            plugins_mod.PlotPlugin(
                name=boom_name,
                title="Test Failing Custom Plugin",
                description="Verifies exception propagation.",
                domain="test",
                data_formats=("dict",),
                required_fields=("provenance",),
                renderer=_custom_boom,
            ),
            overwrite=True,
        )
        try:
            bundles = [ep_b, epochs_b, tpl_b, seg_b, tfr_b, stats_b, src_b, montage_b]
            expected_keys = {
                "waveforms": "data",
                "epochs": "epochs",
                "templates": "centers",
                "segmentation": "labels",
                "tfr": "freqs",
                "stats": "values",
                "source": "pos",
                "montage": "positions",
            }
            for b in bundles:
                fig = plot_loaded(b, plugin=ok_name)
                assert getattr(fig, "_brainplot_plugin", None) == ok_name
                payload = captured[b.artifact_type]
                assert expected_keys[b.artifact_type] in payload
                assert payload["recomputed"] is False
                plt.close(fig)

            # Custom plugin runtime exception must propagate verbatim (not turned into unknown-plugin error)
            with pytest.raises(RuntimeError, match="custom plugin exploded intentionally"):
                plot_loaded(tfr_b, plugin=boom_name)
        finally:
            plugins_mod.unregister_plugin(ok_name)
            plugins_mod.unregister_plugin(boom_name)

    def test_complete_microstate_bundle_renders_via_render_plugin_with_style_and_qa(self, tmp_path: Path) -> None:
        bundle = self._build_complete_microstate_bundle(tmp_path, gev=0.78)

        with bp.theme("nature", palette="okabe_ito"):
            fig14 = plot_loaded(bundle, plugin="microstate_approach_gfp", ppt=True, validate_qa=True)
            assert getattr(fig14, "_brainplot_plugin", None) == "microstate_approach_gfp"
            assert hasattr(fig14, "_brainplot_qa")
            assert fig14._brainplot_qa["fail_count"] == 0
            topo_axes_14 = [ax for ax in fig14.axes if getattr(ax, "_brainplot_is_topomap", False)]
            assert len(topo_axes_14) == 4
            plt.close(fig14)

            fig15 = plot_loaded(bundle, plugin="microstate_approach_share", ppt=True, validate_qa=True)
            assert getattr(fig15, "_brainplot_plugin", None) == "microstate_approach_share"
            assert hasattr(fig15, "_brainplot_qa")
            assert fig15._brainplot_qa["fail_count"] == 0
            topo_axes_15 = [ax for ax in fig15.axes if getattr(ax, "_brainplot_is_topomap", False)]
            assert len(topo_axes_15) == 4
            plt.close(fig15)

    def test_validate_qa_hard_gate_failure_propagates_value_error(self, tmp_path: Path) -> None:
        # Out-of-bounds GEV (1.5 > 1.0) triggers plugin_gfp_bounds FAIL in evaluate_figure()
        bad_bundle = self._build_complete_microstate_bundle(tmp_path, gev=1.5)
        with pytest.raises(ValueError, match="failed hard-gate QA"):
            plot_loaded(bad_bundle, plugin="microstate_approach_gfp", ppt=True, validate_qa=True)

    def test_standalone_seg_raises_actionable_error_while_gfp_and_ribbon_work(self, tmp_path: Path) -> None:
        seg_path = _write_cartool_seg(
            tmp_path / "standalone.seg",
            np.linspace(1.0, 4.0, 40),
            np.linspace(0.1, 0.8, 40),
            np.array([(i // 10) + 1 for i in range(40)]),
            np.full(40, 0.72),
        )
        b_seg = load_analysis(seg_path, sfreq=200.0)

        for pname in ("microstate_approach_gfp", "microstate_approach_share"):
            with pytest.raises(IngestionValidationError) as exc_info:
                plot_loaded(b_seg, plugin=pname)
            msg = str(exc_info.value)
            assert "approaches" in msg
            assert "templates" in msg
            assert "info/ch_names" in msg
            assert "kind='gfp'" in msg

        d_gfp = bp.plot(b_seg, kind="gfp")
        assert d_gfp.fig is not None
        plt.close(d_gfp.fig)

        d_rib = bp.plot(b_seg, kind="ribbon")
        assert d_rib.fig is not None
        plt.close(d_rib.fig)

    def test_inspect_path_only_recommends_slide_plugins_when_contract_satisfied(self, tmp_path: Path) -> None:
        # Standalone .seg and .eph must NOT recommend Slide 14/15 plugins
        seg_path = _write_cartool_seg(
            tmp_path / "only.seg",
            np.linspace(1.0, 3.0, 20),
            np.linspace(0.1, 0.5, 20),
            np.array([(i // 5) + 1 for i in range(20)]),
            np.full(20, 0.7),
        )
        rep_seg = inspect_path(seg_path)
        assert "microstate_approach_gfp" not in rep_seg.recommended_plugins
        assert "microstate_approach_share" not in rep_seg.recommended_plugins

        eph_path = _write_cartool_eph(tmp_path / "only_tpl.eph", np.ones((4, 4)), sfreq=0.0)
        rep_eph = inspect_path(eph_path)
        assert "microstate_approach_gfp" not in rep_eph.recommended_plugins
        assert "microstate_approach_share" not in rep_eph.recommended_plugins

        # A JSON artifact satisfying the plugin contract DOES recommend Slide 14/15 plugins
        import json

        complete_json = tmp_path / "multi_approach.json"
        complete_json.write_text(
            json.dumps(
                {
                    "times_ms": [0.0, 10.0, 20.0],
                    "gfp": [1.0, 2.0, 1.5],
                    "approaches": [
                        {
                            "title": "A1",
                            "templates": [[1.0, -1.0], [-1.0, 1.0]],
                            "gfp": [1.0, 2.0, 1.5],
                            "segmentation": [0, 1, 0],
                            "subject_sequences": [[0, 1, 0]],
                            "share": [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        rep_complete = inspect_path(complete_json)
        assert "microstate_approach_gfp" in rep_complete.recommended_plugins
        assert "microstate_approach_share" in rep_complete.recommended_plugins

    def test_multi_approach_zero_based_bundle_preserves_state_names_and_qa(self) -> None:
        from brainplot._render.microstate_comparison import build_demo_approach_data_from_eegbci
        from brainplot.ingest import Provenance

        fixture = Path(__file__).resolve().parents[1] / "examples" / "data" / "eegbci_real_fixture.npz"
        demo14 = build_demo_approach_data_from_eegbci(fixture, kind="gfp", n_approaches=2)
        demo15 = build_demo_approach_data_from_eegbci(fixture, kind="share", n_approaches=2)

        b14 = AnalysisBundle(
            data=np.asarray(demo14["approaches"][0]["segmentation"], dtype=int),
            ch_names=list(demo14["ch_names"]),
            times_ms=np.asarray(demo14["times_ms"], dtype=float),
            sfreq=float(demo14.get("sfreq", 160.0)),
            provenance=Provenance(source_software="cartool", artifact_type="segmentation", recomputed=False),
            aux={
                "gfp": np.asarray(demo14["approaches"][0]["gfp"], dtype=float),
                "approaches": demo14["approaches"],
                "info": demo14["info"],
            },
        )
        b15 = AnalysisBundle(
            data=np.asarray(demo14["approaches"][0]["segmentation"], dtype=int),
            ch_names=list(demo15["ch_names"]),
            times_ms=np.asarray(demo15["times_ms"], dtype=float),
            sfreq=float(demo15.get("sfreq", 160.0)),
            provenance=Provenance(source_software="cartool", artifact_type="segmentation", recomputed=False),
            aux={
                "approaches": demo15["approaches"],
                "info": demo15["info"],
            },
        )
        p14 = b14.to_slide14_payload()
        assert len(p14["state_names"]) == np.asarray(demo14["approaches"][0]["templates"]).shape[0]
        assert p14["recomputed"] is False

        p15 = b15.to_slide15_payload()
        assert len(p15["state_names"]) == np.asarray(demo15["approaches"][0]["templates"]).shape[0]
        assert p15["recomputed"] is False

        fig14 = plot_loaded(b14, plugin="microstate_approach_gfp", validate_qa=True)
        assert fig14._brainplot_qa["fail_count"] == 0
        plt.close(fig14)

        fig15 = plot_loaded(b15, plugin="microstate_approach_share", validate_qa=True)
        assert fig15._brainplot_qa["fail_count"] == 0
        plt.close(fig15)


def test_eeglab_fdt_path_traversal_and_symlink_escape_blocked(tmp_path: Path) -> None:
    """Proof test for Insight 8f100294: block relative, absolute, and symlink escapes in EEG.data."""
    from brainplot._readers.eeglab import sniff_eeglab_set

    outside_dir = tmp_path / "outside"
    dataset_dir = tmp_path / "dataset"
    outside_dir.mkdir()
    dataset_dir.mkdir()

    sentinel = outside_dir / "sentinel.bin"
    np.array([1.25, -2.5, 3.75, 42.0], dtype="<f4").tofile(sentinel)

    # 1. Relative ../ traversal
    probe_rel = dataset_dir / "probe_rel.set"
    savemat(probe_rel, {"nbchan": 1, "pnts": 4, "trials": 1, "srate": 250.0, "data": "../outside/sentinel.bin"})
    assert sniff_eeglab_set(probe_rel)["companion_files"] == []
    assert bp.inspect(probe_rel)["companion_files"] == []
    with pytest.raises(IngestionValidationError, match="traversal|outside"):
        load_analysis(probe_rel)

    # 2. Absolute POSIX path pointing to an existing outside file (no sibling inside dataset_dir)
    probe_abs = dataset_dir / "probe_abs.set"
    savemat(probe_abs, {"nbchan": 1, "pnts": 4, "trials": 1, "srate": 250.0, "data": str(sentinel.resolve())})
    assert sniff_eeglab_set(probe_abs)["companion_files"] == []
    assert bp.inspect(probe_abs)["companion_files"] == []
    with pytest.raises(IngestionValidationError, match="outside"):
        load_analysis(probe_abs)

    # 3. Escaping symlink inside dataset_dir
    escape_link = dataset_dir / "escape.fdt"
    escape_link.symlink_to(sentinel)
    probe_sym = dataset_dir / "probe_sym.set"
    savemat(probe_sym, {"nbchan": 1, "pnts": 4, "trials": 1, "srate": 250.0, "data": "escape.fdt"})
    assert sniff_eeglab_set(probe_sym)["companion_files"] == []
    with pytest.raises(IngestionValidationError, match="outside"):
        load_analysis(probe_sym)

    # 4. Valid sibling .fdt inside dataset_dir still works
    valid_fdt = dataset_dir / "valid.fdt"
    expected = np.array([1.0, 2.0, 3.0, 4.0], dtype="<f4")
    expected.tofile(valid_fdt)
    valid_set = dataset_dir / "valid.set"
    savemat(valid_set, {"nbchan": 1, "pnts": 4, "trials": 1, "srate": 250.0, "data": "valid.fdt"})
    assert sniff_eeglab_set(valid_set)["companion_files"] == [str(valid_fdt)]
    bundle_valid = load_analysis(valid_set)
    assert np.allclose(bundle_valid.data.ravel(), expected, atol=1e-6)

    # 5. Explicit trusted caller fdt_path= override still works
    bundle_override = read_eeglab(probe_abs, fdt_path=sentinel)
    assert np.allclose(bundle_override.data.ravel(), [1.25, -2.5, 3.75, 42.0], atol=1e-6)


def test_orphaned_tabular_loaders_and_filter_dataframe_removed() -> None:
    """Proof test for Insight edf28fe2: 7 dead tabular loaders and filter_dataframe are removed."""
    from brainplot import _safe_query
    from brainplot._readers import tabular

    removed_tabular = (
        "load_erp_table",
        "load_connectivity",
        "load_any_table",
        "load_continuous_timeseries",
        "aggregate_behavior_table",
        "load_subject_wide_table",
        "validate_table_schema",
        "filter_dataframe",
    )
    for name in removed_tabular:
        assert not hasattr(tabular, name), f"Orphaned symbol {name!r} should be removed from tabular.py"

    assert not hasattr(_safe_query, "filter_dataframe")
    assert callable(_safe_query.validate_query)
    assert callable(_safe_query.eval_query_mask)
    assert callable(tabular.load_tfr_precomputed)
    assert callable(tabular.load_stats_table)
    assert callable(tabular.infer_table_schema)
