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
        assert "microstate_approach_gfp" in rep.recommended_plugins
        assert "microstate_approach_share" in rep.recommended_plugins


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
            plot_loaded(b_seg, plugin="microstate_approach_gfp"),
            plot_loaded(b_seg, plugin="microstate_approach_share"),
        ):
            assert disp.fig is not None
            plt.close(disp.fig)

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
