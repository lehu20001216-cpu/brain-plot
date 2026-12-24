"""Tests for Feature B: Native MNE formats (.vhdr/.edf/.bdf/.stc/*-psd.h5) & zero-dep BIDS-EEG."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import mne
import numpy as np
import pytest

import brainplot as bp
from brainplot._readers.bids import _find_bids_sidecar, is_bids_eeg_dir

MONTAGE_NAME = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"


def _write_minimal_edf(path: Path, ch_names: list[str], data_uv: np.ndarray, sfreq: int = 100) -> None:
    """Write a valid EDF file using only the Python standard library (no edfio dependency)."""
    n_ch, n_samples = data_uv.shape
    n_records = max(1, n_samples // sfreq)
    samples_per_rec = sfreq
    trimmed = data_uv[:, : n_records * samples_per_rec]

    def _pad(s: str, n: int) -> bytes:
        return s.encode("ascii")[:n].ljust(n, b" ")

    header_bytes = 256 + 256 * n_ch
    hdr = b"".join(
        [
            _pad("0", 8),  # version
            _pad("X X X X", 80),  # patient
            _pad("Startdate 01-JAN-2025 X X X", 80),  # recording
            _pad("01.01.25", 8),  # startdate
            _pad("00.00.00", 8),  # starttime
            _pad(str(header_bytes), 8),
            _pad("", 44),  # reserved
            _pad(str(n_records), 8),
            _pad("1", 8),  # record duration (1 s)
            _pad(str(n_ch), 4),
        ]
    )
    assert len(hdr) == 256

    phys_min, phys_max = -100.0, 100.0
    dig_min, dig_max = -32768, 32767
    sig_hdr = b"".join(
        [
            b"".join(_pad(ch, 16) for ch in ch_names),
            b"".join(_pad("AgAgCl", 80) for _ in ch_names),
            b"".join(_pad("uV", 8) for _ in ch_names),
            b"".join(_pad(f"{phys_min:g}", 8) for _ in ch_names),
            b"".join(_pad(f"{phys_max:g}", 8) for _ in ch_names),
            b"".join(_pad(str(dig_min), 8) for _ in ch_names),
            b"".join(_pad(str(dig_max), 8) for _ in ch_names),
            b"".join(_pad("", 80) for _ in ch_names),
            b"".join(_pad(str(samples_per_rec), 8) for _ in ch_names),
            b"".join(_pad("", 32) for _ in ch_names),
        ]
    )
    assert len(sig_hdr) == 256 * n_ch

    # Scale uV -> int16
    scale = (dig_max - dig_min) / (phys_max - phys_min)
    chunks: list[bytes] = [hdr, sig_hdr]
    for rec in range(n_records):
        s0, s1 = rec * samples_per_rec, (rec + 1) * samples_per_rec
        for ch_idx in range(n_ch):
            vals = np.clip(trimmed[ch_idx, s0:s1], phys_min, phys_max)
            dig = np.round((vals - phys_min) * scale + dig_min).astype("<i2")
            chunks.append(struct.pack(f"<{samples_per_rec}h", *dig.tolist()))

    path.write_bytes(b"".join(chunks))


def _make_raw(n_ch: int = 4, sfreq: float = 100.0, duration: float = 2.0) -> mne.io.RawArray:
    montage = mne.channels.make_standard_montage(MONTAGE_NAME)
    ch_names = montage.ch_names[:n_ch]
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    info.set_montage(montage)
    n_times = int(sfreq * duration)
    times = np.arange(n_times) / sfreq
    data = np.vstack([10e-6 * np.sin(2 * np.pi * (8.0 + i) * times) for i in range(n_ch)])
    return mne.io.RawArray(data, info, verbose=False)


def test_ingest_native_edf_file(tmp_path: Path):
    ch_names = ["Fz", "Cz", "Pz", "Oz"]
    sfreq = 100
    times = np.arange(2 * sfreq) / sfreq
    data_uv = np.vstack([12.0 * np.sin(2 * np.pi * (8.0 + i) * times) for i in range(len(ch_names))])
    edf_path = tmp_path / "sample.edf"
    _write_minimal_edf(edf_path, ch_names, data_uv, sfreq=sfreq)

    b_edf = bp.load(edf_path)
    assert b_edf.artifact_type == "waveforms"
    assert b_edf.data.shape == (4, 200)
    assert list(b_edf.ch_names) == ch_names
    # Values should be scaled to uV (~12 uV peak, not 1.2e-5 V)
    assert float(np.max(np.abs(b_edf.data))) > 5.0


def test_ingest_native_stc_auto_pairing_and_psd_h5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import importlib.util

    # 1. SourceEstimate .stc auto-pairing (-lh.stc + -rh.stc)
    rng = np.random.default_rng(5)
    stc = mne.SourceEstimate(
        rng.normal(0.0, 1.0, size=(12, 30)),
        vertices=[np.arange(6), np.arange(6)],
        tmin=-0.1,
        tstep=0.01,
    )
    stc_stem = tmp_path / "grand_avg"
    stc.save(str(stc_stem), overwrite=True, verbose=False)
    lh_path = tmp_path / "grand_avg-lh.stc"
    assert lh_path.is_file()

    b_stc = bp.load(lh_path)
    assert b_stc.artifact_type == "source"
    assert b_stc.data.shape == (12, 30)
    assert b_stc.times_s is not None and len(b_stc.times_s) == 30

    # 2. MNE Spectrum *-psd.h5
    raw = _make_raw(n_ch=4, sfreq=100.0, duration=4.0)
    spec = raw.compute_psd(fmin=1.0, fmax=40.0, verbose=False)
    psd_path = tmp_path / "sub01-psd.h5"
    if importlib.util.find_spec("h5io") is not None:
        spec.save(psd_path, overwrite=True, verbose=False)
    else:
        psd_path.write_bytes(b"synthetic-psd-h5")
        monkeypatch.setattr(mne.time_frequency, "read_spectrum", lambda *_a, **_kw: spec)
    b_psd = bp.load(psd_path)
    assert b_psd.artifact_type in ("tfr", "psd", "spectrum")
    assert b_psd.freqs_hz is not None and len(b_psd.freqs_hz) > 5


def _write_bids_dataset(root: Path, *, unit: str = "mm") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text(
        json.dumps({"Name": "Synthetic BIDS EEG", "BIDSVersion": "1.9.0"}),
        encoding="utf-8",
    )
    eeg_dir = root / "sub-01" / "ses-01" / "eeg"
    eeg_dir.mkdir(parents=True, exist_ok=True)

    ch_names = ["Fz", "Cz", "Pz", "Oz"]
    sfreq = 100
    times = np.arange(2 * sfreq) / sfreq
    data_uv = np.vstack([10.0 * np.sin(2 * np.pi * (8.0 + i) * times) for i in range(len(ch_names))])
    edf_file = eeg_dir / "sub-01_ses-01_task-oddball_run-01_eeg.edf"
    _write_minimal_edf(edf_file, ch_names, data_uv, sfreq=sfreq)

    # *_channels.tsv marking the 4th channel as bad
    ch_lines = ["name\ttype\tunits\tstatus"]
    for idx, ch in enumerate(ch_names):
        status = "bad" if idx == 3 else "good"
        ch_lines.append(f"{ch}\tEEG\tuV\t{status}")
    (eeg_dir / "sub-01_ses-01_task-oddball_run-01_channels.tsv").write_text(
        "\n".join(ch_lines) + "\n",
        encoding="utf-8",
    )

    # *_electrodes.tsv + *_coordsystem.json (with space-CapTrak entity)
    scale = 1000.0 if unit == "mm" else (100.0 if unit == "cm" else 1.0)
    elec_lines = ["name\tx\ty\tz"]
    for idx, ch in enumerate(ch_names):
        elec_lines.append(f"{ch}\t{(0.02 * (idx + 1)) * scale:.3f}\t{0.03 * scale:.3f}\t{0.08 * scale:.3f}")
    (eeg_dir / "sub-01_ses-01_space-CapTrak_electrodes.tsv").write_text(
        "\n".join(elec_lines) + "\n",
        encoding="utf-8",
    )
    (eeg_dir / "sub-01_ses-01_space-CapTrak_coordsystem.json").write_text(
        json.dumps({"EEGCoordinateSystem": "CapTrak", "EEGCoordinateUnits": unit}),
        encoding="utf-8",
    )
    return edf_file


@pytest.mark.parametrize("unit", ["mm", "cm"])
def test_bids_eeg_zero_dep_ingest_and_unit_conversion(tmp_path: Path, unit: str):
    bids_root = tmp_path / f"bids_{unit}"
    _write_bids_dataset(bids_root, unit=unit)
    assert is_bids_eeg_dir(bids_root) is True

    bundle = bp.load(bids_root, subject="01", session="01", task="oddball", run="01")
    entities = bundle.aux.get("bids_entities", {})
    assert entities.get("sub") == "01"
    assert entities.get("task") == "oddball"
    # Bad channel preserved from *_channels.tsv
    bad_chs = bundle.aux.get("bad_channels", [])
    assert bad_chs == ["Oz"]

    # Electrode coordinates converted to meters (values ~0.02..0.08 m, not 20..80 mm)
    assert bundle.montage is not None
    assert bundle.montage.coord_unit == "m"
    assert float(np.max(np.abs(bundle.montage.positions))) < 0.25


def test_bids_sidecar_strict_entity_subset_matching(tmp_path: Path):
    bids_root = tmp_path / "bids_strict"
    eeg_file = _write_bids_dataset(bids_root, unit="mm")
    eeg_dir = eeg_file.parent

    # Add a mismatched task sidecar in the same directory — must NOT match task-oddball
    wrong_task_ch = eeg_dir / "sub-01_ses-01_task-rest_channels.tsv"
    wrong_task_ch.write_text("name\ttype\tstatus\n", encoding="utf-8")

    # Add a mismatched run sidecar — must NOT match run-01
    wrong_run_ch = eeg_dir / "sub-01_ses-01_task-oddball_run-02_channels.tsv"
    wrong_run_ch.write_text("name\ttype\tstatus\n", encoding="utf-8")

    # Remove the exact run-01 channels.tsv so only mismatched ones remain locally, plus a root fallback
    exact_ch = eeg_dir / "sub-01_ses-01_task-oddball_run-01_channels.tsv"
    exact_ch.unlink()
    root_ch = bids_root / "task-oddball_channels.tsv"
    root_ch.write_text("name\ttype\tstatus\n", encoding="utf-8")

    found_ch = _find_bids_sidecar(eeg_file, "channels.tsv", root=bids_root)
    assert found_ch == root_ch, f"Expected root task-oddball fallback, got {found_ch}"

    # space-CapTrak electrodes.tsv MUST match even though eeg_file has no space- entity
    found_elec = _find_bids_sidecar(eeg_file, "electrodes.tsv", root=bids_root)
    assert found_elec is not None and found_elec.name == "sub-01_ses-01_space-CapTrak_electrodes.tsv"


def test_ingest_bids_raw_fif_and_standalone_raw_fif(tmp_path: Path):
    """Proof test for Insight 416f283a: BIDS *_eeg.fif and raw .fif load cleanly via read_mne."""
    raw = _make_raw(n_ch=4, sfreq=100.0, duration=2.0)

    # 1. BIDS-EEG *_eeg.fif recording
    bids_root = tmp_path / "bids_fif"
    bids_root.mkdir()
    (bids_root / "dataset_description.json").write_text(
        json.dumps({"Name": "BIDS FIF Test", "BIDSVersion": "1.9.0"}), encoding="utf-8"
    )
    eeg_dir = bids_root / "sub-01" / "ses-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    bids_fif = eeg_dir / "sub-01_ses-01_task-rest_eeg.fif"
    raw.save(bids_fif, overwrite=True, verbose=False)

    assert is_bids_eeg_dir(bids_root) is True
    b_bids = bp.load(bids_root, subject="01", session="01", task="rest")
    assert b_bids.artifact_type == "waveforms"
    assert b_bids.provenance.source_software == "bids"
    assert b_bids.data.shape == (4, 200)
    assert float(np.max(np.abs(b_bids.data))) > 5.0  # scaled to uV

    # 2. Standalone *-raw.fif and generic continuous .fif
    raw_fif = tmp_path / "sub01-raw.fif"
    generic_fif = tmp_path / "continuous_recording.fif"
    raw.save(raw_fif, overwrite=True, verbose=False)
    raw.save(generic_fif, overwrite=True, verbose=False)

    for target in (raw_fif, generic_fif):
        bundle = bp.load(target)
        assert bundle.artifact_type == "waveforms"
        assert bundle.data.shape == (4, 200)
        assert float(np.max(np.abs(bundle.data))) > 5.0


def test_h5io_declared_in_core_dependencies_and_tfr_h5_roundtrip(tmp_path: Path):
    """Proof test for Insight 416f283a: h5io is a core dependency and MNE *-tfr.h5 loads out of the box."""
    import tomllib

    from brainplot import _check_env

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    meta = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    deps = meta["project"]["dependencies"]
    assert any(d.lower().startswith("h5io") for d in deps), f"h5io missing from core dependencies: {deps}"
    assert "h5io" in _check_env.NEED

    # Real MNE AverageTFR *-tfr.h5 roundtrip (no monkeypatch)
    info = mne.create_info(["Fz", "Cz", "Pz"], sfreq=100.0, ch_types="eeg")
    rng = np.random.default_rng(11)
    ep_data = rng.normal(0.0, 10e-6, size=(4, 3, 100))
    epochs = mne.EpochsArray(ep_data, info, tmin=-0.2, verbose=False)
    freqs = np.array([8.0, 12.0, 20.0])
    tfr = epochs.compute_tfr("morlet", freqs=freqs, n_cycles=2.0, average=True, verbose=False)
    tfr_path = tmp_path / "sub01-tfr.h5"
    tfr.save(tfr_path, overwrite=True)

    bundle = bp.load(tfr_path)
    assert bundle.artifact_type == "tfr"
    assert bundle.data.shape == (3, 3, 100)
    assert np.allclose(bundle.freqs_hz, freqs)


def test_nested_mne_group_folder_inspect_and_filtered_load(tmp_path: Path):
    """Proof test for Insight 397418e1: nested MNE group folders inspect and load with group/subject/pattern filters."""
    from brainplot.ingest import IngestionValidationError

    info = mne.create_info(["Fz", "Cz", "Pz"], sfreq=100.0, ch_types="eeg")
    times = np.arange(50) / 100.0
    root = tmp_path / "study_nested"
    for grp, offset in (("Control", 1.0), ("Patient", 5.0)):
        gdir = root / grp
        gdir.mkdir(parents=True)
        for idx in (1, 2):
            ev = mne.EvokedArray(
                np.full((3, times.size), (offset + idx) * 1e-6),
                info,
                tmin=-0.1,
                comment="target",
                nave=20,
            )
            mne.write_evokeds(gdir / f"{grp[0]}{idx:02d}_demo-ave.fif", [ev], overwrite=True, verbose=False)

    rep = bp.inspect(root)
    assert rep["software"] == "mne"
    assert rep["artifact_type"] == "waveforms"
    assert rep["details"]["nested"] is True
    assert rep["details"]["groups"] == ["Control", "Patient"]
    assert rep["details"]["n_files"] == 4
    assert set(rep["details"]["files_by_group"].keys()) == {"Control", "Patient"}

    for several in ({}, {"group": "Patient"}):  # never the first person without a word
        with pytest.raises(IngestionValidationError, match="bp.load reads one"):
            bp.load(root, **several)

    b_default = bp.load(root, group="Control", subject="C01")
    assert b_default.artifact_type == "waveforms"
    assert b_default.aux["groups"] == ["Control", "Patient"]
    assert b_default.aux["selected_group"] == "Control"

    b_pat = bp.load(root, group="Patient", subject="P01")
    assert b_pat.aux["selected_group"] == "Patient"
    assert np.isclose(b_pat.data[0, 0], 6.0, atol=1e-4)

    b_sub = bp.load(root, group="Patient", subject="P02")
    assert np.isclose(b_sub.data[0, 0], 7.0, atol=1e-4)

    b_pat_match = bp.load(root, pattern="*C02*")
    assert np.isclose(b_pat_match.data[0, 0], 3.0, atol=1e-4)

    with pytest.raises(IngestionValidationError, match="no MNE files matched group"):
        bp.load(root, group="NonExistentGroup")


def test_single_pass_walk_bids_inspect_load_and_pruning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Proof test for Insight 03c7a4d9: single-pass os.walk, zero rglob, and sub-/ses-/derivatives pruning."""
    import os

    from brainplot._readers.bids import read_bids_eeg
    from brainplot._readers import tabular

    bids_root = tmp_path / "bids_multi"
    bids_root.mkdir()
    (bids_root / "dataset_description.json").write_text(
        json.dumps({"Name": "Multi-Sub BIDS", "BIDSVersion": "1.9.0"}), encoding="utf-8"
    )

    ch_names = ["Fz", "Cz", "Pz", "Oz"]
    sfreq = 100
    times = np.arange(2 * sfreq) / sfreq
    data_uv = np.vstack([10.0 * np.sin(2 * np.pi * (8.0 + i) * times) for i in range(4)])

    for s_idx in range(1, 5):
        eeg_dir = bids_root / f"sub-{s_idx:02d}" / "ses-01" / "eeg"
        eeg_dir.mkdir(parents=True)
        _write_minimal_edf(eeg_dir / f"sub-{s_idx:02d}_ses-01_task-oddball_eeg.edf", ch_names, data_uv, sfreq=sfreq)

    # Decoy derivatives directory that MUST be pruned during BIDS traversal
    deriv_dir = bids_root / "derivatives" / "prep" / "sub-99" / "eeg"
    deriv_dir.mkdir(parents=True)
    _write_minimal_edf(deriv_dir / "sub-99_task-oddball_eeg.edf", ch_names, data_uv, sfreq=sfreq)

    real_walk = os.walk
    real_rglob = Path.rglob
    walk_calls: list[str] = []
    visited_dirs: list[str] = []
    rglob_calls: list[str] = []

    def counting_walk(top, *args, **kwargs):
        walk_calls.append(str(top))
        for dirpath, dirnames, filenames in real_walk(top, *args, **kwargs):
            visited_dirs.append(str(dirpath))
            yield dirpath, dirnames, filenames

    def counting_rglob(self, pattern, *args, **kwargs):
        rglob_calls.append(f"{self}:{pattern}")
        return real_rglob(self, pattern, *args, **kwargs)

    monkeypatch.setattr(os, "walk", counting_walk)
    monkeypatch.setattr(Path, "rglob", counting_rglob)

    # 1. inspect_path on BIDS root: at most 1 os.walk, 0 rglob, derivatives never visited
    rep = bp.inspect(bids_root)
    assert rep["software"] == "bids"
    assert rep["details"]["n_recordings"] == 4
    assert len(walk_calls) == 1
    assert len(rglob_calls) == 0
    assert not any("derivatives" in d for d in visited_dirs)

    # 2. Auto-detected load_analysis without filters: at most 1 os.walk, 0 rglob
    walk_calls.clear()
    visited_dirs.clear()
    rglob_calls.clear()
    with pytest.raises(ValueError, match="holds 4 recordings"):
        bp.load(bids_root)
    assert len(walk_calls) == 1
    assert len(rglob_calls) == 0

    # 3. Filtered read_bids_eeg & load_analysis: at most 1 os.walk, never visits other sub-* or derivatives
    for fn in (
        lambda: read_bids_eeg(bids_root, subject="02", session="01"),
        lambda: bp.load(bids_root, subject="02", session="01"),
    ):
        walk_calls.clear()
        visited_dirs.clear()
        rglob_calls.clear()
        b_filt = fn()
        assert b_filt.aux["bids_entities"]["sub"] == "02"
        assert len(walk_calls) == 1
        assert len(rglob_calls) == 0
        assert not any("sub-01" in d or "sub-03" in d or "sub-04" in d or "derivatives" in d for d in visited_dirs)

    # 4. Non-BIDS FieldTrip directory with nested archive: 0 recursive walks
    from scipy.io import savemat

    ft_dir = tmp_path / "ft_shallow"
    (ft_dir / "archive" / "deep").mkdir(parents=True)
    for i in range(5):
        (ft_dir / "archive" / "deep" / f"junk_{i}.txt").write_text("x", encoding="utf-8")
    savemat(
        ft_dir / "timelock.mat",
        {
            "timelock": {
                "label": np.array(["Fz", "Cz"], dtype=object),
                "time": np.array([0.0, 0.1]),
                "avg": np.zeros((2, 2)),
            }
        },
    )
    walk_calls.clear()
    rglob_calls.clear()
    rep_ft = bp.inspect(ft_dir)
    assert rep_ft["software"] == "fieldtrip"
    assert len(walk_calls) == 0
    assert len(rglob_calls) == 0

    # 5. Generic non-BIDS directory: at most 1 os.walk and 0 rglob in both bp.inspect and tabular.inspect_path
    gen_dir = tmp_path / "generic_dir"
    (gen_dir / "subA").mkdir(parents=True)
    (gen_dir / "subA" / "table.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    walk_calls.clear()
    rglob_calls.clear()
    rep_gen = bp.inspect(gen_dir)
    assert rep_gen["artifact_type"] == "directory"
    assert rep_gen["details"]["legacy_inspect"]["counts"]["csv"] == 1
    assert len(walk_calls) == 1
    assert len(rglob_calls) == 0

    walk_calls.clear()
    rglob_calls.clear()
    rep_tab = tabular.inspect_path(gen_dir)
    assert rep_tab["counts"]["csv"] == 1
    assert len(walk_calls) == 1
    assert len(rglob_calls) == 0
