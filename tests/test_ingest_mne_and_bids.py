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
