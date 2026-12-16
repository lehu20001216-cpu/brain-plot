"""Build compact, real-EEG-backed golden ingestion fixtures from PhysioNet EEGBCI v1.0.0.

All signal values in the generated Cartool, FieldTrip (v5 and v7.3 HDF5), and BESA
fixtures are derived directly from the checked-in real 64-channel human EEG fixture
``examples/data/eegbci_real_fixture.npz`` (PhysioNet EEGBCI v1.0.0, ODC-By 1.0).

IMPORTANT PROVENANCE NOTE:
These files are standards-compliant fixtures serialized by Python/SciPy/h5py/MNE
from real human EEG recordings — they are NOT native exports from commercial
Cartool, MATLAB FieldTrip, or BESA desktop GUIs. Native MATLAB/EEGLAB-authored
exports already live under ``brain-plot/test/data/eeglab/`` (read-only).
See ``MANIFEST.md`` in this directory for complete provenance and the pending
native desktop-software export checklist.
"""

from __future__ import annotations

from pathlib import Path
import struct

import h5py
import mne
import numpy as np
from scipy.io import savemat

REPO_ROOT = Path(__file__).resolve().parents[4]
EEGBCI_NPZ = REPO_ROOT / "examples" / "data" / "eegbci_real_fixture.npz"
OUT_ROOT = Path(__file__).resolve().parent

SELECTED_16_CH = [
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "C3",
    "Cz",
    "C4",
    "P7",
    "P3",
    "Pz",
    "P4",
    "P8",
    "Oz",
]


def _load_real_eegbci_slice() -> dict[str, object]:
    with np.load(EEGBCI_NPZ, allow_pickle=False) as z:
        all_ch = [str(c) for c in z["ch_names"]]
        idx = [all_ch.index(c) for c in SELECTED_16_CH]
        sfreq = float(z["sfreq"])
        erp_times_s = np.asarray(z["erp_times"], dtype=np.float64)
        # Grand average across 4 real EEGBCI subjects (npz stores Volts -> convert to microvolts)
        ev_left_uv = np.asarray(z["ev_left"], dtype=np.float64).mean(axis=0)[idx, :] * 1e6
        ms_templates = np.asarray(z["ms_templates"], dtype=np.float64)[:, idx]
        tfr_ch = [str(c) for c in z["tfr_ch_names"]]
        tfr_freqs = np.asarray(z["tfr_freqs"], dtype=np.float64)
        tfr_times_s = np.asarray(z["tfr_times"], dtype=np.float64)
        tfr_left_db = np.asarray(z["tfr_left_db"], dtype=np.float64).mean(axis=0)

    montage_name = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"
    info = mne.create_info(SELECTED_16_CH, sfreq, "eeg")
    info.set_montage(montage_name)
    pos_m = np.array([ch["loc"][:3] for ch in info["chs"]], dtype=np.float64)
    pos_mm = pos_m * 1000.0
    return {
        "ch_names": SELECTED_16_CH,
        "sfreq": sfreq,
        "erp_times_s": erp_times_s,
        "ev_left_uv": ev_left_uv,
        "ms_templates": ms_templates,
        "pos_m": pos_m,
        "pos_mm": pos_mm,
        "tfr_ch": tfr_ch,
        "tfr_freqs": tfr_freqs,
        "tfr_times_s": tfr_times_s,
        "tfr_left_db": tfr_left_db,
    }


def _build_cartool(data: dict[str, object]) -> None:
    d = OUT_ROOT / "cartool"
    d.mkdir(parents=True, exist_ok=True)
    ch_names: list[str] = data["ch_names"]  # type: ignore[assignment]
    ev_uv: np.ndarray = data["ev_left_uv"]  # type: ignore[assignment]
    templates: np.ndarray = data["ms_templates"]  # type: ignore[assignment]
    pos_mm: np.ndarray = data["pos_mm"]  # type: ignore[assignment]
    sfreq: float = data["sfreq"]  # type: ignore[assignment]

    # 1. Cartool .xyz (mm head coordinates)
    radius_mm = float(np.linalg.norm(pos_mm, axis=1).max())
    xyz_lines = [f"{len(ch_names)} {radius_mm:.4f}"]
    for name, (x, y, z) in zip(ch_names, pos_mm):
        xyz_lines.append(f"{x:.4f} {y:.4f} {z:.4f} {name}")
    (d / "eegbci_16ch.xyz").write_text("\n".join(xyz_lines) + "\n", encoding="utf8")

    # 2. Cartool .ep (plain ASCII time x chan)
    ev_tc = ev_uv.T
    (d / "eegbci_erp.ep").write_text(
        "\n".join(" ".join(f"{v:.6f}" for v in row) for row in ev_tc) + "\n",
        encoding="utf8",
    )

    # 3. Cartool .eph (headered ASCII waveforms: n_ch n_tf sfreq)
    n_tf, n_ch = ev_tc.shape
    eph_lines = [f"{n_ch} {n_tf} {sfreq:g}"]
    eph_lines.extend(" ".join(f"{v:.6f}" for v in row) for row in ev_tc)
    (d / "eegbci_erp.eph").write_text("\n".join(eph_lines) + "\n", encoding="utf8")

    # 4. Cartool .eph templates (sfreq == 0 -> microstate templates)
    tpl_lines = [f"{templates.shape[1]} {templates.shape[0]} 0"]
    tpl_lines.extend(" ".join(f"{v:.6f}" for v in row) for row in templates)
    (d / "eegbci_templates.eph").write_text("\n".join(tpl_lines) + "\n", encoding="utf8")

    # 5. Cartool .sef (binary SE01 Simple EEG Format)
    hdr = struct.pack("<4siiif7h", b"SE01", n_ch, 0, n_tf, float(sfreq), 2026, 12, 16, 0, 0, 0, 0)
    names_raw = b"".join(name.encode("ascii")[:8].ljust(8, b"\x00") for name in ch_names)
    body = ev_tc.astype("<f4").tobytes()
    (d / "eegbci_erp.sef").write_bytes(hdr + names_raw + body)


def _build_fieldtrip(data: dict[str, object]) -> None:
    d = OUT_ROOT / "fieldtrip"
    d.mkdir(parents=True, exist_ok=True)
    ch_names: list[str] = data["ch_names"]  # type: ignore[assignment]
    ev_uv: np.ndarray = data["ev_left_uv"]  # type: ignore[assignment]
    times_s: np.ndarray = data["erp_times_s"]  # type: ignore[assignment]
    pos_mm: np.ndarray = data["pos_mm"]  # type: ignore[assignment]
    sfreq: float = data["sfreq"]  # type: ignore[assignment]

    label_cell = np.empty((len(ch_names), 1), dtype=object)
    for i, name in enumerate(ch_names):
        label_cell[i, 0] = name

    # 1. FieldTrip v5 timelock struct (ft_timelockanalysis) with embedded elec
    elec_struct = {
        "label": label_cell,
        "chanpos": pos_mm,
        "elecpos": pos_mm,
        "unit": "mm",
    }
    tl_v5 = {
        "avg": ev_uv,
        "time": times_s.reshape(1, -1),
        "label": label_cell,
        "fsample": float(sfreq),
        "dimord": "chan_time",
        "elec": elec_struct,
    }
    savemat(d / "eegbci_timelock_v5.mat", {"timelock": tl_v5}, do_compression=True)

    # 2. FieldTrip v7.3 HDF5 timelock struct via h5py (column-major reversed axes + #refs# char labels)
    v73_path = d / "eegbci_timelock_v73.mat"
    with h5py.File(v73_path, "w") as fh:
        refs = fh.create_group("#refs#")
        tl = fh.create_group("timelock")
        tl.create_dataset("avg", data=ev_uv.T)
        tl.create_dataset("time", data=times_s.reshape(-1, 1))
        tl.create_dataset("fsample", data=np.array([[sfreq]], dtype=np.float64))

        dim_codes = np.array([ord(c) for c in "chan_time"], dtype=np.uint16).reshape(-1, 1)
        ds_dim = tl.create_dataset("dimord", data=dim_codes)
        ds_dim.attrs["MATLAB_class"] = b"char"

        ref_arr = np.empty((1, len(ch_names)), dtype=h5py.ref_dtype)
        for idx, name in enumerate(ch_names):
            codes = np.array([ord(c) for c in name], dtype=np.uint16).reshape(-1, 1)
            ds_lbl = refs.create_dataset(f"ch_{idx}", data=codes)
            ds_lbl.attrs["MATLAB_class"] = b"char"
            ref_arr[0, idx] = ds_lbl.ref
        tl.create_dataset("label", data=ref_arr, dtype=h5py.ref_dtype)

        elec = tl.create_group("elec")
        elec.create_dataset("chanpos", data=pos_mm.T)
        elec.create_dataset("elecpos", data=pos_mm.T)
        unit_codes = np.array([ord(c) for c in "mm"], dtype=np.uint16).reshape(-1, 1)
        ds_u = elec.create_dataset("unit", data=unit_codes)
        ds_u.attrs["MATLAB_class"] = b"char"
        elec.create_dataset("label", data=ref_arr, dtype=h5py.ref_dtype)

    # 3. FieldTrip v5 freq struct (ft_freqanalysis)
    tfr_ch: list[str] = data["tfr_ch"]  # type: ignore[assignment]
    tfr_label = np.empty((len(tfr_ch), 1), dtype=object)
    for i, name in enumerate(tfr_ch):
        tfr_label[i, 0] = name
    freq_v5 = {
        "powspctrm": data["tfr_left_db"],
        "freq": np.asarray(data["tfr_freqs"], dtype=np.float64).reshape(1, -1),
        "time": np.asarray(data["tfr_times_s"], dtype=np.float64).reshape(1, -1),
        "label": tfr_label,
        "dimord": "chan_freq_time",
    }
    savemat(d / "eegbci_freq_v5.mat", {"freq": freq_v5}, do_compression=True)


def _build_besa(data: dict[str, object]) -> None:
    d = OUT_ROOT / "besa"
    d.mkdir(parents=True, exist_ok=True)
    ch_names: list[str] = data["ch_names"]  # type: ignore[assignment]
    ev_uv: np.ndarray = data["ev_left_uv"]  # type: ignore[assignment]
    times_s: np.ndarray = data["erp_times_s"]  # type: ignore[assignment]
    pos_mm: np.ndarray = data["pos_mm"]  # type: ignore[assignment]
    sfreq: float = data["sfreq"]  # type: ignore[assignment]

    n_ch, n_pts = ev_uv.shape
    tsb_ms = float(times_s[0] * 1000.0)
    di_ms = 1000.0 / sfreq

    # 1. BESA .elp (Cartesian head coordinates in mm)
    elp_lines = [f"EEG {name} {x:.4f} {y:.4f} {z:.4f}" for name, (x, y, z) in zip(ch_names, pos_mm)]
    (d / "eegbci_16ch.elp").write_text("\n".join(elp_lines) + "\n", encoding="utf8")

    # 2. BESA .avr (averaged waveforms: chan x time)
    avr_header = f"Npts= {n_pts}   TSB= {tsb_ms:.4f}   DI= {di_ms:.6f}   SB= 1.000   SC= 200.0   Nchan= {n_ch}"
    avr_lines = [avr_header, " ".join(ch_names)]
    avr_lines.extend(" ".join(f"{v:.6f}" for v in row) for row in ev_uv)
    (d / "eegbci_erp.avr").write_text("\n".join(avr_lines) + "\n", encoding="utf8")

    # 3. BESA .mul (multiplexed ASCII: time x chan)
    mul_header = (
        f"TimePoints={n_pts}  Channels={n_ch}  BeginSweep[ms]={tsb_ms:.4f}  "
        f"SamplingInterval[ms]={di_ms:.6f}  Bins/uV=1.000  SegmentName=EEGBCI_Left"
    )
    mul_lines = [mul_header, " ".join(ch_names)]
    mul_lines.extend(" ".join(f"{v:.6f}" for v in row) for row in ev_uv.T)
    (d / "eegbci_erp.mul").write_text("\n".join(mul_lines) + "\n", encoding="utf8")


def main() -> None:
    data = _load_real_eegbci_slice()
    _build_cartool(data)
    _build_fieldtrip(data)
    _build_besa(data)
    print(f"Built real-EEG golden ingestion fixtures under {OUT_ROOT}")


if __name__ == "__main__":
    main()
