"""Targeted regression tests for the 6 verified scientific and data-ingestion fixes.

1. Re-referencing bug: single-electrode reference (Cz) not treated as average ref + bad-channel exclusion.
2. TFR logratio (and mean/percent/zscore) guard on realistic 1e-13..1e-12 V^2 EEG power arrays.
3. Microstate backfitting NaN timepoint handling (masking to -1, finite GEV, no gap bleed).
4. Cartool binary (.sef) exact byte-size + coordinate channel name/order validation.
5. FieldTrip CTF/MEG 90-degree coordinate rotation, complex matrix rejection (v5 & v7.3),
   and BESA UTF-8 BOM first-electrode preservation.
6. Slide 15 (and Slide 14) microstate comparison K-mismatch handling without false 'Unassigned' mislabeling.
"""

from __future__ import annotations

import struct
from pathlib import Path

import h5py
import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest
from scipy.io import savemat

from brainplot import compute, microstate as bp_microstate
from brainplot._readers import besa, besa_run, cartool, fieldtrip
from brainplot._readers.validation import IngestionValidationError
from brainplot._render.microstate_comparison import (
    UNASSIGNED_COLOUR,
    render_microstate_approach_gfp,
    render_microstate_approach_share,
)

matplotlib.use("Agg")


# ---------------------------------------------------------------------------
# 1. Re-referencing: single-electrode ref + bad-channel exclusion
# ---------------------------------------------------------------------------


def test_ensure_average_ref_single_electrode_cz_not_skipped_and_excludes_bads() -> None:
    rng = np.random.default_rng(101)
    ch_names = ["Fp1", "Fp2", "F3", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "O2"] + [f"E{i}" for i in range(20)]
    n_ch = len(ch_names)
    assert n_ch == 32
    sfreq = 200.0
    n_t = 100
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types="eeg")

    # Realistic EEG signal (~10 uV = 1e-5 V)
    clean_v = rng.normal(loc=5e-6, scale=1e-5, size=(n_ch, n_t))
    ev = mne.EvokedArray(clean_v.copy(), info.copy(), tmin=-0.1)

    # Single-electrode Cz reference sets info['custom_ref_applied'] = 1 in MNE,
    # even though the channel mean is NOT zero!
    ev_cz, _ = mne.set_eeg_reference(ev.copy(), ref_channels=["Cz"], copy=True, verbose=False)
    assert bool(ev_cz.info["custom_ref_applied"]) is True
    assert not np.allclose(ev_cz.data.mean(axis=0), 0.0, atol=1e-9)

    ev_avg, prov1 = compute.ensure_average_ref(ev_cz, return_provenance=True)
    assert prov1["steps"][0]["status"] == "applied"
    assert np.allclose(ev_avg.data.mean(axis=0), 0.0, atol=1e-15)

    # Second call on genuinely average-referenced Evoked is skipped
    ev_avg2, prov2 = compute.ensure_average_ref(ev_avg, return_provenance=True)
    assert prov2["steps"][0]["status"] == "skipped_already_applied"
    assert np.array_equal(ev_avg2.data, ev_avg.data)

    # Same check for mne.EpochsArray with single-electrode Cz ref
    ep = mne.EpochsArray(rng.normal(loc=5e-6, scale=1e-5, size=(4, n_ch, n_t)), info.copy(), tmin=-0.1, verbose=False)
    ep_cz, _ = mne.set_eeg_reference(ep.copy(), ref_channels=["Cz"], copy=True, verbose=False)
    assert bool(ep_cz.info["custom_ref_applied"]) is True
    ep_avg, ep_prov1 = compute.ensure_average_ref(ep_cz, return_provenance=True)
    assert ep_prov1["steps"][0]["status"] == "applied"
    assert np.allclose(ep_avg.get_data().mean(axis=1), 0.0, atol=1e-15)

    # Bad-channel contamination test: 1 bad channel at +80,000 uV (+0.08 V) out of 32 channels
    # would leak +2,500 uV (+2.5e-3 V) into every good channel if included in the mean!
    bad_v = clean_v.copy()
    bad_idx = ch_names.index("Fp1")
    bad_v[bad_idx, :] = 0.08  # +80,000 uV
    info_bad = info.copy()
    info_bad["bads"] = ["Fp1"]
    ev_bad = mne.EvokedArray(bad_v, info_bad, tmin=-0.1)

    ev_ref, prov_bad = compute.ensure_average_ref(ev_bad, return_provenance=True)
    assert prov_bad["steps"][0]["status"] == "applied"
    assert prov_bad["steps"][0]["params"]["excluded_bads"] == ["Fp1"]

    good_idx = [i for i in range(n_ch) if i != bad_idx]
    expected_good = clean_v[good_idx] - clean_v[good_idx].mean(axis=0, keepdims=True)
    assert np.allclose(ev_ref.data[good_idx], expected_good, atol=1e-15)
    # Zero +2,500 uV leakage into good channels
    assert float(np.max(np.abs(ev_ref.data[good_idx]))) < 1e-4
    # Bad channel itself left untouched
    assert np.allclose(ev_ref.data[bad_idx], 0.08)

    # All EEG channels marked bad raises explicit ValueError
    info_all_bad = info.copy()
    info_all_bad["bads"] = list(ch_names)
    with pytest.raises(ValueError, match="all EEG channels are marked"):
        compute.ensure_average_ref(mne.EvokedArray(clean_v, info_all_bad, tmin=-0.1))


# ---------------------------------------------------------------------------
# 2. TFR logratio guard on realistic 1e-13..1e-12 V^2 EEG power arrays
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["logratio", "mean", "percent", "zscore"])
def test_apply_tfr_baseline_realistic_eeg_v2_power_scale(mode: str) -> None:
    times = np.linspace(-0.2, 0.6, 81)
    n_freqs = 10
    rng = np.random.default_rng(202)
    # Realistic EEG power in V^2: ~2e-13 V^2 baseline, ~6e-13 V^2 post-stimulus (3x increase)
    power = np.full((n_freqs, times.size), 2.0e-13, dtype=np.float64)
    power[:, times > 0.0] = 6.0e-13
    power = power * (1.0 + 0.05 * rng.normal(size=power.shape))
    power = np.abs(power)
    assert 1e-13 <= float(power.mean()) <= 1e-12

    out, prov1 = compute.apply_tfr_baseline(power, times=times, baseline=(-0.2, 0.0), mode=mode, return_provenance=True)
    assert prov1["steps"][0]["status"] == "applied", f"mode={mode} erroneously skipped 1e-13 V^2 EEG power!"
    assert np.all(np.isfinite(out))

    post_mask = times > 0.0
    if mode == "logratio":
        # log10(6e-13 / 2e-13) = log10(3) ~= 0.4771
        assert np.isclose(float(np.mean(out[:, post_mask])), np.log10(3.0), atol=0.05)
        assert np.isclose(float(np.mean(out[:, times <= 0.0])), 0.0, atol=0.02)
    elif mode == "mean":
        assert np.isclose(float(np.mean(out[:, post_mask])), 4.0e-13, rtol=0.1)
    elif mode == "percent":
        assert np.isclose(float(np.mean(out[:, post_mask])), 2.0, atol=0.15)

    # Pass 2 on already-baselined output must still trigger double-processing guard
    out2, prov2 = compute.apply_tfr_baseline(out, times=times, baseline=(-0.2, 0.0), mode=mode, return_provenance=True)
    assert prov2["steps"][0]["status"] == "skipped_already_applied"
    assert np.array_equal(out2, out)


def test_apply_tfr_baseline_logratio_force_no_overflow_on_nonpositive_baseline() -> None:
    times = np.linspace(-0.2, 0.4, 61)
    # Baseline mean <= 0 with post-stimulus values > 4.0 would overflow float64 division (arr / eps -> inf)
    arr = np.full((3, times.size), 10.0, dtype=np.float64)
    arr[:, times <= 0.0] = -1.0
    out, prov = compute.apply_tfr_baseline(
        arr, times=times, baseline=(-0.2, 0.0), mode="logratio", force=True, return_provenance=True
    )
    assert prov["steps"][0]["status"] == "applied"
    assert np.all(np.isfinite(out))
    eps = float(np.finfo(float).tiny)
    expected_post = np.log10(10.0) - np.log10(eps)
    assert np.allclose(out[:, times > 0.0], expected_post, rtol=1e-12)


# ---------------------------------------------------------------------------
# 3. Microstate backfitting NaN handling
# ---------------------------------------------------------------------------


def test_backfit_microstates_nan_timepoints_masked_and_finite_gev() -> None:
    rng = np.random.default_rng(303)
    n_ch, n_t, k = 16, 200, 4
    sfreq = 200.0
    # 4 orthogonal zero-mean unit templates
    raw_t = rng.normal(size=(k, n_ch))
    raw_t -= raw_t.mean(axis=1, keepdims=True)
    q, _ = np.linalg.qr(raw_t.T)
    templates = q[:, :k].T
    templates -= templates.mean(axis=1, keepdims=True)

    # Construct clean EEG with 4 distinct 50-sample blocks (states 0, 1, 2, 3)
    true_states = np.repeat(np.arange(k), 50)
    eeg = np.empty((n_ch, n_t), dtype=float)
    for t in range(n_t):
        eeg[:, t] = 10.0 * templates[true_states[t]] + 0.1 * rng.normal(size=n_ch)

    # Inject NaNs: single-channel NaN at t=25..29 and all-channel NaN at t=110..119
    eeg_nan = eeg.copy()
    eeg_nan[3, 25:30] = np.nan
    eeg_nan[:, 110:120] = np.nan
    nan_mask = ~np.all(np.isfinite(eeg_nan), axis=0)
    assert int(np.sum(nan_mask)) == 15

    res = compute.backfit_microstates(eeg_nan, templates, sfreq=sfreq, min_ms=20.0, smooth_window=3, smooth_lambda=5.0)
    labels = res["labels"]
    # Invalid timepoints must be strictly -1 (never silently assigned to state 0!)
    assert np.all(labels[nan_mask] == -1)
    # Valid timepoints must all be valid states in 0..k-1
    assert np.all((labels[~nan_mask] >= 0) & (labels[~nan_mask] < k))
    assert np.mean(labels[~nan_mask] == true_states[~nan_mask]) > 0.95

    # GFP & correlations are NaN at NaN timepoints, finite elsewhere
    assert np.all(np.isnan(res["gfp"][nan_mask]))
    assert np.all(np.isfinite(res["gfp"][~nan_mask]))
    assert np.all(np.isnan(res["correlations"][nan_mask]))
    assert np.all(np.isfinite(res["correlations"][~nan_mask]))

    # GEV must be finite and high (not collapsed to 0.0 by NaN sum!)
    assert np.isfinite(res["gev"]) and res["gev"] > 0.85
    assert np.all(np.isfinite(res["gev_per_state"]))
    assert np.isclose(float(np.sum(res["coverage"])), 1.0, atol=1e-12)
    assert np.all(np.isfinite(res["mean_duration_ms"]))
    assert np.all(np.isfinite(res["occurrence_per_s"]))
    assert any(s["step"] == "nan_masking" for s in res["provenance"]["steps"])

    # All-NaN input handled cleanly without crash
    all_nan = np.full((n_ch, 40), np.nan)
    res_all_nan = compute.backfit_microstates(all_nan, templates, sfreq=sfreq)
    assert np.all(res_all_nan["labels"] == -1)
    assert res_all_nan["gev"] == 0.0

    # Non-finite template raises ValueError
    bad_tpl = templates.copy()
    bad_tpl[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        compute.backfit_microstates(eeg, bad_tpl, sfreq=sfreq)


def test_nan_backfit_gfp_render_microstate_unassigned_and_share_row(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(304)
    info = _make_info_16()
    n_ch, n_t, k = len(info.ch_names), 120, 4
    sfreq = 100.0
    times_s = np.arange(n_t, dtype=float) / sfreq
    times_ms = times_s * 1000.0

    raw_t = rng.normal(size=(k, n_ch))
    raw_t -= raw_t.mean(axis=1, keepdims=True)
    q, _ = np.linalg.qr(raw_t.T)
    templates = q[:, :k].T
    templates -= templates.mean(axis=1, keepdims=True)

    true_states = np.repeat(np.arange(k), n_t // k)
    eeg = np.empty((n_ch, n_t), dtype=float)
    for t in range(n_t):
        eeg[:, t] = 8.0 * templates[true_states[t]] + 0.1 * rng.normal(size=n_ch)
    eeg_nan = eeg.copy()
    eeg_nan[:, 30:40] = np.nan

    bf = compute.backfit_microstates(eeg_nan, templates, sfreq=sfreq, min_ms=20.0, smooth_window=3, smooth_lambda=5.0)
    assert np.any(np.isnan(bf["gfp"]))
    assert np.any(bf["labels"] == -1)

    # 1. Feeding NaN GFP from backfit_microstates into render_microstate_approach_gfp must not crash
    payload_nan_gfp = {
        "title": "Slide 14 NaN GFP Regression",
        "info": info,
        "times_ms": times_ms,
        "approaches": [
            {
                "title": "With NaN Gap",
                "templates": templates,
                "gfp": bf["gfp"],
                "segmentation": bf["labels"],
                "gev": bf["gev"],
            },
            {
                "title": "All NaN GFP",
                "templates": templates,
                "gfp": np.full(n_t, np.nan),
                "segmentation": np.full(n_t, -1, dtype=int),
                "gev": 0.0,
            },
        ],
    }
    fig_gfp = render_microstate_approach_gfp(payload_nan_gfp, nrows=1, ncols=2)
    try:
        fig_gfp.canvas.draw()
        ax0 = next(ax for ax in fig_gfp.axes if getattr(ax, "_brainplot_panel_id", "") == "app_0_gfp")
        ymin, ymax = ax0.get_ylim()
        assert np.isfinite(ymin) and np.isfinite(ymax) and ymax > 0.0
        legend_labels = [t.get_text() for t in fig_gfp.legends[0].get_texts()]
        assert "Unassigned" in legend_labels
    finally:
        plt.close(fig_gfp)

    # 2. samples of no state are named in the caption, neither drawn nor called 'S0'
    monkeypatch.setattr(bp_microstate, "backfit", lambda *a, **kw: bf)
    disp = bp_microstate.plot(
        eeg,
        kind="gfp",
        times=times_s,
        unit="uV",
        templates=templates,
        sfreq=sfreq,
    )
    try:
        ax_ms = disp.ax
        _, artist_labels = ax_ms.get_legend_handles_labels()
        assert not {"Unassigned", "S0"} & set(artist_labels)
        assert "belong to no microstate" in disp.caption()
        ymin_ms, ymax_ms = ax_ms.get_ylim()
        assert np.isfinite(ymin_ms) and np.isfinite(ymax_ms) and ymax_ms > 0.0
    finally:
        plt.close(disp.fig)

    # 3. compare_microstate_approaches(..., mode="share") includes explicit unassigned share row
    #    without renormalizing valid states to 100%
    subj_eegs = np.stack([eeg.copy(), eeg_nan.copy(), eeg.copy(), eeg_nan.copy()], axis=0)
    comp = compute.compare_microstate_approaches(
        subj_eegs,
        approaches=[{"title": "Approach NaN", "templates": templates}],
        times_ms=times_ms,
        sfreq=sfreq,
        info=info,
        mode="share",
        min_ms=20.0,
    )
    app0 = comp["approaches"][0]
    share = app0["share"]
    # 2 of 4 subjects have NaN at t=30..39 -> unassigned share == 0.5, valid state shares sum to 0.5
    assert share.shape == (k + 1, n_t)
    assert np.allclose(share[-1, 30:40], 0.5, atol=1e-12)
    assert np.allclose(share[:k, 30:40].sum(axis=0), 0.5, atol=1e-12)
    assert np.allclose(share.sum(axis=0), 1.0, atol=1e-12)
    fig_sh = render_microstate_approach_share(comp, nrows=1, ncols=1)
    try:
        fig_sh.canvas.draw()
        legend_sh = [t.get_text() for t in fig_sh.legends[0].get_texts()]
        assert legend_sh[-1] == "Unassigned"
    finally:
        plt.close(fig_sh)


# ---------------------------------------------------------------------------
# 4. Cartool binary (.sef) exact size + coordinate name/order validation
# ---------------------------------------------------------------------------


def _write_sef(
    path: Path,
    ch_names: list[str],
    data_tc: np.ndarray,
    *,
    sfreq: float = 250.0,
    n_aux: int = 0,
    trailing_bytes: bytes = b"",
) -> Path:
    n_tf, n_ch = data_tc.shape
    header = struct.pack("<4siiif7h", b"SE01", n_ch, n_aux, n_tf, float(sfreq), 2026, 1, 1, 0, 0, 0, 0)
    names_raw = b"".join(name.encode("ascii")[:8].ljust(8, b"\x00") for name in ch_names)
    payload = np.asarray(data_tc, dtype="<f4").tobytes()
    path.write_bytes(header + names_raw + payload + trailing_bytes)
    return path


def _write_xyz(path: Path, ch_names: list[str], *, bom: bool = False) -> Path:
    lines = [f"{len(ch_names)} 95.0"]
    for i, name in enumerate(ch_names):
        ang = 2.0 * np.pi * i / max(len(ch_names), 1)
        lines.append(f"{50.0 * np.cos(ang):.3f} {50.0 * np.sin(ang):.3f} 75.000 {name}")
    text = "\n".join(lines) + "\n"
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8"))
    return path


def test_cartool_sef_binary_size_and_coord_name_order_validation(tmp_path: Path) -> None:
    ch_names = ["Fz", "Cz", "Pz", "Oz"]
    data_tc = np.arange(40, dtype=np.float32).reshape(10, 4)

    sef_ok = _write_sef(tmp_path / "ok.sef", ch_names, data_tc)
    xyz_ok = _write_xyz(tmp_path / "ok.xyz", ch_names, bom=True)
    bundle = cartool.read_sef(sef_ok, coords_path=xyz_ok)
    assert bundle.ch_names == ch_names
    assert bundle.montage is not None and bundle.montage.ch_names == ch_names

    # Trailing bytes -> binary size mismatch rejected
    sef_extra = _write_sef(tmp_path / "extra.sef", ch_names, data_tc, trailing_bytes=b"\x00\x00\x00\x00")
    with pytest.raises(IngestionValidationError, match="byte size mismatch"):
        cartool.read_sef(sef_extra, coords_path=xyz_ok)

    # Same channel count, wrong channel order -> rejected
    xyz_reordered = _write_xyz(tmp_path / "reordered.xyz", ["Oz", "Pz", "Cz", "Fz"])
    with pytest.raises(IngestionValidationError, match="channel order disagrees"):
        cartool.read_sef(sef_ok, coords_path=xyz_reordered)

    # Same channel count, wrong channel names -> rejected
    xyz_renamed = _write_xyz(tmp_path / "renamed.xyz", ["Fp1", "Fp2", "F3", "F4"])
    with pytest.raises(IngestionValidationError, match="channel name mismatch"):
        cartool.read_sef(sef_ok, coords_path=xyz_renamed)

    # n_aux > 0: montage matching the n_ch - n_aux EEG channels in exact order succeeds
    sef_aux = _write_sef(
        tmp_path / "aux.sef", [*ch_names, "EOG1"], np.arange(50, dtype=np.float32).reshape(10, 5), n_aux=1
    )
    bundle_aux = cartool.read_sef(sef_aux, coords_path=xyz_ok)
    assert bundle_aux.ch_names == [*ch_names, "EOG1"]
    assert bundle_aux.montage is not None and bundle_aux.montage.ch_names == ch_names

    # Unsupported coordinate extension rejected
    bad_ext = tmp_path / "bad.txt"
    bad_ext.write_text("dummy", encoding="utf-8")
    with pytest.raises(IngestionValidationError, match="unsupported Cartool companion coordinate extension"):
        cartool.read_sef(sef_ok, coords_path=bad_ext)


# ---------------------------------------------------------------------------
# 5. FieldTrip CTF/MEG 90° rotation + complex matrices + BESA UTF-8 BOM
# ---------------------------------------------------------------------------


def test_fieldtrip_ctf_meg_90_deg_rotation_and_complex_rejection(tmp_path: Path) -> None:
    # CTF/ALS convention: +X anterior (nose), +Y left (LPA), +Z superior (Cz)
    ctf_pos = np.array(
        [
            [0.10, 0.00, 0.00],  # Nasion (+X_als -> +Y_ras)
            [0.00, 0.08, 0.00],  # LPA    (+Y_als -> -X_ras)
            [0.00, -0.08, 0.00],  # RPA   (-Y_als -> +X_ras)
            [0.00, 0.00, 0.095],  # Cz    (+Z_als -> +Z_ras)
        ],
        dtype=np.float64,
    )
    expected_ras = np.array(
        [
            [0.00, 0.10, 0.00],
            [-0.08, 0.00, 0.00],
            [0.08, 0.00, 0.00],
            [0.00, 0.00, 0.095],
        ],
        dtype=np.float64,
    )
    elec_mat = tmp_path / "ctf_grad.mat"
    savemat(
        elec_mat,
        {
            "grad": {
                "label": np.array(["NAS", "LPA", "RPA", "CZ"], dtype=object),
                "chanpos": ctf_pos,
                "unit": "m",
                "coordsys": "ctf",
            }
        },
    )
    bundle = fieldtrip.read_fieldtrip(elec_mat)
    assert bundle.montage is not None
    assert bundle.montage.coord_frame == "head"
    assert np.allclose(bundle.montage.positions, expected_ras, atol=1e-12)
    assert any("rot_z_90" in t for t in bundle.provenance.transforms)

    # Complex MATLAB v5 timelock matrix must raise IngestionValidationError (never silently truncate to real!)
    complex_v5 = tmp_path / "complex_timelock.mat"
    savemat(
        complex_v5,
        {
            "tl": {
                "label": np.array(["Fz", "Cz"], dtype=object),
                "time": np.linspace(0.0, 0.1, 11),
                "avg": np.ones((2, 11), dtype=np.complex128) * (1.0 + 2.5j),
                "dimord": "chan_time",
            }
        },
    )
    with pytest.raises(IngestionValidationError, match="complex"):
        fieldtrip.read_fieldtrip(complex_v5)

    # Complex MATLAB v5 freq powspctrm must also raise IngestionValidationError
    complex_freq = tmp_path / "complex_freq.mat"
    savemat(
        complex_freq,
        {
            "freq": {
                "label": np.array(["Fz", "Cz"], dtype=object),
                "freq": np.array([8.0, 10.0, 12.0]),
                "time": np.linspace(0.0, 0.1, 5),
                "powspctrm": np.ones((2, 3, 5), dtype=np.complex128) * (2.0 - 1.0j),
                "dimord": "chan_freq_time",
            }
        },
    )
    with pytest.raises(IngestionValidationError, match="complex"):
        fieldtrip.read_fieldtrip(complex_freq)

    # Complex MATLAB v7.3 (HDF5 compound real/imag dtype) must raise IngestionValidationError
    complex_v73 = tmp_path / "complex_v73.mat"
    cplx_dtype = np.dtype([("real", "<f8"), ("imag", "<f8")])
    cplx_arr = np.zeros((11, 2), dtype=cplx_dtype)
    cplx_arr["real"] = 1.0
    cplx_arr["imag"] = 3.0
    with h5py.File(complex_v73, "w") as fh:
        grp = fh.create_group("tl")
        grp.create_dataset("avg", data=cplx_arr)
        grp.create_dataset("time", data=np.linspace(0.0, 0.1, 11))
        refs_grp = fh.create_group("#refs#")
        r0 = refs_grp.create_dataset("c0", data=np.array([ord(c) for c in "Fz"], dtype=np.uint16))
        r0.attrs["MATLAB_class"] = b"char"
        r1 = refs_grp.create_dataset("c1", data=np.array([ord(c) for c in "Cz"], dtype=np.uint16))
        r1.attrs["MATLAB_class"] = b"char"
        grp.create_dataset("label", data=np.array([r0.ref, r1.ref], dtype=h5py.ref_dtype))
        ds_dim = grp.create_dataset("dimord", data=np.array([ord(c) for c in "chan_time"], dtype=np.uint16))
        ds_dim.attrs["MATLAB_class"] = b"char"
    with pytest.raises(IngestionValidationError, match="complex"):
        fieldtrip.read_fieldtrip(complex_v73)


def test_besa_utf8_bom_preserves_first_electrode(tmp_path: Path) -> None:
    # Spherical .elp with UTF-8 BOM: previously '\ufeffEEG' failed `fields[0] in ("EEG", ...)` and dropped Fp1!
    elp_text = "EEG Fp1 -92.0 -72.0\nEEG Fp2 92.0 72.0\nEEG Cz 0.0 0.0\n"
    elp_path = tmp_path / "channels_bom.elp"
    elp_path.write_bytes(b"\xef\xbb\xbf" + elp_text.encode("utf-8"))

    montage, _ = besa.read_elp(elp_path)
    assert montage.ch_names == ["Fp1", "Fp2", "Cz"]

    elp_dict = besa_run.read_elp(elp_path)
    assert list(elp_dict.keys()) == ["Fp1", "Fp2", "Cz"]

    # BOM-prefixed .avr paired with BOM-prefixed .elp
    avr_text = (
        "Npts= 4  TSB= -100.0  DI= 50.0  SB= 1.0  SC= 200.0  Nchan= 3\n"
        "Fp1 Fp2 Cz\n"
        "1.0 2.0 3.0 4.0\n"
        "5.0 6.0 7.0 8.0\n"
        "9.0 10.0 11.0 12.0\n"
    )
    avr_path = tmp_path / "erp_bom.avr"
    avr_path.write_bytes(b"\xef\xbb\xbf" + avr_text.encode("utf-8"))
    b_avr = besa.read_avr(avr_path, coords_path=elp_path)
    assert b_avr.ch_names == ["Fp1", "Fp2", "Cz"]
    assert b_avr.data.shape == (3, 4)

    # BOM-prefixed .mul paired with BOM-prefixed .elp
    mul_text = (
        "TimePoints= 3  Channels= 3  BeginSweep[ms]= 0.0  SamplingInterval[ms]= 10.0  Bins/uV= 1.0\n"
        "Fp1 Fp2 Cz\n"
        "1.0 2.0 3.0\n"
        "4.0 5.0 6.0\n"
        "7.0 8.0 9.0\n"
    )
    mul_path = tmp_path / "erp_bom.mul"
    mul_path.write_bytes(b"\xef\xbb\xbf" + mul_text.encode("utf-8"))
    b_mul = besa.read_mul(mul_path, coords_path=elp_path)
    assert b_mul.ch_names == ["Fp1", "Fp2", "Cz"]
    assert b_mul.data.shape == (3, 3)


# ---------------------------------------------------------------------------
# 6. Slide 15 (and Slide 14) microstate comparison K mismatch
# ---------------------------------------------------------------------------


def _make_info_16() -> mne.Info:
    ch_names = ["Fp1", "Fp2", "F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "Oz", "O2", "T7", "T8"]
    info = mne.create_info(ch_names, sfreq=100.0, ch_types="eeg")
    info.set_montage(
        mne.channels.make_standard_montage(
            "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"
        ),
        on_missing="ignore",
    )
    return info


def test_slide15_and_slide14_k_mismatch_no_false_unassigned() -> None:
    rng = np.random.default_rng(606)
    info = _make_info_16()
    n_ch = len(info.ch_names)
    times_ms = np.linspace(0.0, 500.0, 51)
    n_subj = 6

    tpl_k4 = rng.normal(size=(4, n_ch))
    tpl_k5 = rng.normal(size=(5, n_ch))

    seq_k4 = rng.integers(0, 4, size=(n_subj, times_ms.size))
    seq_k5 = rng.integers(0, 5, size=(n_subj, times_ms.size))

    share_k4 = np.vstack([np.mean(seq_k4 == i, axis=0) for i in range(4)])
    share_k5 = np.vstack([np.mean(seq_k5 == i, axis=0) for i in range(5)])

    payload_s15 = {
        "title": "Slide 15 K-Mismatch Regression (K=4 vs K=5)",
        "info": info,
        "times_ms": times_ms,
        "approaches": [
            {"title": "Approach A (K=4)", "templates": tpl_k4, "subject_sequences": seq_k4, "share": share_k4},
            {"title": "Approach B (K=5)", "templates": tpl_k5, "subject_sequences": seq_k5, "share": share_k5},
        ],
    }

    fig = render_microstate_approach_share(payload_s15, nrows=1, ncols=2)
    try:
        legend_labels = [t.get_text() for t in fig.legends[0].get_texts()]
        assert legend_labels == ["S1", "S2", "S3", "S4", "S5"]
        assert "Unassigned" not in legend_labels
        assert fig._brainplot_plugin_meta["n_states"] == 5

        # Verify Approach B's 5th stacked share polygon is NOT colored UNASSIGNED_COLOUR
        unassigned_rgba = mcolors.to_rgba(UNASSIGNED_COLOUR)
        ax_sh_b = next(ax for ax in fig.axes if getattr(ax, "_brainplot_panel_id", "") == "app_1_share")
        face_colors = [tuple(col.get_facecolor()[0]) for col in ax_sh_b.collections]
        assert len(face_colors) == 5
        assert not any(np.allclose(fc, unassigned_rgba, atol=1e-3) for fc in face_colors)
    finally:
        plt.close(fig)

    # True unassigned case: Approach A (K=4) has explicit unassigned (-1) + 5th unassigned share row,
    # alongside Approach B (K=5) with 5 valid states and NO unassigned.
    seq_k4_un = seq_k4.copy()
    seq_k4_un[:, :5] = -1
    share_k4_un = np.vstack([*[np.mean(seq_k4_un == i, axis=0) for i in range(4)], np.mean(seq_k4_un < 0, axis=0)])
    payload_true_un = {
        "title": "Slide 15 True Unassigned + K=5",
        "info": info,
        "times_ms": times_ms,
        "approaches": [
            {
                "title": "Approach A (K=4 + Unassigned)",
                "templates": tpl_k4,
                "subject_sequences": seq_k4_un,
                "share": share_k4_un,
            },
            {"title": "Approach B (K=5)", "templates": tpl_k5, "subject_sequences": seq_k5, "share": share_k5},
        ],
    }
    fig_un = render_microstate_approach_share(payload_true_un, nrows=1, ncols=2)
    try:
        legend_labels_un = [t.get_text() for t in fig_un.legends[0].get_texts()]
        assert legend_labels_un == ["S1", "S2", "S3", "S4", "S5", "Unassigned"]
        unassigned_rgba = mcolors.to_rgba(UNASSIGNED_COLOUR)
        ax_sh_a = next(ax for ax in fig_un.axes if getattr(ax, "_brainplot_panel_id", "") == "app_0_share")
        ax_sh_b = next(ax for ax in fig_un.axes if getattr(ax, "_brainplot_panel_id", "") == "app_1_share")
        fc_a = [tuple(col.get_facecolor()[0]) for col in ax_sh_a.collections]
        fc_b = [tuple(col.get_facecolor()[0]) for col in ax_sh_b.collections]
        # Approach A's 5th band is Unassigned (gray); Approach B's 5th band is valid S5 (not gray)
        assert np.allclose(fc_a[-1], unassigned_rgba, atol=1e-3)
        assert not any(np.allclose(fc, unassigned_rgba, atol=1e-3) for fc in fc_b)
    finally:
        plt.close(fig_un)

    # Slide 14 GFP comparison with K=4 and K=5 approaches renders cleanly without IndexError
    payload_s14 = {
        "title": "Slide 14 K-Mismatch Regression",
        "info": info,
        "times_ms": times_ms,
        "approaches": [
            {
                "title": "Approach A (K=4)",
                "templates": tpl_k4,
                "gfp": np.abs(rng.normal(2.0, 0.3, size=times_ms.size)),
                "segmentation": seq_k4[0],
                "gev": 0.72,
            },
            {
                "title": "Approach B (K=5)",
                "templates": tpl_k5,
                "gfp": np.abs(rng.normal(2.0, 0.3, size=times_ms.size)),
                "segmentation": seq_k5[0],
                "gev": 0.78,
            },
        ],
    }
    fig_s14 = render_microstate_approach_gfp(payload_s14, nrows=1, ncols=2)
    try:
        legend_s14 = [t.get_text() for t in fig_s14.legends[0].get_texts()]
        assert legend_s14 == ["S1", "S2", "S3", "S4", "S5"]
        assert "Unassigned" not in legend_s14
    finally:
        plt.close(fig_s14)

    # Reverse order (K=5 first, K=4 second) for both Slide 15 and Slide 14
    payload_s15_rev = {
        "title": "Slide 15 K-Mismatch Reverse (K=5 vs K=4)",
        "info": info,
        "times_ms": times_ms,
        "approaches": [
            {"title": "Approach B (K=5)", "templates": tpl_k5, "subject_sequences": seq_k5, "share": share_k5},
            {"title": "Approach A (K=4)", "templates": tpl_k4, "subject_sequences": seq_k4, "share": share_k4},
        ],
    }
    fig_s15_rev = render_microstate_approach_share(payload_s15_rev, nrows=1, ncols=2)
    try:
        legend_rev = [t.get_text() for t in fig_s15_rev.legends[0].get_texts()]
        assert legend_rev == ["S1", "S2", "S3", "S4", "S5"]
        assert "Unassigned" not in legend_rev
        assert fig_s15_rev._brainplot_plugin_meta["n_states"] == 5
        unassigned_rgba = mcolors.to_rgba(UNASSIGNED_COLOUR)
        ax_sh_0 = next(ax for ax in fig_s15_rev.axes if getattr(ax, "_brainplot_panel_id", "") == "app_0_share")
        ax_sh_1 = next(ax for ax in fig_s15_rev.axes if getattr(ax, "_brainplot_panel_id", "") == "app_1_share")
        assert len(ax_sh_0.collections) == 5
        assert len(ax_sh_1.collections) == 4
        assert not any(
            np.allclose(tuple(col.get_facecolor()[0]), unassigned_rgba, atol=1e-3)
            for col in (*ax_sh_0.collections, *ax_sh_1.collections)
        )
    finally:
        plt.close(fig_s15_rev)

    payload_s14_rev = {
        "title": "Slide 14 K-Mismatch Reverse (K=5 vs K=4)",
        "info": info,
        "times_ms": times_ms,
        "approaches": list(reversed(payload_s14["approaches"])),
    }
    fig_s14_rev = render_microstate_approach_gfp(payload_s14_rev, nrows=1, ncols=2)
    try:
        legend_s14_rev = [t.get_text() for t in fig_s14_rev.legends[0].get_texts()]
        assert legend_s14_rev == ["S1", "S2", "S3", "S4", "S5"]
        assert "Unassigned" not in legend_s14_rev
    finally:
        plt.close(fig_s14_rev)
