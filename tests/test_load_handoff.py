"""Tests for Card B: bp.load fidelity, ERPLAB bin grouping, partial montage/EOG types, and figure hand-off."""

from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest
import scipy.io as sio

import brainplot as bp
from brainplot._readers.validation import IngestionValidationError


def _make_info(ch_names: list[str] | None = None, sfreq: float = 256.0) -> mne.Info:
    names = ch_names or ["Fz", "Cz", "Pz", "PO7", "PO8", "O1", "O2"]
    info = mne.create_info(ch_names=names, sfreq=sfreq, ch_types="eeg")
    ch_pos = {
        ch: np.array(
            [
                (0.05 + 0.02 * (i % 2)) * np.cos(i * 1.1),
                (0.05 + 0.02 * ((i + 1) % 2)) * np.sin(i * 1.1),
                0.03 + 0.015 * (i % 3),
            ],
            dtype=np.float64,
        )
        for i, ch in enumerate(names)
    }
    montage = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head")
    info.set_montage(montage, on_missing="ignore")
    return info


def _write_synthetic_erplab_set(
    path: Path,
    *,
    with_bdf: bool = True,
    with_eog: bool = False,
    second: str = "Cars, Correct",
    lock_ms: float = 0.0,
    marked: tuple[int, ...] = (),
    templates: tuple[int, ...] = (),
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Write a minimal MATLAB v5 epoched EEGLAB .set with ERPLAB bins, optional bdf, and optional EOG without XYZ."""
    rng = np.random.default_rng(7)
    eeg_names = ["Fz", "Cz", "Pz", "O1", "O2"]
    ch_names = eeg_names + (["HEOG_left", "VEOG_lower"] if with_eog else [])
    nbchan, pnts, n_trials = len(ch_names), 64, 6
    sfreq = 256.0
    times_ms = (np.arange(pnts) - 16) * (1000.0 / sfreq)
    # data in EEGLAB layout: (nbchan, pnts, n_trials)
    data = rng.normal(0.0, 5.0, size=(nbchan, pnts, n_trials)).astype(np.float64)

    # 6 epochs: 2 in B1, 2 in B2, 1 in B1,2 (counts in both!), 1 in B2
    event_types = ["B1(11)", "B1(12)", "B2(21)", "B2(22)", "B1,2(31)", "B2(23)"]
    epoch_dtype = np.dtype([("eventtype", "O"), ("eventlatency", "O")])
    epochs_struct = np.empty(n_trials, dtype=epoch_dtype)
    for i, ev in enumerate(event_types):
        epochs_struct[i]["eventtype"] = np.array([ev, "201"], dtype=object)
        epochs_struct[i]["eventlatency"] = np.array([lock_ms, 120.0], dtype=np.float64)

    chan_dtype = np.dtype([("labels", "O"), ("type", "O"), ("X", "O"), ("Y", "O"), ("Z", "O")])
    chanlocs = np.empty(nbchan, dtype=chan_dtype)
    for i, ch in enumerate(ch_names):
        if ch in eeg_names:
            angle = i * 1.1
            r = 0.05 + 0.025 * (i % 2)
            x, y, z = float(r * np.cos(angle)), float(r * np.sin(angle)), 0.03 + 0.015 * (i % 3)
            chanlocs[i] = (ch, "EEG", x, y, z)
        else:
            chanlocs[i] = (ch, "", np.array([]), np.array([]), np.array([]))

    eeg_dict: dict[str, object] = {
        "setname": "synth_erplab",
        "nbchan": nbchan,
        "pnts": pnts,
        "trials": n_trials,
        "srate": sfreq,
        "times": times_ms,
        "xmin": float(times_ms[0] / 1000.0),
        "xmax": float(times_ms[-1] / 1000.0),
        "data": data,
        "chanlocs": chanlocs,
        "epoch": epochs_struct,
    }
    if templates:  # as MICROSTATELAB stores them: MSMaps(k) holds k maps, the others are empty
        solutions = np.empty(max(templates), dtype=[("Maps", "O"), ("ExpVar", "O")])
        for k in range(1, len(solutions) + 1):
            solutions[k - 1] = (rng.normal(size=(k, nbchan)) if k in templates else np.array([]), 0.5)
        eeg_dict["msinfo"] = {"MSMaps": solutions}
    if marked:
        eeg_dict["reject"] = {"rejmanual": np.isin(np.arange(n_trials), marked).astype(float)}
    if with_bdf:
        bdf_dtype = np.dtype([("namebin", "O"), ("description", "O")])
        bdf = np.empty(2, dtype=bdf_dtype)
        bdf[0] = ("BIN 1", "Faces, Correct ")
        bdf[1] = ("BIN 2", second)
        eeg_dict["EVENTLIST"] = {"nbin": 2, "bdf": bdf}

    sio.savemat(path, {"EEG": eeg_dict})
    return data, ch_names, times_ms


def _write_synthetic_epo_fif(path: Path) -> mne.EpochsArray:
    rng = np.random.default_rng(11)
    info = _make_info(["Fz", "Cz", "Pz", "PO8"])
    data = rng.normal(0.0, 4e-6, size=(8, 4, 64))
    events = np.column_stack([np.arange(8) * 100, np.zeros(8, dtype=int), [1, 1, 1, 1, 2, 2, 2, 2]])
    epochs = mne.EpochsArray(data, info, events=events, tmin=-0.05, event_id={"Face": 1, "Car": 2})
    epochs.save(path, overwrite=True, verbose="error")
    return epochs


def _write_synthetic_study(tmp_path: Path) -> tuple[Path, dict[str, np.ndarray]]:
    rng = np.random.default_rng(13)
    ch_names = ["Fz", "Cz", "Pz"]
    nbchan, pnts, n_trials = 3, 40, 4
    sfreq = 200.0
    times_ms = (np.arange(pnts) - 10) * (1000.0 / sfreq)
    chan_dtype = np.dtype([("labels", "O"), ("X", "O"), ("Y", "O"), ("Z", "O")])
    chanlocs = np.empty(nbchan, dtype=chan_dtype)
    for i, ch in enumerate(ch_names):
        chanlocs[i] = (ch, 0.05 * (i + 1), 0.02, 0.04)

    expected: dict[str, list[np.ndarray]] = {"faces": [], "cars": []}
    ds_dtype = np.dtype([("subject", "O"), ("condition", "O"), ("group", "O"), ("filename", "O")])
    ds_info = []
    for subj in ("S01", "S02"):
        for cond in ("faces", "cars"):
            arr = rng.normal(0.0, 3.0, size=(nbchan, pnts, n_trials))
            expected[cond].append(arr.mean(axis=2))
            fname = f"{subj}_{cond}.set"
            epoch_dtype = np.dtype([("eventtype", "O"), ("eventlatency", "O")])
            ep = np.empty(n_trials, dtype=epoch_dtype)
            for t_i in range(n_trials):
                ep[t_i]["eventtype"] = np.array([cond], dtype=object)
                ep[t_i]["eventlatency"] = np.array([0.0], dtype=np.float64)
            sio.savemat(
                tmp_path / fname,
                {
                    "EEG": {
                        "nbchan": nbchan,
                        "pnts": pnts,
                        "trials": n_trials,
                        "srate": sfreq,
                        "times": times_ms,
                        "data": arr,
                        "chanlocs": chanlocs,
                        "epoch": ep,
                    }
                },
            )
            ds_info.append((subj, cond, "", fname))
    ds_arr = np.empty(len(ds_info), dtype=ds_dtype)
    for i, row in enumerate(ds_info):
        ds_arr[i] = row
    study_path = tmp_path / "n170.study"
    sio.savemat(study_path, {"STUDY": {"name": "N170", "datasetinfo": ds_arr}})
    return study_path, {k: np.mean(v, axis=0) for k, v in expected.items()}


# ---------------------------------------------------------------------------
# 1. Conditions & ERPLAB bins
# ---------------------------------------------------------------------------


def test_erplab_set_groups_by_bin_with_bdf_names_and_shared_epochs(tmp_path: Path) -> None:
    p = tmp_path / "sub1_erplab.set"
    data, _, _ = _write_synthetic_erplab_set(p, with_bdf=True)
    with pytest.warns(UserWarning, match="Faces, Correct/Cars, Correct"):
        b = bp.load(p)
    assert len(b) == 6 and b.metadata.iloc[4].all()
    assert list(b.event_id) == ["Faces, Correct", "Cars, Correct", "Faces, Correct/Cars, Correct"]
    # Epochs 0, 1, 4 belong to B1; epochs 2, 3, 4, 5 belong to B2
    b1_mean = data[:, :, [0, 1, 4]].mean(axis=2)
    b2_mean = data[:, :, [2, 3, 4, 5]].mean(axis=2)
    assert np.max(np.abs(b["Faces, Correct"].average().data * 1e6 - b1_mean)) < 1e-9
    assert np.max(np.abs(b["Cars, Correct"].average().data * 1e6 - b2_mean)) < 1e-9


def test_erplab_set_without_bdf_falls_back_to_b_number(tmp_path: Path) -> None:
    p = tmp_path / "sub1_nobdf.set"
    _write_synthetic_erplab_set(p, with_bdf=False)
    b = bp.load(p)
    assert list(b.event_id) == ["B1", "B2", "B1/B2"]


def test_bins_with_the_same_name_stay_apart(tmp_path: Path) -> None:
    f = tmp_path / "same.set"
    _write_synthetic_erplab_set(f, second="Faces, Correct")
    assert list(bp.load(f).event_id)[:2] == ["Faces, Correct (B1)", "Faces, Correct (B2)"]


def test_epochs_whose_conditions_cannot_be_read_say_so(tmp_path: Path) -> None:
    f = tmp_path / "late.set"
    _write_synthetic_erplab_set(f, lock_ms=50.0)
    with pytest.warns(UserWarning, match="without its conditions.*latency 0"):
        assert len(bp.load(f)) == 6


def test_epochs_marked_for_rejection_are_left_out_and_counted(tmp_path: Path, capsys) -> None:
    f = tmp_path / "sub-01.set"
    data, _, _ = _write_synthetic_erplab_set(f, marked=(0, 3))  # one of bin 1, one of bin 2
    b = bp.load(f)
    assert len(b) == 4
    assert np.allclose(b["Faces, Correct"].average().data * 1e6, data[:, :, [1, 4]].mean(axis=2))
    assert len(b["Faces, Correct"]) == 2 and "2 of 6 epochs are marked" in capsys.readouterr().out
    everything = bp.load(f, keep_marked=True)
    assert np.allclose(everything["Faces, Correct"].average().data * 1e6, data[:, :, [0, 1, 4]].mean(axis=2))
    for keep, epochs in ((False, [1, 4]), (True, [0, 1, 4])):
        table = bp.read_evokeds(tmp_path, keep_marked=keep)
        face = table.query("condition == 'Faces, Correct'")["evoked"].iloc[0]
        assert np.allclose(face.data * 1e6, data[:, :, epochs].mean(axis=2))
        assert ("2 of 6 epochs are marked" in capsys.readouterr().out) is not keep


def test_epo_fif_populates_conditions_per_event_id(tmp_path: Path) -> None:
    p = tmp_path / "n170-epo.fif"
    _write_synthetic_epo_fif(p)
    reloaded = mne.read_epochs(p, verbose="error")
    b = bp.load(p)
    assert set(b.event_id) == {"Face", "Car"}
    for name in ("Face", "Car"):
        expected = reloaded[name].average(picks="all").data * 1e6
        assert np.max(np.abs(b[name].average(picks="all").data * 1e6 - expected)) < 1e-9


def test_study_conditions_are_conditions_not_subjects(tmp_path: Path) -> None:
    study_path, expected = _write_synthetic_study(tmp_path)
    b = bp.load(study_path)
    assert list(b.subject) == ["S01", "S01", "S02", "S02"]
    assert list(b.condition) == ["faces", "cars"] * 2
    table = bp.average(b)
    for cond, ref in expected.items():
        values = [e.data * 1e6 for e in table.loc[table.condition == cond, "evoked"]]
        assert len(values) == 2
        assert np.max(np.abs(np.mean(values, axis=0) - ref)) < 1e-9


# ---------------------------------------------------------------------------
# 2. Drawing conditions, bundle.pick(), dict refusal, read_evokeds
# ---------------------------------------------------------------------------


def test_multi_condition_bundle_draws_one_curve_per_condition(tmp_path: Path) -> None:
    p = tmp_path / "n170-epo.fif"
    _write_synthetic_epo_fif(p)
    b = bp.load(p)
    disp = bp.erp.waveform(b.average(by_event_type=True), picks="PO8")
    curves = [ln for ln in disp.fig.axes[0].lines if len(ln.get_xdata()) > 20]
    assert len(curves) == 2


def test_bundle_pick_selects_conditions_and_rejects_unknown(tmp_path: Path) -> None:
    p = tmp_path / "sub1_erplab.set"
    _write_synthetic_erplab_set(p, with_bdf=True)
    b = bp.load(p)
    assert len(b["Faces, Correct"]) == 3
    with pytest.raises(KeyError, match="Faces, Correct"):
        b["Nonexistent"]


def test_dict_of_multi_condition_bundles_is_refused(tmp_path: Path) -> None:
    p1 = tmp_path / "a-epo.fif"
    p2 = tmp_path / "b-epo.fif"
    _write_synthetic_epo_fif(p1)
    _write_synthetic_epo_fif(p2)
    b1, b2 = bp.load(p1), bp.load(p2)
    with pytest.raises(TypeError, match="epochs.average"):
        bp.erp.waveform({"A": b1, "B": b2}, picks="PO8")


def test_read_evokeds_groups_erplab_bins_and_names_condition_from_path(tmp_path: Path) -> None:
    d_erp = tmp_path / "erplab"
    d_erp.mkdir()
    _write_synthetic_erplab_set(d_erp / "S01.set", with_bdf=True)
    tbl = bp.read_evokeds(d_erp)
    assert set(tbl["condition"].unique()) == {"Faces, Correct", "Cars, Correct"}

    d_cond = tmp_path / "bycond"
    d_cond.mkdir()
    _write_synthetic_erplab_set(d_cond / "S01_faces.set", with_bdf=True)
    tbl2 = bp.read_evokeds(str(d_cond / "{subject}_{condition}.set"))
    assert list(tbl2["condition"].unique()) == ["faces"]
    assert len(tbl2) == 1


# ---------------------------------------------------------------------------
# 3. Channels: partial montage & EOG typing
# ---------------------------------------------------------------------------


def test_partial_montage_kept_and_eog_typed(tmp_path: Path) -> None:
    p = tmp_path / "with_eog.set"
    _write_synthetic_erplab_set(p, with_bdf=True, with_eog=True)
    b = bp.load(p)
    assert b.get_data().shape[1] == 7
    assert len(b.get_montage().ch_names) == 5
    ev = b.average(picks="all")
    b = b.average()
    assert len(ev.ch_names) == 7
    types = ev.get_channel_types()
    assert types[:5] == ["eeg"] * 5
    assert types[5:] == ["eog", "eog"]
    # butterfly / gfp / topomap / waveform_topomap run without picks/ch_type
    # because hand-off keeps EEG channels only unless picks= names another channel.
    bp.erp.gfp(b)
    bp.erp.butterfly(b)
    bp.microstate.gfp(b)
    bp.topo.topomap(b, times=0.0)
    bp.erp.waveform_topomap(b, picks="O1", windows=[(0.0, 0.05)])


# ---------------------------------------------------------------------------
# 4. Hand-off across figure families + wrong-type error
# ---------------------------------------------------------------------------


def test_handoff_all_artifact_types_and_data_kwarg(tmp_path: Path) -> None:
    rng = np.random.default_rng(21)
    times = np.linspace(-0.05, 0.2, 32)

    # TFR
    ep = _write_synthetic_epo_fif(tmp_path / "ep-epo.fif")
    tfr_path = tmp_path / "test-tfr.h5"
    tfr_freqs = np.array([16.0, 20.0, 28.0])
    tfr_obj = ep.compute_tfr("morlet", freqs=tfr_freqs, n_cycles=2.0, average=True, return_itc=False, verbose="error")
    tfr_obj.save(tfr_path, overwrite=True)
    b_tfr = bp.load(tfr_path)
    bp.tfr.tfr(b_tfr, combine="mean")
    bp.tfr.tfr(data=b_tfr, combine="mean")
    bp.tfr.tfr_topomap(b_tfr, timefreqs=[(0.05, 20.0)])

    # PSD
    psd_path = tmp_path / "test-psd.h5"
    spec = ep.compute_psd(fmin=2.0, fmax=30.0, verbose="error")
    spec.save(psd_path, overwrite=True)
    b_psd = bp.load(psd_path)
    bp.tfr.psd(b_psd)

    # Epochs -> erpimage & erpimage_waveform (pick one condition)
    b_ep = bp.load(tmp_path / "ep-epo.fif")
    b_face = b_ep["Face"]
    bp.erp.erpimage(b_face, picks="PO8")
    bp.erp.erpimage_waveform(b_face, picks="PO8")

    # Stats
    stat_path = tmp_path / "stat_v7.mat"
    sio.savemat(
        stat_path,
        {
            "stat": {
                "label": np.array(["Fz", "Cz", "Pz", "PO8"], dtype=object),
                "time": times,
                "stat": rng.normal(0.0, 2.0, size=(4, 32)),
                "mask": rng.random((4, 32)) > 0.8,
                "dimord": "chan_time",
            }
        },
    )
    b_stat = bp.load(stat_path)
    bp.stats.raster(b_stat)
    bp.stats.raster(data=b_stat)

    # Table
    csv_path = tmp_path / "amp.csv"
    pd.DataFrame(
        {
            "subject": ["S1", "S1", "S2", "S2"],
            "condition": ["Face", "Car", "Face", "Car"],
            "n170_uv": [-5.0, -2.0, -4.5, -1.5],
        }
    ).to_csv(csv_path, index=False)
    b_tab = bp.load(csv_path)
    bp.behavior.bar(b_tab, x="condition", y="n170_uv")
    bp.stats.scatter(b_tab, x="n170_uv", y="n170_uv")

    # Wrong type error: one-line message saying what the file holds and which figures fit
    with pytest.raises(TypeError, match="tfr"):
        bp.behavior.bar(b_tfr, x="a", y="b")


def test_list_and_dict_of_bundles_and_panel_handoff(tmp_path: Path) -> None:
    p1 = tmp_path / "s1-ave.fif"
    p2 = tmp_path / "s2-ave.fif"
    info = _make_info(["Fz", "Cz", "Pz", "PO8"])
    rng = np.random.default_rng(31)
    for p in (p1, p2):
        ev = mne.EvokedArray(rng.normal(0.0, 3e-6, size=(4, 50)), info, tmin=-0.05)
        ev.save(p, overwrite=True, verbose="error")
    b1, b2 = bp.load(p1)[0], bp.load(p2)[0]
    bp.erp.waveform({"Face": [b1, b2]}, picks="PO8", ci=0.95)
    bp.erp.waveform.panel(b1, picks="PO8")


# ---------------------------------------------------------------------------
# 5. Times in tables
# ---------------------------------------------------------------------------


def test_table_time_column_infers_seconds_for_mne_default(tmp_path: Path) -> None:
    p = tmp_path / "mne_default.csv"
    t_s = np.linspace(-0.2, 0.8, 256)
    pd.DataFrame({"time": t_s, "Fz": np.sin(t_s), "Pz": np.cos(t_s)}).to_csv(p, index=False)
    b = bp.load(p)
    assert np.allclose(b.times_ms, t_s * 1000.0)
    assert any("s->ms" in tr for tr in b.provenance.transforms)


def test_table_explicit_time_ms_and_time_unit_override(tmp_path: Path) -> None:
    p = tmp_path / "explicit_ms.csv"
    t_small = np.linspace(-0.2, 0.8, 256)
    pd.DataFrame({"time_ms": t_small, "Fz": np.sin(t_small)}).to_csv(p, index=False)
    b = bp.load(p)
    assert np.allclose(b.times_ms, t_small)
    b2 = bp.load(p, time_unit="s")
    assert np.allclose(b2.times_ms, t_small * 1000.0)


# ---------------------------------------------------------------------------
# 6. Generic tables with NaN / '.' and bp.plot(table) refusal
# ---------------------------------------------------------------------------


def test_generic_table_keeps_nan_and_dot_missing_values(tmp_path: Path) -> None:
    p = tmp_path / "eye_like.csv"
    p.write_text("trial,cond,amp,note\n1,A,1.5,ok\n2,B,.,miss\n3,A,,empty\n", encoding="utf-8")
    b = bp.load(p)
    df = b.aux["dataframe"]
    assert "cond" in df.columns and "note" in df.columns
    assert np.isnan(df["amp"].iloc[1])
    assert np.isnan(df["amp"].iloc[2])
    assert df["amp"].iloc[0] == pytest.approx(1.5)


def test_evoked_table_still_refuses_nan(tmp_path: Path) -> None:
    p = tmp_path / "bad_erp.csv"
    p.write_text("time_ms,Fz\n0,1.0\n4,NaN\n8,2.0\n", encoding="utf-8")
    with pytest.raises(IngestionValidationError, match="non-finite"):
        bp.load(p)


def test_plot_loaded_table_refuses_without_columns(tmp_path: Path) -> None:
    p = tmp_path / "amp.csv"
    pd.DataFrame({"condition": ["Face", "Car"], "n170_uv": [-5.0, -2.0]}).to_csv(p, index=False)
    b = bp.load(p)
    with pytest.raises(ValueError, match="bp\\.behavior\\.bar"):
        bp.plot(b)


# ---------------------------------------------------------------------------
# 7. FieldTrip raw epochs
# ---------------------------------------------------------------------------


def test_fieldtrip_raw_epochs_loads_and_refuses_unequal_lengths(tmp_path: Path) -> None:
    rng = np.random.default_rng(41)
    good = tmp_path / "ft_raw_ep.mat"
    trials = np.empty(3, dtype=object)
    times = np.empty(3, dtype=object)
    t = np.arange(40, dtype=np.float64) / 100.0 - 0.1
    for i in range(3):
        trials[i] = rng.normal(0.0, 2.0, size=(4, 40))
        times[i] = t
    sio.savemat(
        good,
        {
            "data": {
                "label": np.array(["Fz", "Cz", "Pz", "O1"], dtype=object),
                "trial": trials,
                "time": times,
                "fsample": 100.0,
            }
        },
    )
    b = bp.load(good)
    assert isinstance(b, mne.BaseEpochs)
    assert b.get_data().shape == (3, 4, 40)
    assert np.allclose(b.times, t)

    times[2] = t + 0.05
    data = {"label": np.array(["Fz", "Cz", "Pz", "O1"], dtype=object), "trial": trials, "time": times}
    sio.savemat(tmp_path / "ft_raw_shifted.mat", {"data": data})
    with pytest.raises(IngestionValidationError, match="different time axes"):
        bp.load(tmp_path / "ft_raw_shifted.mat")

    bad = tmp_path / "ft_raw_unequal.mat"
    trials_bad = np.empty(2, dtype=object)
    times_bad = np.empty(2, dtype=object)
    trials_bad[0] = rng.normal(0.0, 1.0, size=(4, 40))
    trials_bad[1] = rng.normal(0.0, 1.0, size=(4, 25))
    times_bad[0] = np.linspace(0.0, 0.39, 40)
    times_bad[1] = np.linspace(0.0, 0.24, 25)
    sio.savemat(
        bad,
        {
            "data": {
                "label": np.array(["Fz", "Cz", "Pz", "O1"], dtype=object),
                "trial": trials_bad,
                "time": times_bad,
                "fsample": 100.0,
            }
        },
    )
    with pytest.raises(IngestionValidationError, match="length"):
        bp.load(bad)


# ---------------------------------------------------------------------------
# 8. Docstring of bp.load
# ---------------------------------------------------------------------------


def test_load_docstring_covers_parameters_pick_and_examples() -> None:
    doc = bp.load.__doc__ or ""
    for needle in ("path", "software", "coords_path", "fdt_path", "level", "bp.average", ".set", "Examples"):
        assert needle in doc, f"Missing {needle!r} in bp.load.__doc__"


def test_epochs_pick_keeps_3d_trials_and_erpimage_refuses_multi_condition(tmp_path: Path) -> None:
    p = tmp_path / "erplab_pick.set"
    _write_synthetic_erplab_set(p, with_bdf=True)
    b = bp.load(p)
    # 6 epochs: B1 has [0, 1, 4] (3 trials), B2 has [2, 3, 4, 5] (4 trials)
    one = b["Faces, Correct"]
    assert one.get_data().shape == (3, 5, 64)
    bp.erp.erpimage(one, picks="O1")
    bp.erp.erpimage(b, picks="O1")


def test_bp_plot_respects_multi_condition_bundles(tmp_path: Path) -> None:
    p = tmp_path / "n170-epo.fif"
    _write_synthetic_epo_fif(p)
    b = bp.load(p)
    b = b.average(by_event_type=True)
    d_gfp = bp.plot(b, kind="gfp")
    assert len([ln for ln in d_gfp.fig.axes[0].lines if len(ln.get_xdata()) > 20]) == 2
    d_wf = bp.plot(b, picks="PO8")
    assert len([ln for ln in d_wf.fig.axes[0].lines if len(ln.get_xdata()) > 20]) == 2


def test_ica_topomap_accepts_bundle(tmp_path: Path) -> None:
    info = _make_info(["Fz", "Cz", "Pz", "PO8"])
    rng = np.random.default_rng(99)
    raw = mne.io.RawArray(rng.normal(0.0, 1e-5, size=(4, 1000)), info, verbose="error")
    ica = mne.preprocessing.ICA(n_components=3, random_state=0, verbose="error")
    ica.fit(raw, verbose="error")
    ica_path = tmp_path / "test-ica.fif"
    ica.save(ica_path, overwrite=True, verbose="error")
    b_ica = bp.load(ica_path)
    d = bp.ica.topomap(b_ica)
    assert d.fig is not None


def test_namespace_no_longer_exports_loaded_as_evoked() -> None:
    import brainplot._namespace as ns

    assert not hasattr(ns, "loaded_as_evoked")
    assert hasattr(ns, "loaded_for_figure")


def test_a_pick_by_number_counts_the_channels_of_the_file():
    from brainplot._handoff import _filter_eeg_if_needed

    info = mne.create_info(["VEOG", "Fz", "Pz"], 100.0, ["eog", "eeg", "eeg"])
    ev = mne.EvokedArray(np.zeros((3, 5)), info, verbose="error")
    assert _filter_eeg_if_needed(ev, {"picks": 1}).ch_names[1] == "Fz"
    assert _filter_eeg_if_needed(ev, {"picks": ["Fz"]}).ch_names == ["Fz", "Pz"]
    assert _filter_eeg_if_needed(ev, {}).ch_names == ["Fz", "Pz"]


def test_eye_channels_of_a_set_file_stay_out_of_the_gfp(tmp_path: Path) -> None:
    f = tmp_path / "sub-01.set"
    data, names, _ = _write_synthetic_erplab_set(f, with_eog=True)
    table = bp.read_evokeds(tmp_path)
    face = table.query("condition == 'Faces, Correct'")
    assert face["evoked"].iloc[0].get_channel_types() == ["eeg"] * 5  # MNE leaves eye channels out of an average
    drawn = bp.erp.gfp(face).parts["line"][0].get_ydata()
    assert np.allclose(drawn, data[:5, :, [0, 1, 4]].mean(axis=2).std(axis=0))


def test_templates_of_microstatelab_are_read_with_their_channels(tmp_path: Path) -> None:
    f = tmp_path / "maps.set"
    _write_synthetic_erplab_set(f, templates=(3, 4))
    b = bp.load(f, is_templates=True)
    assert {k: m.shape for k, m in b.templates.items()} == {3: (3, 5), 4: (4, 5)}
    assert b.info.ch_names == b.ch_names
    stored = sio.loadmat(f, simplify_cells=True)["EEG"]["msinfo"]["MSMaps"][3]["Maps"]
    assert np.array_equal(b.templates[4], stored)
    assert "templates  3, 4 states" in repr(b)
    assert len(bp.microstate.templates(b).parts["image"]) == 7
    _write_synthetic_erplab_set(f)
    assert isinstance(bp.load(f), mne.BaseEpochs)


def test_a_folder_of_several_people_is_not_read_as_the_first(tmp_path: Path) -> None:
    for name in ("s1.set", "s2.set"):
        _write_synthetic_erplab_set(tmp_path / name)
    assert list(bp.load(tmp_path).subject) == ["s1", "s2"]


def test_two_conditions_get_a_map_each():
    table = pd.DataFrame({"subject": ["1", "1"], "condition": ["Face", "Car"]})
    table["evoked"] = [mne.EvokedArray(np.eye(3) * 1e-6, _make_info(["Fz", "Cz", "Pz"]))] * 2
    disp = bp.topo.topomap(table, windows=(0.0, 0.01))
    assert {"Face", "Car"} <= {t.get_text() for ax in disp.fig.axes for t in ax.texts}


def test_maps_without_positions_say_which_electrodes_lack_them() -> None:
    bare = mne.create_info(["Fz", "Cz", "Pz"], 100.0, "eeg")
    with pytest.raises(ValueError, match="No electrode position for Fz, Cz, Pz"):
        bp.microstate.templates(np.eye(3), bare)
    with pytest.raises(ValueError, match="Fz"):
        bp.microstate.templates(np.diag([np.nan, 1, 1]), _make_info(["Fz", "Cz", "Pz"]))


def _set_with_events(path: Path, *epochs: tuple[list[str], list[float]], reject=None) -> None:
    rows = np.empty(len(epochs), dtype=[("eventtype", "O"), ("eventlatency", "O")])
    types = [t for names, _ in epochs for t in names]
    events = np.empty(len(types), dtype=[("type", "O"), ("latency", "O")])
    for i, t in enumerate(types):
        events[i] = (t, float(i + 1))
    for i, (names, at) in enumerate(epochs):
        rows[i] = (np.array(names, dtype=object), np.array(at)) if len(names) > 1 else (names[0], at[0])
    n = len(epochs)
    eeg = dict(nbchan=1, pnts=20, trials=n, srate=100.0, xmin=-0.1, xmax=0.09, epoch=rows, event=events)
    eeg |= dict(data=np.ones((1, 20, n)), chanlocs=np.array([("Cz",)], dtype=[("labels", "O")]))
    sio.savemat(path, {"EEG": eeg | ({} if reject is None else {"reject": {"rejmanual": np.asarray(reject)}})})


def test_two_events_at_zero_name_the_condition_as_in_mne(tmp_path: Path) -> None:
    p = tmp_path / "01.set"
    _set_with_events(p, (["S255", "S  8"], [0.0, 0.0]), (["S255", "S  9"], [0.0, 0.0]))
    ours, theirs = bp.load(p), mne.io.read_epochs_eeglab(p, verbose="error")
    assert ours.event_id == theirs.event_id == {"S255/S  8": 1, "S255/S  9": 2}
    assert list(ours.events[:, 2]) == list(theirs.events[:, 2]) == [1, 2]
    # an answer later in the epoch is no part of the name; a bin label is, alone
    _set_with_events(p, (["S255", "S  8", "S201"], [0.0, 0.0, 40.0]), (["S  9", "S201"], [0.0, 40.0]))
    assert list(bp.load(p).event_id) == ["S255/S  8", "S  9"]
    _set_with_events(p, (["B1(10)", "S  8"], [0.0, 0.0]), (["S  9", "B2(20)"], [0.0, 0.0]))
    assert list(bp.load(p).event_id) == ["B1", "B2"]


def test_rejection_marks_for_another_number_of_epochs_are_refused(tmp_path: Path) -> None:
    p, three = tmp_path / "01.set", [(["Face"], [0.0])] * 3
    _set_with_events(p, *three, reject=[1.0, 0.0])
    with pytest.raises(ValueError, match="01.set.*rejmanual.*2.*3.*keep_marked=True"):
        bp.load(p)
    assert len(bp.load(p, keep_marked=True)) == 3
    _set_with_events(p, *three, reject=[])
    assert len(bp.load(p)) == 3
    _set_with_events(p, *three, reject=[1.0, 0.0, 0.0])
    assert len(bp.load(p)) == 2


def test_empty_rejection_marks_of_a_v73_file_are_no_marks(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    p = tmp_path / "01.set"
    with h5py.File(p, "w") as f:
        for name, value in dict(nbchan=1, pnts=20, trials=3, srate=100.0, xmin=-0.1).items():
            f[name] = np.array([[value]])
        f["data"] = np.ones((3, 20, 1))
        f["reject/rejmanual"] = np.zeros(2, np.uint64)  # MATLAB stores the size of an empty array
        f["reject/rejmanual"].attrs["MATLAB_empty"] = np.uint8(1)
    assert len(bp.load(p)) == 3
