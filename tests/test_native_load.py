"""Native single-recording and group reads."""

import mne
import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

import brainplot as bp


def test_continuous_set_is_never_an_erp(tmp_path):
    p = tmp_path / "01.set"

    def write(n, start):
        savemat(p, dict(nbchan=2, pnts=n, srate=100, trials=1, xmin=start, data=np.ones((2, n))))

    write(1200, 0.0)
    raw = bp.load(p)
    assert isinstance(raw, mne.io.BaseRaw)
    np.testing.assert_allclose(raw.get_data(), 1e-6)
    with pytest.raises(TypeError, match="continuous"):
        bp.erp.waveform(raw)
    with pytest.raises(ValueError, match="raw"):
        bp.load(p, level="evoked")
    write(100, 0.0)
    with pytest.raises(ValueError, match="level="):
        bp.load(p)
    assert isinstance(bp.load(p, level="raw"), mne.io.BaseRaw)
    assert isinstance(bp.load(p, level="epochs"), mne.BaseEpochs)
    write(100, -0.2)
    assert isinstance(bp.load(p)[0], mne.Evoked)


def test_native_table(tmp_path):
    info = mne.create_info(["Cz"], 100, "eeg")
    ep = mne.EpochsArray(
        np.arange(20).reshape(2, 1, 10) * 1e-6,
        info,
        events=np.array([[0, 0, 1], [10, 0, 2]]),
        event_id={"A": 1, "B": 2},
    )
    ep.save(tmp_path / "01-epo.fif")
    assert isinstance(bp.load(tmp_path), mne.BaseEpochs)
    ep["A"].save(tmp_path / "02-epo.fif")
    t = bp.load(tmp_path, groups={"HC": [2, 1]})
    before = t.copy()
    with pytest.raises(TypeError, match="bp.average"):
        bp.erp.waveform(t)
    with pytest.raises(TypeError, match="epochs.average"):
        bp.erp.waveform(t.epochs.iloc[0])
    a = bp.average(t)
    pd.testing.assert_frame_equal(t, before)
    assert list(a.subject) == ["02", "01", "01"]
    assert list(a.condition) == [e.comment for e in a.evoked] == ["A", "A", "B"]
    assert list(a.group) == ["HC"] * 3
    with pytest.raises(TypeError, match="already"):
        bp.average(a)
    with pytest.raises(TypeError, match="epochs.average"):
        bp.average(ep)
    ep.average().save(tmp_path / "03-ave.fif")
    with pytest.raises(ValueError, match="(?s)(01-epo.*03-ave|03-ave.*01-epo)"):
        bp.load(tmp_path)


def test_erplab_average(tmp_path, capsys):
    erp = dict(
        bindata=np.arange(40).reshape(2, 10, 2),
        srate=100,
        xmin=-0.02,
        times=np.arange(-2, 8) * 10,
        bindescr=np.array([" A ", "B"], object),
        ntrials=dict(accepted=[7, 8], rejected=[3, 2]),
        chanlocs=np.array([("Cz",), ("EOG",)], dtype=[("labels", "O")]),
    )
    p = tmp_path / "01.erp"
    savemat(p, {"ERP": erp})
    a = bp.load(p)
    assert [(v.comment, v.nave) for v in a] == [("A", 7), ("B", 8)]
    np.testing.assert_allclose(a[1].data, erp["bindata"][:, :, 1] * 1e-6)
    assert "3 rejected" in capsys.readouterr().out
    savemat(tmp_path / "02.erp", {"ERP": erp})
    assert list(bp.load(tmp_path).condition) == ["A", "B"] * 2


def test_renamed_pair(tmp_path):
    for subject in ("01", "02"):
        p = tmp_path / f"{subject}.set"
        savemat(p, dict(nbchan=2, pnts=10, trials=3, srate=100, data="old.fdt"))
        values = np.arange(60, dtype="<f4")
        values.tofile(p.with_suffix(".fdt"))
        np.testing.assert_allclose(bp.load(p).get_data() * 1e6, values.reshape(3, 10, 2).transpose(0, 2, 1))
    assert list(bp.load(tmp_path).subject) == ["01", "02"]
    p.with_suffix(".fdt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="size"):
        bp.load(p)


def test_erplab_zero_trial_and_difference_bins(tmp_path, capsys):
    erp = dict(
        bindata=np.stack([np.ones((2, 10)) * 2.0, np.zeros((2, 10)), np.ones((2, 10)) * -1.5], axis=2),
        srate=100,
        xmin=-0.02,
        times=np.arange(-2, 8) * 10,
        bindescr=np.array(["Face", "EmptyBin", "Face minus Car"], object),
        ntrials=dict(accepted=[10, 0, 20], rejected=[2, 0, 5]),
        chanlocs=np.array([("Cz",), ("Pz",)], dtype=[("labels", "O")]),
    )
    p = tmp_path / "sub01.erp"
    savemat(p, {"ERP": erp})
    evokeds = bp.load(p)
    out = capsys.readouterr().out
    assert "EmptyBin" in out and "left out" in out
    assert [(ev.comment, ev.nave) for ev in evokeds] == [("Face", 10), ("Face minus Car", 20)]
    np.testing.assert_allclose(evokeds[1].data, -1.5e-6)


def test_one_trial_with_microstate_templates(tmp_path):
    p = tmp_path / "tpl.set"
    ms_map = np.array([[1.0, -1.0], [-1.0, 1.0]])
    msinfo = {
        "ClustPar": {"MinClasses": 2, "MaxClasses": 2},
        "MSMaps": np.array([(ms_map,)], dtype=[("Maps", "O")]),
    }
    savemat(
        p,
        dict(
            nbchan=2,
            pnts=100,
            srate=100,
            trials=1,
            xmin=0.0,
            data=np.ones((2, 100)),
            chanlocs=np.array([("Cz",), ("Pz",)], dtype=[("labels", "O")]),
            msinfo=msinfo,
        ),
    )
    with pytest.raises(ValueError, match="level=.*is_templates=True"):
        bp.load(p)
    ev = bp.load(p, level="evoked")
    assert isinstance(ev, list) and isinstance(ev[0], mne.Evoked)
    bundle = bp.load(p, is_templates=True)
    assert 2 in bundle.templates and bundle.templates[2].shape == (2, 2)

    plain = tmp_path / "plain.set"
    savemat(plain, dict(nbchan=2, pnts=100, srate=100, trials=1, xmin=-0.2, data=np.ones((2, 100))))
    with pytest.raises(ValueError, match="no microstate templates"):
        bp.load(plain, is_templates=True)


def test_read_evokeds_deprecated_and_matches_load_average(tmp_path):
    info = mne.create_info(["Cz"], 100, "eeg")
    for sub, val in (("01", 2.0), ("02", 4.0)):
        ep = mne.EpochsArray(
            np.full((2, 1, 10), val * 1e-6),
            info,
            events=np.array([[0, 0, 1], [10, 0, 2]]),
            event_id={"A": 1, "B": 2},
            verbose="ERROR",
        )
        ep.save(tmp_path / f"{sub}-epo.fif", verbose="ERROR")
    with pytest.warns(DeprecationWarning, match=r"bp\.load.*bp\.average"):
        old = bp.read_evokeds(tmp_path)
    new = bp.average(bp.load(tmp_path))
    assert list(old.subject) == list(new.subject)
    assert list(old.condition) == list(new.condition)
    for a, b in zip(old.evoked, new.evoked):
        np.testing.assert_allclose(a.data, b.data, atol=1e-15)


def test_epoch_in_two_erplab_bins(tmp_path):
    p = tmp_path / "01.set"
    data = np.stack([np.full((2, 10), 2.0), np.full((2, 10), 6.0), np.full((2, 10), 10.0)], axis=2)
    ep_dtype = [("eventtype", "O"), ("eventlatency", "O")]
    epoch = np.array(
        [
            ("B1,2(12)", 0.0),
            ("B1(12)", 0.0),
            ("B2(12)", 0.0),
        ],
        dtype=ep_dtype,
    )
    eventlist = {
        "bdf": np.array([("Bin 1", "BinA"), ("Bin 2", "BinB")], dtype=[("namebin", "O"), ("description", "O")]),
    }
    savemat(
        p,
        dict(
            nbchan=2,
            pnts=10,
            trials=3,
            srate=100.0,
            xmin=-0.02,
            data=data,
            chanlocs=np.array([("Cz",), ("Pz",)], dtype=[("labels", "O")]),
            epoch=epoch,
            EVENTLIST=eventlist,
        ),
    )
    with pytest.warns(UserWarning, match="shared bins"):
        ep = bp.load(p)
    assert ep.metadata is not None
    assert list(ep.metadata["ERPLAB: BinA"]) == [True, True, False]
    assert list(ep.metadata["ERPLAB: BinB"]) == [True, False, True]
    tbl = pd.DataFrame({"subject": ["01"], "epochs": [ep]})
    avg = bp.average(tbl)
    by_cond = {r.condition: r.evoked for r in avg.itertuples()}
    assert by_cond["BinA"].nave == 2 and by_cond["BinB"].nave == 2
    np.testing.assert_allclose(by_cond["BinA"].data, 4e-6)
    np.testing.assert_allclose(by_cond["BinB"].data, 6e-6)


def test_study_group_table_and_raw_folder(tmp_path):
    study_dir = tmp_path / "study"
    study_dir.mkdir()
    for sub, grp in (("S01", "HC"), ("S02", "AD")):
        savemat(
            study_dir / f"{sub}.set",
            dict(nbchan=2, pnts=10, trials=2, srate=100.0, xmin=-0.02, data=np.ones((2, 10, 2))),
        )
    ds_dtype = [("subject", "O"), ("group", "O"), ("condition", "O"), ("filename", "O")]
    ds = np.array([("S01", "HC", "Face", "S01.set"), ("S02", "AD", "Face", "S02.set")], dtype=ds_dtype)
    savemat(study_dir / "demo.study", {"STUDY": {"datasetinfo": ds}})
    tbl = bp.load(study_dir / "demo.study")
    assert list(tbl.columns) == ["subject", "group", "condition", "epochs"]
    assert list(tbl.subject) == ["S01", "S02"]
    assert list(tbl.group) == ["HC", "AD"]
    avg = bp.average(tbl)
    assert list(avg.condition) == ["Face", "Face"]

    raw_dir = tmp_path / "raws"
    raw_dir.mkdir()
    info = mne.create_info(["Cz"], 100.0, "eeg")
    for sub in ("01", "02"):
        mne.io.RawArray(np.ones((1, 200)) * 1e-6, info, verbose="ERROR").save(
            raw_dir / f"{sub}_raw.fif", verbose="ERROR"
        )
    raw_tbl = bp.load(raw_dir)
    assert "raw" in raw_tbl.columns and all(not r.preload for r in raw_tbl.raw)
    with pytest.raises(TypeError, match="continuous"):
        bp.erp.waveform(raw_tbl)
    with pytest.raises(TypeError, match="continuous"):
        bp.erp.erpimage(raw_tbl.raw.iloc[0])


def test_average_leaves_out_a_condition_without_trials(capsys):
    events = np.c_[np.arange(4), np.zeros(4, int), [1, 1, 2, 2]]
    info = mne.create_info(["Cz"], 100, "eeg")
    both = mne.EpochsArray(np.ones((4, 1, 20)), info, events=events, event_id={"Face": 1, "Car": 2}, verbose="error")
    faces = both.copy().drop([2, 3], verbose="error")
    table = bp.average(pd.DataFrame({"subject": ["01", "02"], "epochs": [both, faces]}))
    assert list(zip(table.subject, table.condition)) == [("01", "Face"), ("01", "Car"), ("02", "Face")]
    assert "no Car: 02" in capsys.readouterr().out
    nobody = both.copy().drop([0, 1, 2, 3], verbose="error")
    with pytest.raises(ValueError, match="03 has no epochs left"):
        bp.average(pd.DataFrame({"subject": ["03"], "epochs": [nobody]}))
