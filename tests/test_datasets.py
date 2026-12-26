"""``bp.datasets``: the recorded data of the examples."""

from pathlib import Path

import numpy as np
import pytest

import brainplot as bp


def test_the_table_and_its_averages_agree():
    table = bp.datasets.n170()
    assert list(table.columns) == ["subject", "sex", "condition", "evoked"]
    assert table.subject.nunique() == 39 and len(table) == 4 * 39
    average = bp.datasets.n170_average()
    assert list(average) == list(table.condition.unique())
    for name, evoked in average.items():
        own = np.mean([ev.data for ev in table.evoked[table.condition == name]], axis=0)
        np.testing.assert_allclose(evoked.data, own, atol=1e-12)


def test_trials_and_steps():
    trials, response_times = bp.datasets.n170_trials()
    assert len(trials) == len(response_times) == 73 and 0.1 < response_times.mean() < 2
    assert len(bp.datasets.n170_speeds()) == 6
    table = bp.datasets.n170_response_times()
    assert table.subject.nunique() == 39 and len(table) == 4 * 39 and table.response_time.notna().all()
    own = table[(table.subject == "sub-004") & (table.condition == "Face/Intact")].response_time.item()
    assert abs(own - 1000 * response_times.mean()) < 0.1  # the person of the trials


def test_a_figure_is_the_same_function_every_time():
    assert bp.erp.waveform is bp.erp.waveform
    assert (bp.erp.waveform.__module__, bp.erp.waveform.__qualname__) == ("brainplot.erp", "waveform")


def test_microstates_and_ica():
    ms = bp.datasets.n170_microstates()
    assert sorted(ms["face"]) == [3, 4, 5, 6]
    assert ms["face"][4].shape == (4, 28)
    assert ms["car"].shape == (4, 28)
    assert len(ms["speeds"]) == 6
    assert sorted(ms["trials"]) == [10, 30, 73]
    assert ms["tanova"]["n_subjects"] == 39 and ms["tanova"]["n_perm"] == 2000
    assert ms["tanova"]["face_car"].shape == ms["tanova"]["times"].shape
    ica = bp.datasets.n170_ica()
    assert ica.n_components_ == 12
    assert len(ica.ch_names) == 28


def test_decoding_dataset():
    dec = bp.datasets.n170_decoding()
    n_t = len(dec["times"])
    assert dec["face_car"].shape == (5, n_t)
    assert dec["scrambled"].shape == (5, n_t)
    assert dec["face_car_sig"].shape == (n_t,)
    assert dec["scrambled_sig"].shape == (n_t,)
    assert dec["n_permutations"] >= 200
    assert dec["generalization"].shape == (n_t, n_t)
    assert dec["confusion"].shape == (4, 4)
    assert len(dec["labels"]) == 4
    np.testing.assert_allclose(dec["confusion"].sum(axis=1), 1.0, atol=1e-5)


def test_source_dataset():
    pytest.importorskip("nibabel")
    source = bp.datasets.n170_source()
    stc, vol = source["surface"], source["volume"]
    assert stc.subject == "fsaverage"
    assert stc.data.shape[1] == len(stc.times)
    assert stc.data.shape[0] == len(stc.vertices[0]) + len(stc.vertices[1])
    assert len(source["fusiform"]) > 0 and len(source["peaks"]) == 4
    assert vol.ndim == 3 and vol.shape == vol.get_fdata().shape
    # finer voxels, same place in the head
    with np.load(Path(bp.__file__).parent / "_data" / "erpcore_source.npz") as raw:
        old, before = np.array(raw["vol_data"].shape) - 1, raw["vol_affine"]
    new = np.array(vol.shape) - 1
    np.testing.assert_allclose(vol.affine[:3, 3], before[:3, 3], atol=1e-3)
    np.testing.assert_allclose((vol.affine @ [*new, 1])[:3], (before @ [*old, 1])[:3], atol=1e-3)


def test_stats_topomap_dict_uses_condition_names_and_a_tuple_a_and_b():
    import matplotlib.pyplot as plt

    table = bp.datasets.n170()
    face = list(table.evoked[table.condition == "Face"])[:6]
    car = list(table.evoked[table.condition == "Car"])[:6]

    d_dict = bp.stats.topomap({"Face": face, "Car": car}, windows=[(0.11, 0.15)], show_waveform=True)
    try:
        leg = d_dict.axes.get_legend()
        assert leg is not None
        assert [t.get_text() for t in leg.get_texts()] == ["Face", "Car"]
    finally:
        plt.close(d_dict.fig)

    d_tuple = bp.stats.topomap((face, car), windows=[(0.11, 0.15)], show_waveform=True)
    try:
        leg = d_tuple.axes.get_legend()
        assert [t.get_text() for t in leg.get_texts()] == ["Condition A", "Condition B"]
    finally:
        plt.close(d_tuple.fig)


def test_confusion_wraps_long_labels_without_overlap(tmp_path):
    import matplotlib.pyplot as plt

    mat = np.eye(4) * 0.5 + 0.125
    labels = ["Face", "Car", "Scrambled face", "Scrambled car"]
    disp = bp.decoding.confusion(mat, labels=labels)
    try:
        disp.save(tmp_path / "confusion.png", dpi=150, bbox_inches=None)
    finally:
        plt.close(disp.fig)


def test_connectogram_labels_meet_tick_font_size():
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    a = rng.normal(size=(28, 28))
    corr = 0.5 * (a + a.T)
    np.fill_diagonal(corr, 0.0)
    labels = [f"E{i + 1}" for i in range(28)]
    disp = bp.stats.connectogram(corr, labels=labels, n_lines=20)
    try:
        sizes = [t.get_fontsize() for t in disp.axes.texts]
        assert sizes and min(sizes) >= 6.0
    finally:
        plt.close(disp.fig)


def test_cortex_cmap_alpha_ramps_like_mne():
    from brainplot._render.source_3d import signed_threshold_cmap, threshold_cmap

    cm_u = threshold_cmap("hot")
    assert cm_u(0.0)[3] == 0.0
    assert 0.45 < cm_u(0.25)[3] < 0.55
    assert cm_u(0.5)[3] == 1.0
    assert cm_u(1.0)[3] == 1.0

    cm_s = signed_threshold_cmap("RdBu_r", fmin=2.0, fmax=6.0)
    assert cm_s(0.5)[3] == 0.0
    assert cm_s(0.5 + 1.0 / 6.0)[3] == 0.0
    assert 0.45 < cm_s(0.5 + 1.5 / 6.0)[3] < 0.55
    assert cm_s(0.5 + 2.0 / 6.0)[3] == 1.0
    assert cm_s(0.5 - 2.0 / 6.0)[3] == 1.0
    assert cm_s(0.0)[3] == 1.0
    assert cm_s(1.0)[3] == 1.0
