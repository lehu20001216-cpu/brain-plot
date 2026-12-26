"""Input validation tests covering Card A: times in ms, V/uV mixups, decoding, network, grey scales, and eye."""

from __future__ import annotations

import mne
import numpy as np
import pandas as pd
import pytest

import brainplot as bp


def _make_info(n_ch: int = 4) -> mne.Info:
    ch_names = ["Fp1", "Fp2", "Cz", "Pz"][:n_ch]
    info = mne.create_info(ch_names, sfreq=250.0, ch_types="eeg")
    info.set_montage("biosemi64")
    return info


def _times_ms() -> np.ndarray:
    return np.linspace(-200.0, 800.0, 256)


# --------------------------------------------------------------------------- 1. times in ms


@pytest.mark.parametrize(
    "name,fn",
    [
        ("waveform", lambda t: bp.erp.waveform(np.ones(t.size) * 2.0, times=t, unit="uV")),
        ("difference", lambda t: bp.erp.difference(np.ones(t.size) * 2.0, times=t, unit="uV")),
        ("gfp", lambda t: bp.erp.gfp(np.ones((2, t.size)) * 2.0, times=t, unit="uV")),
        ("butterfly", lambda t: bp.erp.butterfly(np.ones((2, t.size)) * 2.0, times=t, unit="uV")),
        ("erpimage", lambda t: bp.erp.erpimage(np.ones((5, t.size)) * 2.0, times=t, unit="uV")),
        ("tfr", lambda t: bp.tfr.tfr(np.ones((4, t.size)), times=t, freqs=[4.0, 8.0, 12.0, 20.0], unit="dB")),
        ("raster", lambda t: bp.stats.raster(np.ones((2, t.size)), times=t, ch_names=["Cz", "Pz"])),
        ("stats.timecourse", lambda t: bp.stats.timecourse({"A": np.ones(t.size)}, times=t)),
        ("decoding", lambda t: bp.decoding.decoding(t, np.full(t.size, 0.6))),
        ("generalization", lambda t: bp.decoding.generalization(t[:40], np.full((40, 40), 0.6))),
        ("tanova", lambda t: bp.microstate.tanova({"A": np.ones(t.size)}, times=t)),
        ("ribbon", lambda t: bp.microstate.ribbon(np.tile(["S1", "S2"], t.size // 2), times=t)),
        ("share", lambda t: bp.microstate.share(np.tile(["S1", "S2"], (3, t.size // 2)), times=t)),
        ("microstate.gfp", lambda t: bp.microstate.gfp(np.ones(t.size) * 2.0, times=t, unit="uV")),
        ("pupil", lambda t: bp.eye.pupil({"A": np.ones((3, t.size))}, times=t)),
        ("position", lambda t: bp.eye.position(np.ones((2, t.size)), times=t)),
        ("looks", lambda t: bp.eye.looks({"Target": np.full((3, t.size), 0.5)}, times=t)),
        ("source.envelope", lambda t: bp.source.envelope(np.ones((3, t.size)), times=t)),
        ("source.traces", lambda t: bp.source.traces(np.ones((3, t.size)), times=t)),
    ],
)
def test_times_in_ms_refused(name, fn):
    t_ms = _times_ms()
    with pytest.raises(ValueError, match=r"milliseconds.*times / 1000"):
        fn(t_ms)


def test_non_time_axes_still_allowed():
    percentiles = np.linspace(10.0, 90.0, 9)
    d1 = bp.behavior.quantiles({"Diff": np.ones((4, 9))}, times=percentiles)
    assert d1.fig is not None
    d2 = bp.stats.sweep({"Score": np.linspace(0.5, 0.8, 10)}, x=np.linspace(10.0, 100.0, 10))
    assert d2.fig is not None


@pytest.mark.parametrize(
    "times",
    [
        np.arange(-0.2, 0.8, 1.0 / 250.0),  # 250 Hz
        np.arange(-0.1, 0.4, 1.0 / 2000.0),  # 2000 Hz
        np.arange(0.0, 5.5, 0.1),  # 0.1 s bins over 5.5 s
    ],
    ids=["250Hz", "2000Hz", "0.1s_5.5s"],
)
def test_valid_times_accepted(times):
    bp.erp.waveform(np.ones(times.size) * 2.0, times=times, unit="uV")
    bp.erp.difference(np.ones(times.size) * 2.0, times=times, unit="uV")
    bp.microstate.share(np.tile(["S1", "S2"], (2, times.size // 2 + 1))[:, : times.size], times=times)
    bp.eye.position(np.ones((2, times.size)), times=times)


# --------------------------------------------------------------------------- 2. Volts passed as uV


@pytest.mark.parametrize(
    "name,fn",
    [
        ("waveform", lambda a, t, info: bp.erp.waveform(a, times=t, unit="uV")),
        ("butterfly", lambda a, t, info: bp.erp.butterfly(np.vstack([a, a]), times=t, unit="uV")),
        ("gfp", lambda a, t, info: bp.erp.gfp(np.vstack([a, -a]), times=t, unit="uV")),
        ("erpimage", lambda a, t, info: bp.erp.erpimage(np.tile(a, (5, 1)), times=t, unit="uV")),
        ("topomap", lambda a, t, info: bp.topo.topomap(a[: len(info["ch_names"])], info=info, unit="uV")),
        ("difference", lambda a, t, info: bp.erp.difference(a, times=t, unit="uV")),
        ("gfp_mapping", lambda a, t, info: bp.erp.gfp({"A": np.abs(a)}, times=t, unit="uV")),
    ],
)
def test_volts_with_explicit_uv_refused(name, fn):
    t = np.linspace(-0.2, 0.6, 81)
    volts = np.sin(2 * np.pi * 5 * t) * 5e-6
    info = _make_info()
    with pytest.raises(ValueError, match=r"volts rather than µV.*unit=\"V\""):
        fn(volts, t, info)


def test_all_zero_uv_array_allowed():
    t = np.linspace(-0.2, 0.6, 81)
    info = _make_info()
    bp.erp.waveform(np.zeros(t.size), times=t, unit="uV")
    bp.erp.butterfly(np.zeros((2, t.size)), times=t, unit="uV")
    bp.erp.gfp(np.zeros((2, t.size)), times=t, unit="uV")
    bp.erp.erpimage(np.zeros((4, t.size)), times=t, unit="uV")
    bp.topo.topomap(np.zeros(4), info=info, unit="uV")


# --------------------------------------------------------------------------- 3. MNE Evoked/Epochs holding uV


def test_mne_evoked_and_epochs_holding_uv_refused():
    info = _make_info()
    t = np.linspace(-0.2, 0.6, 81)
    uv_data = np.ones((4, t.size)) * 5.0  # 5 uV stored as 5 V!
    ev = mne.EvokedArray(uv_data, info, tmin=t[0])
    ep = mne.EpochsArray(np.tile(uv_data, (3, 1, 1)), info, tmin=t[0])

    with pytest.raises(ValueError, match=r"1e6"):
        bp.erp.waveform(ev, picks="Cz")
    with pytest.raises(ValueError, match=r"1e6"):
        bp.erp.butterfly(ev)
    with pytest.raises(ValueError, match=r"1e6"):
        bp.erp.gfp(ev)
    with pytest.raises(ValueError, match=r"1e6"):
        bp.topo.topomap(ev, times=0.1)
    with pytest.raises(ValueError, match=r"1e6"):
        bp.erp.erpimage(ep, picks="Cz")


def test_mne_evoked_with_real_artefact_1mv_allowed():
    info = _make_info()
    t = np.linspace(-0.2, 0.6, 81)
    ev = mne.EvokedArray(np.ones((4, t.size)) * 1e-3, info, tmin=t[0])
    bp.erp.waveform(ev, picks="Cz")
    bp.topo.topomap(ev, times=0.1)


# --------------------------------------------------------------------------- 4 & 5. Decoding & confusion


def test_decoding_percent_refused_and_other_scores_allowed():
    t = np.linspace(-0.1, 0.5, 25)
    auc_pct = np.linspace(50.0, 80.0, t.size)
    with pytest.raises(ValueError, match=r"100"):
        bp.decoding.decoding(t, auc_pct, chance=0.5)
    with pytest.raises(ValueError, match=r"100"):
        bp.decoding.generalization(t, np.full((t.size, t.size), 70.0), chance=0.5)

    # Non-AUC scores must still work
    bp.decoding.decoding(t, np.linspace(0.0, 4.0, t.size), chance=0.0, metric="t")
    bp.decoding.decoding(t, np.linspace(0.0, 2.5, t.size), ylabel="d'")
    bp.decoding.generalization(t, np.full((t.size, t.size), 2.5), chance=0.0, metric="t")


def test_confusion_counts_refused():
    cm_counts = np.array([[30, 5], [4, 28]], dtype=float)
    with pytest.raises(ValueError, match=r"normalize=\"true\"|normalize='true'"):
        bp.decoding.confusion(cm_counts, labels=["Face", "Car"])
    bp.decoding.confusion(cm_counts / cm_counts.sum(axis=1, keepdims=True), labels=["Face", "Car"])


# --------------------------------------------------------------------------- 6. Network DataFrame alignment


def test_network_dataframe_reorders_and_checks_names():
    info = _make_info(4)
    names = list(info["ch_names"])
    rng = np.random.default_rng(0)
    raw = rng.uniform(0.1, 0.9, (4, 4))
    mat = 0.5 * (raw + raw.T)
    np.fill_diagonal(mat, 0.0)
    df = pd.DataFrame(mat, index=names, columns=names)

    perm = [2, 0, 3, 1]
    df_perm = df.iloc[perm, perm]

    d_ref = bp.stats.network(df, info, n_edges=3, quantity="r")
    d_perm = bp.stats.network(df_perm, info, n_edges=3, quantity="r")
    segs_ref = d_ref.fig.axes[0].collections[0].get_segments()
    segs_perm = d_perm.fig.axes[0].collections[0].get_segments()
    assert np.allclose(segs_ref, segs_perm)

    # Missing channel name refused
    df_bad = df.rename(index={names[0]: "ZZZ"}, columns={names[0]: "ZZZ"})
    with pytest.raises(ValueError, match=r"ZZZ"):
        bp.stats.network(df_bad, info, n_edges=3)

    # Different row vs column names refused
    df_mismatch = df.copy()
    df_mismatch.columns = list(reversed(names))
    with pytest.raises(ValueError, match=r"row.*column|index.*column"):
        bp.stats.network(df_mismatch, info, n_edges=3)


# --------------------------------------------------------------------------- 7. Small-scale erpimage and tfr limits


def test_small_scale_erpimage_and_tfr_not_clamped_to_0_1():
    t = np.linspace(-0.2, 0.6, 41)
    freqs = np.array([4.0, 8.0, 12.0, 20.0])

    small_trials = np.sin(2 * np.pi * 5 * t)[None, :] * np.ones((6, 1)) * 5e-6
    d_img = bp.erp.erpimage(small_trials, times=t, unit="a.u.")
    clim_img = d_img.fig.axes[0].images[0].get_clim()
    assert clim_img[1] < 1e-3

    small_pow = np.full((freqs.size, t.size), 1e-9)
    d_tfr = bp.tfr.tfr(small_pow, times=t, freqs=freqs)
    clim_tfr = d_tfr.fig.axes[0].collections[0].get_clim()
    assert clim_tfr[1] < 1e-6


# --------------------------------------------------------------------------- 8. eye.saccades


def test_eye_saccades_large_and_next_sac_columns():
    rng = np.random.default_rng(42)
    amp = rng.uniform(1.0, 15.0, 2500)
    vel = 50.0 * (amp**0.7) * rng.uniform(0.8, 1.2, 2500)
    df = pd.DataFrame({"next_sac_amplitude": amp, "next_sac_peak_velocity": vel})
    d = bp.eye.saccades(df)
    pts = d.fig.axes[0].collections[0].get_offsets()
    assert len(pts) == 2500  # all points still drawn
    assert "" in d.fig.axes[0]._brainplot_stats

    # next_sac_avg_velocity must NOT be treated as peak velocity
    df_avg = pd.DataFrame({"next_sac_amplitude": amp[:20], "next_sac_avg_velocity": vel[:20]})
    with pytest.raises(ValueError, match=r"No column for 'velocity'"):
        bp.eye.saccades(df_avg)


def test_a_window_without_response_is_not_taken_for_volts():
    info = _make_info()
    ev = mne.EvokedArray(np.r_["1", np.full((4, 125), 1e-13), np.full((4, 125), 4e-6)], info, tmin=0.0, verbose="error")
    bp.topo.topomap(ev, windows=[(0.0, 0.1), (0.6, 0.9)])
    with pytest.raises(ValueError, match="looks like µV"):
        bp.topo.topomap(mne.EvokedArray(ev.data * 1e6, info, verbose="error"), windows=[(0.0, 0.1), (0.6, 0.9)])
