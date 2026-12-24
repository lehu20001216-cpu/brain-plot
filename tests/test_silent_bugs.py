"""Regression tests for silent data-mismatch, stat_test, and combo xlim bugs."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest

import brainplot as bp

NAMES = ["Fz", "Cz", "Pz", "PO7", "PO8", "O1", "Oz", "O2"]
SFREQ = 100.0
TMIN = -0.1
N_TIMES = 50


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _info(ch_names=NAMES, bads=None):
    info = mne.create_info(list(ch_names), SFREQ, "eeg").set_montage("colin27_1005")
    if bads:
        info["bads"] = list(bads)
    return info


def _evoked(seed=0, *, tmin=TMIN, ch_names=NAMES, bads=None, offset=0.0, spike_ch=None):
    rng = np.random.default_rng(seed)
    t = tmin + np.arange(N_TIMES) / SFREQ
    data = (offset + 2.0 * np.exp(-0.5 * ((t - 0.2) / 0.04) ** 2))[None, :] + rng.normal(
        0, 0.3, (len(ch_names), N_TIMES)
    )
    data = data * 1e-6
    if spike_ch is not None:
        data[ch_names.index(spike_ch)] = 1000e-6
    return mne.EvokedArray(data, _info(ch_names=ch_names, bads=bads), tmin=tmin, nave=20, verbose=False)


def _group(n=6, seed_offset=0, **kw):
    return [_evoked(seed=seed_offset + i, **kw) for i in range(n)]


# ---------------------------------------------------------------------------
# Bug 1: cross-condition channel/time mismatch and bad-channel checks
# ---------------------------------------------------------------------------


def test_stats_raster_rejects_channel_order_mismatch():
    a = _group(4, seed_offset=0)
    b = [ev.copy().reorder_channels(NAMES[::-1]) for ev in _group(4, seed_offset=10)]
    with pytest.raises(ValueError, match="channel order"):
        bp.stats.raster((a, b))


def test_stats_raster_rejects_different_channel_names():
    a = _group(4, seed_offset=0)
    alt = NAMES[:-1] + ["P8"]
    b = _group(4, seed_offset=10, ch_names=alt)
    with pytest.raises(ValueError, match="channel"):
        bp.stats.raster((a, b))


def test_stats_raster_rejects_time_shift():
    a = _group(4, seed_offset=0, tmin=-0.1)
    b = _group(4, seed_offset=10, tmin=0.0)
    with pytest.raises(ValueError, match="time"):
        bp.stats.raster((a, b))


def test_stats_raster_rejects_within_group_mismatch():
    a = _group(4, seed_offset=0)
    a[2] = a[2].copy().reorder_channels(NAMES[::-1])
    b = _group(4, seed_offset=10)
    with pytest.raises(ValueError, match="subject 2"):
        bp.stats.raster((a, b))


def test_stats_topomap_rejects_channel_order_and_time_mismatch():
    a = _group(4, seed_offset=0)
    b_rev = [ev.copy().reorder_channels(NAMES[::-1]) for ev in _group(4, seed_offset=10)]
    with pytest.raises(ValueError, match="channel order"):
        bp.stats.topomap((a, b_rev))

    b_shift = _group(4, seed_offset=10, tmin=0.0)
    with pytest.raises(ValueError, match="time"):
        bp.stats.topomap((a, b_shift))


def test_stats_raster_and_topomap_reject_mismatched_bad_channels():
    a = _group(4, seed_offset=0, bads=[])
    b = _group(4, seed_offset=10, bads=["PO8"], spike_ch="PO8")
    with pytest.raises(ValueError, match="PO8"):
        bp.stats.raster((a, b))
    with pytest.raises(ValueError, match="PO8"):
        bp.stats.topomap((a, b))


def test_difference_rejects_mismatched_bad_channels():
    a = _evoked(seed=1, bads=[])
    b = _evoked(seed=2, bads=["PO8"], spike_ch="PO8")
    with pytest.raises(ValueError, match="PO8"):
        bp.erp.difference({"A": a, "B": b}, picks=["PO7", "PO8"])
    with pytest.raises(ValueError, match="PO8"):
        bp.erp.difference({"A": [a], "B": [b]}, picks=["PO7", "PO8"])


def test_waveform_rejects_mismatched_bad_channels_in_picks():
    a = _evoked(seed=1, bads=[])
    b = _evoked(seed=2, bads=["PO8"], spike_ch="PO8")
    with pytest.raises(ValueError, match="PO8"):
        bp.erp.waveform({"A": a, "B": b}, picks=["PO7", "PO8"])

    # When both conditions explicitly mark the same bad channel and user picks it, keep MNE behavior.
    a_both = _evoked(seed=1, bads=["PO8"])
    b_both = _evoked(seed=2, bads=["PO8"])
    bp.erp.waveform({"A": a_both, "B": b_both}, picks=["PO7", "PO8"])


def test_butterfly_excludes_bad_channels_by_default():
    ev_small = _evoked(seed=1, bads=["PO8"])
    ev_big = _evoked(seed=1, bads=["PO8"], spike_ch="PO8")
    for kw in ({}, {"picks": "eeg"}):
        d1 = bp.erp.butterfly(ev_small, **kw)
        d2 = bp.erp.butterfly(ev_big, **kw)
        d1.fig.canvas.draw()
        d2.fig.canvas.draw()
        np.testing.assert_array_equal(
            np.asarray(d1.fig.canvas.buffer_rgba()),
            np.asarray(d2.fig.canvas.buffer_rgba()),
        )


# ---------------------------------------------------------------------------
# Bug 2: stat_test=False or misspelled correction method
# ---------------------------------------------------------------------------


def test_erp_waveform_stat_test_false_runs_no_test():
    a = _group(6, seed_offset=0, offset=5.0)
    b = _group(6, seed_offset=20, offset=0.0)
    disp = bp.erp.waveform({"A": a, "B": b}, picks="Pz", stat_test=False)
    assert getattr(disp.ax, "_brainplot_stats", None) is None
    prov = getattr(disp.fig, "_brainplot_provenance", {"steps": []})
    assert not any(s.get("step") == "erp_stat_test" for s in prov["steps"])


@pytest.mark.parametrize("bad", ["fdrr", "bogus"])
def test_erp_waveform_stat_test_invalid_raises(bad):
    a = _group(4, seed_offset=0, offset=3.0)
    b = _group(4, seed_offset=10, offset=0.0)
    with pytest.raises(ValueError, match="fdr"):
        bp.erp.waveform({"A": a, "B": b}, picks="Pz", stat_test=bad)


def test_erp_waveform_stat_test_bonferroni_and_true():
    a = _group(8, seed_offset=0, offset=4.0)
    b = _group(8, seed_offset=20, offset=0.0)
    d_bonf = bp.erp.waveform({"A": a, "B": b}, picks="Pz", stat_test="bonferroni")
    res_bonf = d_bonf.ax._brainplot_stats
    expected = np.clip(res_bonf["pvals"] * res_bonf["pvals"].size, 0.0, 1.0)
    np.testing.assert_allclose(res_bonf["pvals_corr"], expected)
    steps = d_bonf.fig._brainplot_provenance["steps"]
    assert any(s["step"] == "erp_stat_test" and s["params"]["method"] == "bonferroni" for s in steps)

    d_true = bp.erp.waveform({"A": a, "B": b}, picks="Pz", stat_test=True)
    steps_true = d_true.fig._brainplot_provenance["steps"]
    assert any(s["step"] == "erp_stat_test" and s["params"]["method"] == "fdr" for s in steps_true)


def test_decoding_timecourse_stat_test_false_and_invalid():
    rng = np.random.default_rng(0)
    times = np.linspace(-0.1, 0.4, 25)
    scores = 0.65 + rng.normal(0, 0.05, (8, times.size))
    d_false = bp.decoding.plot(scores, times=times, kind="decoding", stat_test=False, chance=0.5)
    assert getattr(d_false.ax, "_brainplot_stats", None) is None

    with pytest.raises(ValueError, match="fdr"):
        bp.decoding.plot(scores, times=times, kind="decoding", stat_test="fdrr", chance=0.5)

    d_bonf = bp.decoding.plot(scores, times=times, kind="decoding", stat_test="bonferroni", chance=0.5)
    res_bonf = d_bonf.ax._brainplot_stats
    expected = np.clip(res_bonf["pvals"] * res_bonf["pvals"].size, 0.0, 1.0)
    np.testing.assert_allclose(res_bonf["pvals_corr"], expected)
    steps = d_bonf.fig._brainplot_provenance["steps"]
    assert any(s["step"] == "decoding_stat_test" and s["params"]["method"] == "bonferroni" for s in steps)


def test_decoding_generalization_stat_test_false_and_invalid():
    rng = np.random.default_rng(1)
    times = np.linspace(-0.1, 0.4, 10)
    gen = 0.65 + rng.normal(0, 0.05, (8, times.size, times.size))
    d_false = bp.decoding.plot(gen, times=times, kind="generalization", stat_test=False, chance=0.5)
    assert getattr(d_false.ax, "_brainplot_stats", None) is None

    with pytest.raises(ValueError, match="fdr"):
        bp.decoding.plot(gen, times=times, kind="generalization", stat_test="fdrr", chance=0.5)

    d_bonf = bp.decoding.plot(gen, times=times, kind="generalization", stat_test="bonferroni", chance=0.5)
    res_bonf = d_bonf.ax._brainplot_stats
    expected = np.clip(res_bonf["pvals"] * res_bonf["pvals"].size, 0.0, 1.0)
    np.testing.assert_allclose(res_bonf["pvals_corr"], expected)
    steps = d_bonf.fig._brainplot_provenance["steps"]
    assert any(s["step"] == "decoding_stat_test" and s["params"]["method"] == "bonferroni" for s in steps)


# ---------------------------------------------------------------------------
# Bug 3: combo hidden top xlabel bypasses ms xlim guard and desyncs axes
# ---------------------------------------------------------------------------


def _epochs():
    rng = np.random.default_rng(7)
    data = rng.normal(0, 2e-6, (12, len(NAMES), N_TIMES))
    return mne.EpochsArray(data, _info(), tmin=TMIN, verbose=False)


def _tfr():
    rng = np.random.default_rng(8)
    times = TMIN + np.arange(N_TIMES) / SFREQ
    freqs = np.array([6.0, 10.0, 14.0, 20.0])
    data = rng.gamma(2.0, 1.0, (len(NAMES), len(freqs), N_TIMES))
    return mne.time_frequency.AverageTFRArray(_info(), data, times, freqs, nave=10)


def test_erpimage_waveform_rejects_ms_xlim():
    epochs = _epochs()
    with pytest.raises(ValueError, match=r"erpimage_waveform.*-0\.2, 0\.6|-0\.2, 0\.6.*erpimage_waveform"):
        bp.erp.erpimage_waveform(epochs, picks="Pz", xlim=(-200, 600))


def test_erpimage_waveform_syncs_xlim_both_panels():
    epochs = _epochs()
    disp = bp.erp.erpimage_waveform(epochs, picks="Pz", xlim=(-0.05, 0.25))
    data_axes = [ax for ax in disp.fig.axes if not hasattr(ax, "_colorbar")]
    assert len(data_axes) == 2
    for ax in data_axes:
        np.testing.assert_allclose(ax.get_xlim(), (-0.05, 0.25), atol=1e-6)


def test_waveform_tfr_rejects_ms_xlim():
    ev = _evoked(seed=1)
    tfr = _tfr()
    with pytest.raises(ValueError, match=r"waveform_tfr.*-0\.2, 0\.6|-0\.2, 0\.6.*waveform_tfr"):
        bp.tfr.waveform_tfr(ev, tfr, picks="Pz", xlim=(-200, 600))


def test_waveform_tfr_syncs_xlim_both_panels():
    ev = _evoked(seed=1)
    tfr = _tfr()
    disp = bp.tfr.waveform_tfr(ev, tfr, picks="Pz", xlim=(-0.05, 0.25))
    data_axes = [ax for ax in disp.fig.axes if not hasattr(ax, "_colorbar")]
    assert len(data_axes) == 2
    for ax in data_axes:
        np.testing.assert_allclose(ax.get_xlim(), (-0.05, 0.25), atol=1e-6)
