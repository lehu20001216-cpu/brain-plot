"""Figures that were drawn without an error but showed something wrong: bad channels, channel order, p values, units."""

import inspect
from xml.etree import ElementTree

import matplotlib

matplotlib.use("Agg")
import mne
import numpy as np
import pytest

import brainplot as bp
from brainplot.compute import apply_tfr_baseline

NAMES = "Fp1 Fp2 Cz Pz Oz C3 C4".split()
T = np.arange(51) / 100
VALUES = np.arange(7.0)[:, None] * np.ones(51) - 3
IDS = np.zeros((7, 51), int)
IDS[1, 10:21], IDS[4, 30:41] = 1, 2
CLUSTERS = [{"prob": 0.002}, {"prob": 0.041}]
WINDOWS = [(0.1, 0.2), (0.3, 0.4)]


def _info(bads=()):
    info = mne.create_info(NAMES, 100.0, "eeg").set_montage("biosemi64")
    info["bads"] = list(bads)
    return info


def _maps(values=VALUES, bads=(), **options):
    return bp.stats.topomap(values, info=_info(bads), times=T, windows=WINDOWS, **options)


def _labels(d):
    texts = [t.get_text() for t in d.fig.findobj(matplotlib.text.Text)]
    assert not any("No significant" in t for t in texts)
    return [t.split("\n")[1] for t in texts if "\np " in t]


def _field(d):
    return next(im for ax in d.fig.axes for im in ax.images).get_array().filled(0)


@pytest.mark.parametrize("bads", [(), ("Fp2",)])
def test_a_statistic_is_matched_to_the_sensors_by_name(bads):
    a, b = _maps(bads=bads, mask=IDS > 0), _maps(VALUES[::-1], bads=bads, ch_names=NAMES[::-1], mask=IDS[::-1] > 0)
    np.testing.assert_allclose(_field(a), _field(b), atol=1e-6)
    with pytest.raises(ValueError, match="different channels.*T7"):
        _maps(ch_names=["T7", *NAMES[1:]])


@pytest.mark.parametrize("mask", [None, IDS > 0])
def test_each_window_has_the_p_value_of_its_own_cluster(mask):
    given = {"cluster_ids": IDS, "posclusters": CLUSTERS}
    assert _labels(_maps(mask=mask, **given)) == ["p = .002", "p = .041"]
    turned = {"cluster_ids": IDS.T, "posclusters": CLUSTERS, "mask": None if mask is None else mask.T}
    assert _labels(_maps(VALUES.T, **turned)) == ["p = .002", "p = .041"]
    assert _labels(_maps(bads=["Fp2"], mask=mask, **given)) == ["p = .041"]


def test_p_values_per_cell_turn_with_the_statistic():
    prob = np.select([IDS == 1, IDS == 2], [0.002, 0.041], 1.0)
    assert _labels(_maps(prob=prob)) == _labels(_maps(VALUES.T, prob=prob.T)) == ["p = .002", "p = .041"]


def test_no_p_value_where_the_cluster_is_not_known():
    assert _labels(_maps(mask=IDS > 0, posclusters=CLUSTERS)) == []
    assert _labels(_maps(mask=IDS == 1, posclusters=CLUSTERS[:1])) == ["p = .002"]


@pytest.mark.parametrize("kind", ["raw", "ave", "epo"])
def test_a_loaded_file_keeps_its_bad_channels(tmp_path, kind):
    data = 1e-6 * np.random.default_rng(0).normal(size=(7, 51)) * np.arange(1, 8)[:, None]
    file = tmp_path / f"x-{kind}.fif"
    if kind == "raw":
        mne.io.RawArray(data, _info(["Oz"]), verbose="error").save(file, verbose="error")
    elif kind == "ave":
        mne.EvokedArray(data, _info(["Oz"])).save(file, verbose="error")
    else:
        mne.EpochsArray(data[None].repeat(2, 0), _info(["Oz"]), verbose="error").save(file, verbose="error")
    bundle = bp.load(file)
    if kind == "ave":
        bundle = bundle[0]
    elif kind == "epo":
        bundle = bundle.average(picks="all")
    elif kind == "raw":
        assert bundle.info["bads"] == ["Oz"]
        with pytest.raises(TypeError, match="continuous"):
            bp.erp.butterfly(bundle)
        bundle = mne.EvokedArray(bundle.get_data(), bundle.info)
    assert bundle.info["bads"] == ["Oz"]
    gfp = bp.erp.butterfly(bundle).ax.lines[-1].get_ydata()
    np.testing.assert_allclose(gfp, 1e6 * np.delete(data, 4, 0).std(0), rtol=1e-4)


def test_decibels_are_decibels_and_a_ratio_has_no_power_unit():
    power = np.tile([1.0, 1.0, 1.0, 10.0, 10.0], (3, 1))
    look = {"times": np.arange(-2, 3) / 10, "freqs": [5.0, 10.0, 15.0], "baseline": (-0.2, 0), "mode": "logratio"}
    for name in ("unit", "quantity"):
        d = bp.tfr.tfr(power, **look, **{name: "dB"})
        assert d.fig.axes[0].collections[0].get_array().max() == pytest.approx(10)
    with pytest.raises(ValueError, match="relative change"):
        bp.tfr.tfr(power, **look, unit="µV²")


def test_raw_power_with_a_zero_is_still_corrected():
    out = apply_tfr_baseline(np.array([[1.0, 1.0, 0.0, 10.0]]), np.arange(4.0), baseline=(0, 1), mode="logratio")
    assert out[0, 3] == pytest.approx(1)


def test_alpha_above_one_is_refused():
    with pytest.raises(ValueError, match="alpha"):
        bp.stats.raster(np.ones((3, 1, 2)), times=[0.0, 0.1], ch_names=["Cz"], stat_method="none", alpha=1.1)


def test_a_source_estimate_with_missing_vertices_is_refused():
    stc = mne.SourceEstimate(np.ones((4, 2)), [np.array([10, 11]), np.array([20, 21])], tmin=0, tstep=0.1)
    stc.vertices[0] = np.array([10])
    with pytest.raises(ValueError, match="4 rows of data but 3 vertices"):
        bp.source.cortex(stc, renderer=object(), time=0.1)


def test_saving_keeps_the_xml_prefixes_of_the_caller(tmp_path):
    ElementTree.register_namespace("mine", "http://www.w3.org/2000/svg")
    two = {n: bp.datasets.n170_average()[n] for n in ("Face", "Car")}
    bp.erp.waveform_topomap(two, picks="PO8", windows=(0.11, 0.15)).save(tmp_path / "a.svg")
    assert b"mine:g" in ElementTree.tostring(ElementTree.Element("{http://www.w3.org/2000/svg}g"))


def test_an_f_statistic_is_labelled_f_and_starts_at_zero():
    d = bp.stats.raster_topomap(np.abs(VALUES), times=T, info=_info(), statistic="F", windows=(0.1, 0.2))
    limits = [im.get_clim() for ax in d.fig.axes for im in ax.images]
    assert limits and all(lo == 0 for lo, _ in limits)
    assert {"F"} == {ax.get_ylabel() or ax.get_title() for ax in d.fig.axes} & {"t", "F"}


def test_mask_window_is_refused_for_several_contrasts():
    with pytest.raises(ValueError, match="mask_window"):
        bp.stats.raster_topomap({"A": VALUES}, times=T, info=_info(), mask_window=(0.1, 0.2))


def test_butterfly_topomap_refuses_an_unknown_word_for_times():
    face = bp.datasets.n170_average()["Face"]
    with pytest.raises(ValueError, match="'peaks'"):
        bp.erp.butterfly_topomap(face, times="peak")


def test_none_means_the_default_smoothing_of_the_microstate_labels():
    face, maps = bp.datasets.n170_average()["Face"], bp.datasets.n170_microstates()["face"][4]
    none = dict.fromkeys(("min_ms", "smooth_window", "smooth_lambda"))
    colors = [
        [c.get_facecolor().tolist() for c in bp.microstate.gfp(face, templates=maps, **k).fig.axes[0].collections]
        for k in ({}, none)
    ]
    assert colors[0] == colors[1]


def test_help_lists_no_argument_the_figure_refuses():
    assert "bar_height" not in inspect.signature(bp.microstate.coverage).parameters
    assert "conditions" in inspect.signature(bp.stats.topomap_waveform).parameters


def test_the_example_data_come_without_messages(capsys):
    with mne.utils.use_log_level("INFO"):
        bp.datasets.n170_average()
    assert capsys.readouterr().out == ""


def test_a_band_that_cannot_be_drawn_is_refused():
    with pytest.raises(ValueError, match="not widths"):
        bp.stats.timecourse(np.ones(51), times=T, ci=np.full(51, 0.1))
    with pytest.raises(ValueError, match="row per person"):
        bp.stats.timecourse(np.ones(51), times=T, ci=True)


def test_one_contrast_takes_one_window_and_a_named_one_several():
    with pytest.raises(ValueError, match="name the contrast"):
        bp.stats.raster_topomap(VALUES, times=T, info=_info(), windows=WINDOWS)
    assert bp.stats.raster_topomap({"A": VALUES}, times=T, info=_info(), windows=WINDOWS).fig.axes


def test_separate_channels_of_several_spectra_are_refused():
    spectrum = bp.datasets.n170_trials()[0].compute_psd(fmax=30, verbose="ERROR").average()
    with pytest.raises(ValueError, match="combine"):
        bp.tfr.psd({"A": spectrum, "B": spectrum}, combine=False)
