"""A channel marked bad must not reach a figure: change its values and not a pixel may move."""

from __future__ import annotations

import matplotlib
import mne
import numpy as np
import pytest

matplotlib.use("Agg")

import brainplot as bp

BAD = "PO8"
ROI = ["PO7", "O1"]
WINDOW = (0.13, 0.2)
NAMES = "Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 PO7 PO8 O1 Oz O2".split()

BUILTIN = mne.channels.get_builtin_montages()
MONTAGE = "colin27_1005" if "colin27_1005" in BUILTIN else "standard_1005"


def _info() -> mne.Info:
    info = mne.create_info(NAMES, 100.0, "eeg").set_montage(MONTAGE)
    info["bads"] = [BAD]
    return info


def _evoked(times_bad: float, seed: int = 0) -> mne.EvokedArray:
    t = np.arange(-0.1, 0.4, 0.01)
    amp = np.random.default_rng(seed).normal(0, 4e-6, len(NAMES))
    data = amp[:, None] * np.exp(-0.5 * ((t - 0.17) / 0.03) ** 2) + 5e-7 * np.sin(20 * t)
    data[NAMES.index(BAD)] *= times_bad
    return mne.EvokedArray(data, _info(), tmin=-0.1, nave=30, verbose=False)


def _two(b: float) -> dict[str, mne.EvokedArray]:
    return {"Face": _evoked(b, 1), "Car": _evoked(b, 2)}


def _tfr(b: float) -> mne.time_frequency.AverageTFRArray:
    data = np.random.default_rng(3).gamma(2.0, 1.0, (len(NAMES), 4, 20))
    data[NAMES.index(BAD)] *= b
    return mne.time_frequency.AverageTFRArray(_info(), data, np.arange(20) / 50, np.arange(4, 12, 2.0), nave=9)


def _people(b: float) -> np.ndarray:
    x = np.random.default_rng(4).normal(0, 2, (12, len(NAMES)))
    x[:, NAMES.index(BAD)] *= b
    return x


def _array(b: float) -> dict:
    ev = _evoked(b)
    return {"data": ev.data, "times": ev.times, "info": ev.info, "unit": "V"}


def _stat_matrix(b: float) -> tuple[np.ndarray, np.ndarray, mne.Info, np.ndarray]:
    ev = _evoked(b, 5)
    mat = ev.data * 1e6
    mask = np.zeros(mat.shape, dtype=bool)
    mask[NAMES.index(BAD), 10:20] = True
    mask[NAMES.index("PO7"), 15:25] = True
    return mat, ev.times, ev.info, mask


def _stats_topomap(b: float):
    mat, times, info, mask = _stat_matrix(b)
    return bp.stats.topomap(mat, info=info, times=times, windows=[(0.1, 0.2)], mask=mask)


def _stats_raster(b: float):
    mat, times, info, mask = _stat_matrix(b)
    return bp.stats.raster(mat, info=info, times=times, mask=mask)


def _stats_raster_topomap(b: float):
    mat, times, info, mask = _stat_matrix(b)
    return bp.stats.raster_topomap(mat, info=info, times=times, mask=mask, windows=[(0.1, 0.2)])


def _stats_cluster_mask(b: float):
    mat, times, info, mask = _stat_matrix(b)
    clusters = (mask.T,)
    pvals = np.array([0.01])
    return bp.stats.raster(mat, info=info, times=times, mask=(clusters, pvals))


FIGURES = {
    "waveform, eeg": lambda b: bp.erp.waveform(_two(b), picks="eeg", combine="mean"),
    "butterfly, eeg": lambda b: bp.erp.butterfly(_evoked(b), picks="eeg"),
    "gfp": lambda b: bp.erp.gfp(_two(b)),
    "butterfly_topomap": lambda b: bp.erp.butterfly_topomap(_evoked(b), times=[0.17]),
    "butterfly_topomap, eeg": lambda b: bp.erp.butterfly_topomap(_evoked(b), picks="eeg", times=[0.17]),
    "butterfly_topomap, peaks": lambda b: bp.erp.butterfly_topomap(_evoked(b)),
    "butterfly_topomap, array": lambda b: bp.erp.butterfly_topomap(**_array(b)),
    "waveform_topomap": lambda b: bp.erp.waveform_topomap(_two(b), picks=ROI, windows=WINDOW),
    "topomap, window": lambda b: bp.topo.topomap(_two(b), windows=WINDOW),
    "topomap, four windows": lambda b: bp.topo.topomap(_two(b), windows=[(k / 10, k / 10 + 0.08) for k in range(3)]),
    "inset": lambda b: bp.compose([bp.erp.waveform.panel(_two(b), picks=ROI, inset=WINDOW)]),
    "compose": lambda b: bp.compose(
        [bp.erp.waveform.panel(_two(b), picks=ROI), bp.topo.topomap.panel(_two(b), windows=WINDOW)]
    ),
    "templates": lambda b: bp.microstate.templates(_people(b)[:4], _info()),
    "templates, several": lambda b: bp.microstate.templates({3: _people(b)[:3], 4: _people(b)[:4]}, _info()),
    "templates_gfp": lambda b: bp.microstate.templates_gfp(
        {"K=3": _people(b)[:3], "K=4": _people(b)[:4]}, _evoked(b), windows=WINDOW
    ),
    "templates_butterfly_ribbon": lambda b: bp.microstate.templates_butterfly_ribbon(
        _people(b)[:4], _two(b), windows=WINDOW
    ),
    "tfr, mean": lambda b: bp.tfr.tfr(_tfr(b), combine="mean"),
    "stats.topomap": _stats_topomap,
    "stats.raster": _stats_raster,
    "stats.raster_topomap": _stats_raster_topomap,
    "stats.raster, cluster tuple": _stats_cluster_mask,
}


def _pixels(display) -> np.ndarray:
    display.fig.canvas.draw()
    return np.asarray(display.fig.canvas.buffer_rgba()).copy()


@pytest.mark.parametrize("name", FIGURES)
def test_values_of_a_bad_channel_do_not_change_the_figure(name):
    draw = FIGURES[name]
    np.testing.assert_array_equal(_pixels(draw(1.0)), _pixels(draw(50.0)))


@pytest.mark.parametrize("method", ["corners", "range", "markers", "ci", "hop"])
def test_values_of_a_bad_channel_do_not_change_uncertainty_maps(method):
    from brainplot._render.topo_uncertainty import draw

    figs = [draw(_people(b), info=_info(), method=method)[0] for b in (1.0, 50.0)]
    for fig in figs:
        fig.canvas.draw()
    one, fifty = (np.asarray(fig.canvas.buffer_rgba()) for fig in figs)
    np.testing.assert_array_equal(one, fifty)


def test_a_bad_channel_named_in_picks_stays_as_in_mne():
    ev = _evoked(1.0)
    ax = bp.erp.waveform(ev, picks=[BAD]).ax
    curve = next(ln for ln in ax.lines if len(ln.get_xdata()) == len(ev.times))
    np.testing.assert_allclose(curve.get_ydata(), ev.copy().pick([BAD]).data[0] * 1e6)


def test_only_bad_channels_is_an_error_that_says_so():
    ev = _evoked(1.0)
    ev.info["bads"] = list(NAMES)
    with pytest.raises(ValueError, match="marked bad"):
        bp.erp.butterfly_topomap(ev)
