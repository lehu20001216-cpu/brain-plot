"""Figures that draw with their own defaults: every setting of every part shows, and nothing is accepted in vain."""

import functools
import inspect

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import mne
from test_parts import SAMPLE, STYLE_SAMPLE, differs
from test_parts import settings as single_settings

import brainplot as bp
from brainplot._namespace import FIGURES
from brainplot._parts import AS_DRAWN, OLD_ARGS, flat_names
from brainplot._signature import entry

T = np.linspace(-0.2, 0.6, 41)
NAMES = ["Fp1", "Fp2", "F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "O2"]
LATE = T > 0.3


def rng():
    return np.random.default_rng(0)


def info():
    out = mne.create_info(NAMES, 50.0, "eeg")
    out.set_montage("biosemi64")
    return out


def curves(shift=0.0):
    return {n: rng().normal(size=(8, T.size)) + i + shift for i, n in enumerate("AB")}


def table():
    r = rng()
    return pd.DataFrame(
        [{"sub": s, "cond": c, "y": 5 + i + r.normal(), "x": r.normal()} for s in range(12) for i, c in enumerate("AB")]
    )


def outliers():
    df = table()
    df.loc[[0, 1], "y"] = 20.0
    return df


def link_matrix():
    m = rng().normal(size=(13, 13))
    return m + m.T


STATES = np.repeat(["S1", "S2", "S3", "S2"], [10, 11, 10, 10])
SUBJECTS = np.stack([np.roll(STATES, k) for k in range(6)])
CHANNELS = rng().normal(size=(13, T.size))
MASK = np.zeros((4, 5), bool)
MASK[1:3, 2:4] = True
FIX = pd.DataFrame({"x": [100, 400, 700], "y": [100, 300, 500], "duration": [200, 400, 800]})
SACCADES = pd.DataFrame({"amplitude": np.r_[1:9], "velocity": 80.0 * np.r_[1:9] ** 0.6, "cond": list("AB") * 4})
SACCADES.loc[SACCADES.cond == "B", "velocity"] *= 1.4
LOOKS = {n: rng().uniform(0.2, 0.5 + 0.2 * i, (8, T.size)) for i, n in enumerate("AB")}
BY = dict(x="cond", y="y")
HALF = ["first"] * 12 + ["second"] * 12  # box and bar have a key only with a second factor
IMAGE = rng().normal(size=(6, T.size))
FREQS = np.arange(4.0, 10.0)
IMAGE_MASK = np.zeros(IMAGE.shape, bool)
IMAGE_MASK[1:3, 20:30] = True

DRAW = {
    "difference": lambda **k: bp.erp.difference(
        curves(), times=T, mask=LATE, windows=[(0.1, 0.2, "N170")], **{"ci": 0.95, **k}
    ),
    "gfp": lambda **k: bp.erp.gfp(curves(5.0), times=T, mask=LATE, **{"ci": 0.95, **k}),
    "timecourse": lambda **k: bp.stats.timecourse(curves(), times=T, mask=LATE, **{"ci": 0.95, **k}),
    "tanova": lambda **k: bp.microstate.tanova(curves(), times=T, mask=LATE, baseline=0.0, **{"ci": 0.95, **k}),
    "quantiles": lambda **k: bp.behavior.quantiles(curves(), times=np.arange(41), mask=LATE, **{"ci": 0.95, **k}),
    "butterfly": lambda **k: bp.erp.butterfly(CHANNELS, times=T, unit="uV", show_gfp=True, **k),
    "microstate.gfp": lambda **k: bp.microstate.gfp(
        CHANNELS, times=T, unit="uV", labels=STATES, show_dividers=True, gev=0.8, **k
    ),
    "erpimage": lambda **k: bp.erp.erpimage(
        rng().normal(size=(20, T.size)), times=T, unit="uV", sort_by=np.linspace(0.1, 0.5, 20), **k
    ),
    "tfr": lambda **k: bp.tfr.tfr(IMAGE, times=T, freqs=FREQS, mask=IMAGE_MASK, **k),
    "psd": lambda **k: bp.tfr.psd(
        np.arange(2.0, 40),
        1 + rng().random((2, 38)),
        ci=np.full((2, 38), 0.1),
        labels=["A", "B"],
        bands=True,
        unit="µV²/Hz",
        **k,
    ),
    "psd fit": lambda **k: bp.tfr.psd(
        np.arange(2.0, 40),
        {n: 10 / np.arange(2.0, 40) + rng().random(38) * (i + 1) for i, n in enumerate("AB")},
        aperiodic=True,
        **k,
    ),
    "raincloud": lambda **k: bp.behavior.raincloud(table(), **BY, **k),
    "box": lambda **k: bp.behavior.box(outliers(), **BY, **k),
    "box by hue": lambda **k: bp.behavior.box(outliers().assign(half=HALF), hue="half", **BY, **k),
    "violin": lambda **k: bp.behavior.violin(table(), **BY, **k),
    "bar": lambda **k: bp.behavior.bar(table(), **BY, **k),
    "bar by hue": lambda **k: bp.behavior.bar(table().assign(half=HALF), hue="half", **BY, **k),
    "paired": lambda **k: bp.behavior.paired(table(), annotate_stats=True, **BY, **k),
    "histogram": lambda **k: bp.behavior.histogram(table(), x="y", hue="cond", **k),
    "ecdf": lambda **k: bp.behavior.ecdf(table(), x="y", hue="cond", **k),
    "qq": lambda **k: bp.behavior.qq(table(), x="y", **k),
    "scatter": lambda **k: bp.stats.scatter(table(), x="x", y="y", hue="cond", annotate_stats=True, **k),
    "forest": lambda **k: bp.stats.forest({"effect": [0.2, 0.5], "ci": [0.1, 0.2]}, **k),
    "heatmap": lambda **k: bp.stats.heatmap(rng().normal(size=(4, 5)), mask=MASK, **k),
    "sweep": lambda **k: bp.stats.sweep(
        {n: rng().random((6, 5)) for n in "AB"}, x=[2, 3, 4, 5, 6], threshold=0.5, **{"ci": "sd", "mark": 4, **k}
    ),
    "null": lambda **k: bp.stats.null(rng().exponential(size=300), observed=4.0, **k),
    "raster": lambda **k: bp.stats.raster(IMAGE, times=T, ch_names=NAMES[:6], mask=IMAGE_MASK, **k),
    "connectivity": lambda **k: bp.stats.connectivity(link_matrix(), **k),
    "connectogram": lambda **k: bp.stats.connectogram(link_matrix(), top_k=12, **k),
    "network": lambda **k: bp.stats.network(link_matrix(), info=info(), n_edges=8, **k),
    "decoding": lambda **k: bp.decoding.decoding(
        T,
        0.5 + rng().random((2, 41)) / 5,
        ci=np.full((2, 41), 0.02),
        mask=np.stack([LATE, LATE]),
        labels=["A", "B"],
        **k,
    ),
    "generalization": lambda **k: bp.decoding.generalization(T, 0.5 + rng().random((41, 41)) / 5, **k),
    "confusion": lambda **k: bp.decoding.confusion([[0.8, 0.2], [0.3, 0.7]], labels=["A", "B"], **k),
    "ribbon": lambda **k: bp.microstate.ribbon(STATES, times=T, **k),
    "ribbon rows": lambda **k: bp.microstate.ribbon(SUBJECTS, times=T, by="subject", groups=list("aaabbb"), **k),
    "share": lambda **k: bp.microstate.share(SUBJECTS, times=T, **k),
    "coverage": lambda **k: bp.microstate.coverage(STATES, **k),
    "transitions": lambda **k: bp.microstate.transitions(STATES, **k),
    "templates": lambda **k: bp.microstate.templates(CHANNELS[:, :3].T, info(), **k),
    "envelope": lambda **k: bp.source.envelope(CHANNELS, times=T, **k),
    "traces": lambda **k: bp.source.traces(CHANNELS[:3], times=T, **k),
    "scanpath": lambda **k: bp.eye.scanpath(FIX, screen=(800, 600), areas={"Text": (50, 50, 300, 200)}, **k),
    "fixations": lambda **k: bp.eye.fixations(FIX, screen=(800, 600), areas={"Text": (50, 50, 300, 200)}, **k),
    "position": lambda **k: bp.eye.position(CHANNELS[:2], times=T, saccades=[(0.1, 0.2)], **k),
    "saccades": lambda **k: bp.eye.saccades(SACCADES, hue="cond", **k),
    "pupil": lambda **k: bp.eye.pupil(curves(), times=T, mask=LATE, **{"ci": 0.95, **k}),
    "looks": lambda **k: bp.eye.looks(LOOKS, times=T, mask=LATE, chance=0.4, **{"ci": 0.95, **k}),
    "slice": lambda **k: bp.source.slice(rng().normal(size=(12, 14)), **k),
}


def evoked(shift=0.0):
    return mne.EvokedArray((CHANNELS + shift) * 1e-6, info(), tmin=T[0])


def ica_sources():
    epochs = mne.EpochsArray(rng().normal(size=(30, 13, T.size)) * 1e-6, info(), tmin=T[0], verbose="error")
    return mne.preprocessing.ICA(3, max_iter=20, random_state=0, verbose="error").fit(epochs, verbose="error"), epochs


TFR3 = rng().normal(size=(13, 6, T.size))
CENTERS = CHANNELS[:, :3].T
COMBINED = {
    "butterfly_topomap": lambda **k: bp.erp.butterfly_topomap(evoked(), times=[0.1, 0.3], **k),
    "tfr_topomap": lambda **k: bp.tfr.tfr_topomap(
        TFR3, times=T, freqs=FREQS, info=info(), timefreqs=[(0.1, 5.0), (0.2, 0.4, 6.0, 8.0)], **k
    ),
    "erpimage_waveform": lambda **k: bp.erp.erpimage_waveform(
        rng().normal(size=(20, T.size)),
        times=T,
        unit="uV",
        sort_by=np.linspace(0.1, 0.5, 20),
        erp_split="extremes",
        ci="se",
        **k,
    ),
    "waveform_tfr": lambda **k: bp.tfr.waveform_tfr(
        {"A": evoked(), "B": evoked(1.0)},
        mne.time_frequency.AverageTFRArray(info(), TFR3, T, FREQS, nave=1),
        picks=["Cz"],
        windows=[(0.1, 0.2, "P1")],
        **k,
    ),
    "waveform_topomap_bar": lambda **k: bp.erp.waveform_topomap_bar(
        {"A": [evoked(), evoked(0.2)], "B": [evoked(1.0), evoked(1.2)]},
        picks=["Cz"],
        windows=[(0.1, 0.2, "P1")],
        **k,
    ),
    "raster_topomap": lambda **k: bp.stats.raster_topomap(
        CHANNELS, times=T, ch_names=NAMES, info=info(), mask=np.abs(CHANNELS) > 1.0, **k
    ),
    "topomap_waveform": lambda **k: bp.stats.topomap_waveform(
        (CHANNELS.T, [np.outer(T > 0.3, np.arange(13) < 8)], [0.01], np.zeros(200)),
        {n: [evoked(i * CHANNELS[:, :1] + 0.1 * s) for s in range(4)] for i, n in enumerate("AB")},
        ci=0.95,
        **k,
    ),
    "envelope_waveform": lambda **k: bp.source.envelope_waveform(
        mne.SourceEstimate(np.abs(CHANNELS), [np.arange(7), np.arange(6)], T[0], T[1] - T[0]),
        evoked(),
        picks=["Cz"],
        **k,
    ),
    "templates_butterfly_ribbon": lambda **k: bp.microstate.templates_butterfly_ribbon(
        CENTERS, {"A": evoked(), "B": evoked(1.0)}, windows=(-0.2, 0.6), **k
    ),
    "templates_gfp": lambda **k: bp.microstate.templates_gfp({"Run 1": CENTERS, "Run 2": CENTERS[::-1]}, evoked(), **k),
    "tanova_gfp_topomap": lambda **k: bp.microstate.tanova_gfp_topomap(
        {"A − B": T**2}, {"A": evoked(), "B": evoked(1.0)}, windows=[(0.1, 0.2), (0.3, 0.4)], mask=LATE, **k
    ),
    "topomap_erpimage_psd_variance": lambda **k: bp.ica.topomap_erpimage_psd_variance(*ica_sources(), **k),
}
DRAW |= COMBINED
VARIANTS = {"psd fit": "psd", "ribbon rows": "ribbon", "box by hue": "box", "bar by hue": "bar"}
# drawn by one layout of the figure only
ABSENT = {
    "psd": {"fit"},
    "box": {"legend"},
    "bar": {"legend"},
    "psd fit": {"window", "window_name"},
    "ribbon": {"divider", "legend"},
    "ribbon rows": {"state", "name"},
    "gfp": {"state", "divider"},
    "microstate.gfp": {"band", "zero_line", "significance"},
    "raster": {"event_line"},
    "heatmap": {"colorbar"},  # the values are in the cells; with cax= there is one
    "confusion": {"colorbar"},
    "transitions": {"colorbar"},  # with more than eight states
    "waveform_tfr": {"band", "significance", "legend_loc"},
    "waveform_topomap_bar": {"band", "window", "window_name", "significance", "sensor", "legend_loc", "name_loc"},
    "envelope_waveform": {"band_edge_width", "window", "window_name", "significance"},
    "tanova_gfp_topomap": {"sensor", "band", "zero_line", "name_loc"}
    | {f"significance_{p}" for p in ("edge_color", "edge_width", "size", "marker")},  # those of electrodes
    "raster_topomap": {"sensor", "event_line"}  # the window of its one map stands beside the letter
    | {f"name{p}" for p in ("", "_size", "_color", "_weight", "_italic", "_loc")}
    | {f"significance_{p}" for p in ("edge_color", "edge_width", "size", "marker")},
    "templates_butterfly_ribbon": {"legend", "stat_text"},  # the named maps are the key
    "templates_gfp": {"legend", "divider", "event_line"},
    "topomap_waveform": {"legend_loc", "significance"}
    | {f"{n}{p}" for n in ("name", "window_name") for p in ("", "_size", "_color", "_weight", "_italic", "_loc")},
    "topomap_erpimage_psd_variance": {
        *("sensor", "significance", "name", "overlay", "band", "fit", "window", "window_name", "legend")
    },
}


# a second value, for figures whose own default is the first one
OTHER = {"alpha": (0.2,), "style": ("-",), "weight": ("normal",), "loc": ("lower left",), "ncol": (2,)}


def pixels(d):
    d.fig.set_dpi(100)
    d.fig.canvas.draw()
    return np.asarray(d.fig.canvas.buffer_rgba()).copy()


@functools.cache
def plain(name):
    return pixels(DRAW[name]())


def settings(name):
    for arg, (part, prop) in flat_names(VARIANTS.get(name, name)).items():
        if arg == "image" and "topomap" in name:  # a map without its surface is refused
            continue
        if not {part, arg} & ABSENT.get(name, set()):
            yield arg, (False,) if prop is None else (({**SAMPLE, "loc": "upper right"})[prop], *OTHER.get(prop, ()))


# drawn in some combined figure as another kind of object than in the single figures
DRAWN_OTHERWISE = {"band", "link", "mark", "sensor"}


def tried(name):
    """All settings of a single figure. Of a combined one, whose panels are single figures: each part hidden, all properties of
    the parts DRAWN_OTHERWISE, and one property of each other part, another one in the next figure."""
    if name not in COMBINED:
        yield from settings(name)
        return
    parts, flat = {}, flat_names(name)
    for arg, values in settings(name):
        part, prop = flat[arg]
        if prop is None or part in DRAWN_OTHERWISE:
            yield arg, values
        else:
            parts.setdefault(part, []).append((arg, values))
    turn = list(COMBINED).index(name)
    yield from (found[turn % len(found)] for found in parts.values())


def test_every_property_is_tried_somewhere():
    def properties(names, of):
        return {flat_names(VARIANTS.get(n, n))[arg] for n in names for arg, _ in of(n)}

    alone = {(part, next(iter(look)) if look else None) for _, part, look in single_settings()}
    assert properties(COMBINED, settings) <= properties(DRAW, tried) | alone


def test_every_figure_is_covered():
    assert set(DRAW) - set(VARIANTS) >= set(AS_DRAWN)
    combined = {entry(d, n) for d in FIGURES for n in FIGURES[d] if "_" in n}
    assert combined == {*COMBINED, "waveform_topomap"}


@pytest.mark.slow
@pytest.mark.parametrize("name", DRAW)
def test_every_setting_shows(name):
    unseen = []
    for arg, values in tried(name):
        if not any(differs(plain(name), pixels(DRAW[name](**{arg: value}))) for value in values):
            unseen.append(arg)
    assert not unseen


@pytest.mark.slow
@pytest.mark.parametrize("name", DRAW)
def test_every_style_argument_shows_or_is_refused(name):
    unseen = []
    for key, value in STYLE_SAMPLE.items():
        try:
            if not differs(plain(name), pixels(DRAW[name](**{key: value}))):
                unseen.append(key)
        except (TypeError, ValueError) as exc:
            assert key in str(exc)
    assert unseen == (["accessible"] if name == "ribbon rows" else [])  # hatching is for one wide row


@pytest.mark.parametrize(
    "draw,mine",
    [(getattr(getattr(bp, d), n), entry(d, n)) for d in FIGURES for n in FIGURES[d] if entry(d, n)],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_signature_and_help_list_every_argument(draw, mine):
    known = inspect.signature(draw).parameters
    flat = flat_names(mine)
    assert "style_kwargs" in known and not {*flat, *OLD_ARGS} & set(known)
    assert all(part in draw.__doc__ for part, _ in flat.values())
