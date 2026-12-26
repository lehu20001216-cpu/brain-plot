"""Figures drawn from the data alone, and what they choose by themselves."""

from __future__ import annotations

import inspect

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import pytest

import brainplot as bp
from brainplot._auto import OF_VALUES, auto_picks, auto_windows, table_roles

CHANNELS = ["Fp1", "Fp2", "F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "O2"]
TASKS, SND = ("Metaphor", "Literal", "Repetition"), ("High", "Low")


@pytest.fixture(autouse=True)
def _closed():
    yield
    plt.close("all")


def _evoked(peaks=((0.1, 3.0), (0.4, 6.0)), seed=0) -> mne.Evoked:
    info = mne.create_info(CHANNELS, 250.0, "eeg")
    times = np.arange(-50, 200) / 250.0
    rng = np.random.default_rng(seed)
    at = np.linspace(-1, 1, len(CHANNELS))[:, None]
    data = sum(a * at * np.exp(-(((times - t) / 0.03) ** 2)) for t, a in peaks) + 0.01 * rng.normal(
        size=(len(at), len(times))
    )
    evoked = mne.EvokedArray(1e-6 * data, info, tmin=times[0])
    return evoked.set_montage("fsaverage_1020")


def _table(conditions, groups=("HC",), n=3) -> pd.DataFrame:
    rows = [
        {"subject": f"sub-{g}{i}", "group": g, "condition": c, "evoked": _evoked(seed=100 * k + 10 * j + i)}
        for j, g in enumerate(groups)
        for i in range(n + j)
        for k, c in enumerate(conditions)
    ]
    return pd.DataFrame(rows)


CROSSED = [f"{t}/{s}" for t in TASKS for s in SND]
FIGURES = [bp.erp.waveform, bp.topo.topomap, bp.erp.waveform_topomap]


@pytest.mark.parametrize("figure", FIGURES)
@pytest.mark.parametrize(
    "table", [_table(["A"]), _table(["A", "B"]), _table(CROSSED, ("HC", "AD"))], ids=["one", "two", "2x3x2"]
)
def test_a_table_is_enough(figure, table, capsys):
    figure(table)
    assert "Chosen for you:" in capsys.readouterr().out


@pytest.mark.parametrize("figure", FIGURES)
@pytest.mark.parametrize("data", [_evoked(), {"A": _evoked(), "B": _evoked(seed=1)}], ids=["evoked", "dict"])
def test_averages_are_enough(figure, data):
    figure(data)


def test_no_factor_is_averaged_away(capsys):
    disp = bp.erp.waveform(_table(CROSSED, ("HC", "AD")))
    out = capsys.readouterr().out
    assert "hue='condition', split='group', picks=['Fz', 'Cz', 'Pz']" in out and out.count("Chosen") == 1
    panels = [ax for ax in disp.fig.axes if ax.lines]
    assert len(panels) == 6
    assert all(sum(not str(ln.get_label()).startswith("_") for ln in ax.lines) == 6 for ax in panels)
    titles = {t.get_text() for ax in panels for t in ax.texts} | {ax.get_title(loc="left") for ax in panels}
    titles |= {t.get_text() for t in disp.fig.texts}
    assert {"Fz, HC", "Pz, AD"} <= titles and not any("n = " in t for t in titles)


def test_one_axes_shows_one_electrode():
    _, ax = plt.subplots()
    bp.erp.waveform({"A": _evoked(), "B": _evoked(seed=1)}, ax=ax)
    assert "Pz" in {t.get_text() for t in ax.texts}


def test_an_argument_changes_only_itself(capsys):
    disp = bp.erp.waveform(_table(["A", "B"], ("HC", "AD")), picks="Cz")
    out = capsys.readouterr().out
    assert "picks" not in out and "split='group'" in out
    assert sum(bool(ax.lines) for ax in disp.fig.axes) == 2


def test_auto_is_the_default_and_can_be_written():
    assert inspect.signature(bp.erp.waveform).parameters["picks"].default == "auto"
    assert inspect.signature(bp.topo.topomap).parameters["windows"].default == "auto"
    assert inspect.signature(bp.behavior.points).parameters["hue"].default == "auto"
    bp.erp.waveform_topomap({"A": _evoked(), "B": _evoked(seed=1)}, picks="auto", windows="auto")


def test_windows_follow_the_peaks_not_the_end():
    assert [round(np.mean(w), 2) for w in auto_windows(_evoked())] == [0.1, 0.4]
    rising = _evoked()
    rising.data += 1e-6 * np.linspace(-1, 1, len(CHANNELS))[:, None] * np.clip(rising.times, 0, None) * 20
    assert all(stop < rising.times[-1] - 0.05 for _, stop in auto_windows(rising))


def test_without_midline_channels_the_strongest_is_shown():
    assert auto_picks(_evoked().pick(["F3", "C3", "O2"])) == ["O2"]
    bad = _evoked()
    bad.info["bads"] = ["Pz"]
    assert auto_picks(bad, one=True) == ["Cz"]


def test_windows_are_shaded_only_when_asked():
    data = {"A": _evoked(), "B": _evoked(seed=1)}
    plain = bp.erp.waveform(data, picks="Cz")
    marked = bp.erp.waveform(data, picks="Cz", mask_window=(0.35, 0.45), mask_title="N400")
    assert len(marked.ax.patches) == len(plain.ax.patches) + 1
    assert "N400" in {t.get_text() for t in marked.ax.texts}
    both = bp.erp.waveform_topomap(data, windows=(0.35, 0.45))
    waves = next(ax for ax in both.fig.axes if len(ax.lines) > 2)
    assert len(waves.patches) == len(plain.ax.patches)
    with pytest.raises(ValueError, match="mask_title= names"):
        bp.erp.waveform(data, picks="Cz", mask_title="N400")
    with pytest.warns(FutureWarning, match="mask_window"):
        bp.erp.waveform(data, picks="Cz", windows=(0.35, 0.45))


def _values() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        [
            {"subject": f"{wm}{i}", "WM": wm, "Task": t, "SND": s, "n_trials": 40, "RT_ms": rng.normal(600, 50)}
            for wm in ("high", "low")
            for i in range(5)
            for t in TASKS
            for s in SND
        ]
    )


def test_points_places_every_factor(capsys):
    disp = bp.behavior.points(_values())
    assert "x='Task', y='RT_ms', hue='SND', split='WM'" in capsys.readouterr().out
    texts = [t.get_text() for ax in [disp.fig, *disp.fig.axes] for t in ax.texts]
    assert not any("n = " in t for t in texts)


def test_points_names_what_it_leaves_out(capsys):
    bp.behavior.points(_values(), hue=False, split=False)
    assert "Not shown, averaged over: SND, WM." in capsys.readouterr().out


def test_points_of_one_condition_is_one_column():
    table = _values().query("WM == 'high' and Task == 'Literal' and SND == 'Low'")
    disp = bp.behavior.points(table)
    assert len(disp.ax.get_xticks()) == 1 and "n = 5" in str(disp.caption())


def test_table_roles_skips_a_column_that_repeats_another():
    table = _values().assign(WM_n=lambda d: d.WM.map({"high": "high (5)", "low": "low (5)"}))
    roles, unseen = table_roles(table, {}, "subject")
    assert roles["split"] == "WM" and not unseen


def test_one_window_is_the_higher_of_the_two_peaks():
    early = _evoked(((0.1, 6.0), (0.4, 5.0)))
    early.data += 1e-6 * np.linspace(-1, 1, len(CHANNELS))[:, None] * np.clip(early.times, 0, None) * 6  # late, higher
    ((start, stop),) = auto_windows(early, 1)
    assert start < 0.4 < stop


@pytest.mark.parametrize(("windows", "beside"), [(3, True), (4, False)])
def test_six_maps_stand_beside_the_waveform_and_more_below(windows, beside):
    spans = [(0.05 + 0.1 * i, 0.1 + 0.1 * i) for i in range(windows)]
    disp = bp.erp.waveform_topomap({"A": _evoked(), "B": _evoked(seed=1)}, windows=spans)
    disp.fig.canvas.draw()
    wave = next(ax for ax in disp.fig.axes if len(ax.lines) > 2 and ax.get_xlabel())
    maps = [ax for ax in disp.fig.axes if ax is not wave and not hasattr(ax, "_colorbar") and ax.collections]
    assert (min(ax.get_position().x0 for ax in maps) > wave.get_position().x1) == beside


@pytest.mark.parametrize("figure", [f for f in OF_VALUES if f != "quantiles"])
def test_tables_of_values_need_no_columns(figure, capsys):
    draw = getattr(bp.behavior, figure)
    draw(_values())
    out = capsys.readouterr().out
    assert "RT_ms" in out and "Not shown" not in out
    assert all(factor in out for factor in ("Task", "SND", "WM"))
    if figure != "interaction":
        draw(_values().query("WM == 'high' and SND == 'Low' and Task != 'Repetition'"))


def test_quantiles_need_trials():
    with pytest.raises(ValueError, match="single trials"):
        bp.behavior.quantiles(_values())
    trials = pd.concat([_values().assign(RT_ms=lambda d, i=i: d.RT_ms + 10 * i) for i in range(5)])
    bp.behavior.quantiles(trials)


def test_interaction_says_what_is_missing():
    with pytest.raises(ValueError, match="varies only in 'Task'"):
        bp.behavior.interaction(_values().query("WM == 'high' and SND == 'Low'"))


def test_difference_of_a_plain_table_is_taken(capsys):
    table = _table(["Face", "Car"])
    disp = bp.erp.difference(table, picks="Cz")
    assert "Drawn: Face − Car" in capsys.readouterr().out
    pairs = [table[table.condition == c].evoked for c in ("Face", "Car")]
    want = np.mean([1e6 * (a.get_data("Cz")[0] - b.get_data("Cz")[0]) for a, b in zip(*pairs)], axis=0)
    line = max(disp.ax.lines, key=lambda ln: len(ln.get_ydata()))
    assert np.allclose(line.get_ydata(), want)
    bp.erp.difference(_table(CROSSED, ("HC", "AD")))
    assert "Drawn: High − Low" in capsys.readouterr().out
    with pytest.raises(ValueError, match="Choose two"):
        bp.erp.difference(_table(["A", "B", "C"]))
    with pytest.warns(UserWarning, match="has to be a difference already"):
        bp.erp.difference(_table(["A"]))


def _epochs(seed=0) -> mne.EpochsArray:
    ev = _evoked(seed=seed)
    noise = 1e-6 * np.random.default_rng(seed).normal(size=(12, *ev.data.shape))
    return mne.EpochsArray(ev.data + noise, ev.info, tmin=ev.times[0], verbose=False)


def _power(seed=0):
    return _epochs(seed).compute_tfr("morlet", freqs=np.arange(6.0, 30.0, 4), n_cycles=2, average=True, verbose=False)


TWO = {"A": 0, "B": 1}
SIX = {c: i for i, c in enumerate(CROSSED)}


@pytest.mark.slow
@pytest.mark.parametrize("names", [TWO, SIX], ids=["two", "six"])
def test_every_condition_is_drawn(names):
    n = len(names)
    trials, power = {k: _epochs(i) for k, i in names.items()}, {k: _power(i) for k, i in names.items()}
    averages = {k: _evoked(seed=i) for k, i in names.items()}
    assert len(bp.erp.butterfly_topomap(averages).axes) == n
    assert len(bp.tfr.tfr_topomap(power).axes) == n
    images = [ax for ax in bp.erp.erpimage_waveform(trials).fig.axes if ax.images and not hasattr(ax, "_colorbar")]
    assert len(images) == n and len({ax.images[0].get_clim() for ax in images}) == 1
    bp.tfr.tfr(power)
    bp.tfr.waveform_tfr(averages, power)
    spectra = {k: v.compute_psd(verbose=False) for k, v in trials.items()}
    assert sum(not str(ln.get_label()).startswith("_") for ln in bp.tfr.psd(spectra).ax.lines) == n


def test_moments_and_scales_are_shared():
    disp = bp.erp.butterfly_topomap({"A": _evoked(), "B": _evoked(((0.1, 1.0), (0.3, 9.0)))})
    assert len({ax.get_ylim() for ax in disp.axes}) == 1
    bars = [ax._colorbar.mappable.get_clim() for ax in disp.fig.axes if hasattr(ax, "_colorbar")]
    assert len(set(bars)) == 1


def test_three_factors_get_a_panel_each():
    disp = bp.erp.butterfly(_table(CROSSED, ("HC", "AD")))
    assert sum(len(ax.lines) > 5 for ax in disp.fig.axes) == 12


def test_waveform_and_power_show_the_same_electrode():
    evoked, power = _evoked(), _power()
    both = bp.tfr.waveform_tfr(evoked, power)
    alone = bp.tfr.tfr(power, picks="Pz")
    mesh = [next(c for ax in d.fig.axes for c in ax.collections if c.get_array() is not None) for d in (both, alone)]
    assert np.allclose(*(m.get_array() for m in mesh))


def test_electrode_of_power_without_the_midline_is_the_strongest():
    power = _power().pick(["F3", "C3", "O2"])
    power._data = np.ones_like(power.data)
    power._data[1] += np.linspace(0, 5, power.data.shape[-1])
    assert auto_picks(power) == ["C3"]


def test_no_band_and_no_sample_size_unless_asked():
    spectrum = _epochs().compute_psd(verbose=False)
    assert not bp.tfr.psd(spectrum).ax.collections
    assert bp.tfr.psd(spectrum, ci="se").ax.collections
    states = np.zeros((4, 50), int)
    states[:, 25:] = 1
    disp = bp.microstate.ribbon(states, times=np.arange(50) / 100, by="subject", groups=["HC", "HC", "AD", "AD"])
    assert [t.get_text() for t in disp.ax.get_yticklabels()] == ["HC", "AD"]


def test_figure_too_high_for_a_page_warns():
    with pytest.warns(UserWarning, match="a page holds 240"):
        bp.erp.butterfly_topomap({f"C{i}": _evoked(seed=i) for i in range(8)})


@pytest.mark.parametrize("figure", ["timecourse", "raster"])
def test_shading_has_one_name(figure):
    t, values = np.arange(50) / 100, np.random.default_rng(0).normal(size=(5, 50))
    more = {"ch_names": list("abcde")} if figure == "raster" else {}
    draw = getattr(bp.stats, figure)
    draw(values, times=t, mask_window=(0.1, 0.2), **more)
    with pytest.warns(FutureWarning, match="mask_window"):
        draw(values, times=t, windows=(0.1, 0.2), **more)
