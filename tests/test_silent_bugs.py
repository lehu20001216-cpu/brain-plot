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


# ---------------------------------------------------------------------------
# Stitch round 2: figures drawn wrong without a word
# ---------------------------------------------------------------------------


def _people(n=6, shift=5.0):
    """Face and Car of the same people, each with a level of their own at every channel."""
    rng = np.random.default_rng(3)
    own = [rng.normal(0, shift * 1e-6, (len(NAMES), 1)) for _ in range(n)]
    out = {}
    for c, name in enumerate(("Face", "Car")):
        out[name] = [_evoked(seed=20 * c + i, offset=float(c)) for i in range(n)]
        for ev, level in zip(out[name], own):
            ev.data = ev.data + level
    return out


def _band(ax):
    v = ax.collections[0].get_paths()[0].vertices
    return np.array([np.ptp(v[np.isclose(v[:, 0], x), 1]) for x in np.unique(v[:, 0])[1:-1]])


def test_within_changes_the_band_of_a_gfp_curve_and_not_the_curve():
    people = _people()
    plain, inside = (bp.erp.gfp(people, ci=0.95, within=w) for w in (False, True))
    for a, b in zip(plain.ax.lines[:2], inside.ax.lines[:2], strict=True):
        np.testing.assert_allclose(b.get_ydata(), a.get_ydata())
    assert _band(inside.ax).mean() < _band(plain.ax).mean()
    assert inside.caption().replace(" within subjects (Cousineau–Morey)", "") == plain.caption()


@pytest.mark.parametrize("picks", ["PO8", {"left": ["PO7", "O1"], "right": ["PO8", "O2"]}])
def test_within_leaves_the_paired_test_alone(picks):
    people = _people()
    plain, inside = (bp.erp.waveform(people, picks=picks, ci=0.95, stat_test="fdr", within=w) for w in (False, True))
    drawn = [[ax._brainplot_stats for ax in d.fig.axes if hasattr(ax, "_brainplot_stats")] for d in (plain, inside)]
    assert len(drawn[0]) == (1 if isinstance(picks, str) else 2)
    for a, b in zip(*drawn, strict=True):
        np.testing.assert_allclose(b["tvals"], a["tvals"])
        np.testing.assert_array_equal(b["sig_mask"], a["sig_mask"])
    assert _band(inside.ax).mean() < _band(plain.ax).mean()


def test_within_does_not_widen_the_interval_of_a_difference():
    people = _people()
    plain, inside = (bp.erp.difference(people, picks="PO8", ci=0.95, within=w) for w in (False, True))
    np.testing.assert_allclose(_band(inside.ax), _band(plain.ax))
    assert "Cousineau" not in inside.caption()


MIXED = ["O2", "Fz", "PO8", "Cz", "O1", "Pz", "PO7", "Oz"]  # not NAMES turned round, whose middle stays in place


def _statistic(names):
    """Channel x time t values and their mask: a frontal effect, rows in the order of ``names``."""
    vals = np.array([[6.0 if n == "Fz" else 1.0 + i / 10] * N_TIMES for i, n in enumerate(NAMES)])
    vals[:, :20] = 0.0
    vals = vals[[NAMES.index(n) for n in names]]
    return vals, vals > 5


@pytest.mark.parametrize("several", [False, True])
@pytest.mark.parametrize("bads", [[], ["O1"]])
def test_raster_topomap_puts_channels_by_name(bads, several):
    maps = []
    for names in (NAMES, MIXED):
        vals, mask = _statistic(names)
        if several:
            vals, mask = {"A - B": vals}, {"A - B": mask}
        options = {"info": _info(bads=bads), "ch_names": names, "mask": mask, "windows": (0.25, 0.4)}
        d = bp.stats.raster_topomap(vals, times=np.arange(N_TIMES) / SFREQ, **options)
        images = [np.ma.asarray(im.get_array(), float) for ax in d.fig.axes for im in ax.images]
        maps.append(next(np.ma.filled(im, np.nan) for im in images if im.shape[0] == im.shape[1]))
        shown = {t.get_text() for ax in d.fig.axes for t in ax.get_yticklabels()}
        assert "Fz" in shown and not shown & set(bads)
        if not several:  # the raster keeps the rows as they were given
            assert [t.get_text() for t in d.fig.axes[0].get_yticklabels()] == [n for n in names if n not in bads]
    np.testing.assert_allclose(*maps, atol=1e-6)


def test_raster_drops_the_bad_channel_by_name():
    vals, mask = _statistic(MIXED)
    d = bp.stats.raster(vals, times=np.arange(N_TIMES) / SFREQ, info=_info(bads=["O1"]), ch_names=MIXED, mask=mask)
    left = [n for n in MIXED if n != "O1"]
    assert [t.get_text() for t in d.ax.get_yticklabels()] == left
    np.testing.assert_allclose(d.ax._brainplot_source_data["values"], _statistic(left)[0])


def _outlined(ax):
    """The outline of the significant cells."""
    return sorted(np.round(p, 6).tolist() for c in ax.collections for path in c.get_paths() for p in path.vertices)


@pytest.mark.parametrize("method", ["fdr", "bonferroni"])
@pytest.mark.parametrize("kind", ["lists", "tensor", "tensor by name", "one list"])
def test_a_bad_channel_takes_no_part_in_the_correction(method, kind):
    good = [n for n in NAMES if n != "Oz"]
    rng = np.random.default_rng(0)
    a = rng.normal(0.0, 1.0, (12, len(NAMES), N_TIMES))
    a[:, 1, 20:30] += 1.0
    a[:, NAMES.index("Oz")] += 30.0
    b = rng.normal(0.0, 0.2, a.shape)
    times = TMIN + np.arange(N_TIMES) / SFREQ

    def drawn(names, bads):
        rows = [NAMES.index(n) for n in names]
        options = {"stat_method": method}
        if kind.startswith("tensor"):
            data = {"A": a[:, rows], "B": b[:, rows]}
            options |= {"times": times, "info": _info(NAMES if bads else good, bads)}
            options |= {"ch_names": names} if kind != "tensor" else {}
        else:
            lists = [[mne.EvokedArray(p * 1e-6, _info(names, bads), TMIN) for p in x[:, rows]] for x in (a, b)]
            data = lists[0] if kind == "one list" else dict(zip("AB", lists))
        d = bp.stats.raster(data, **options)
        shown = [t.get_text() for t in d.ax.get_yticklabels()]
        return shown, d.ax._brainplot_source_data["values"], _outlined(d.ax)

    names = MIXED if kind == "tensor by name" else NAMES
    with_bad, without = drawn(names, ["Oz"]), drawn([n for n in names if n != "Oz"], [])
    assert with_bad[0] == without[0]
    np.testing.assert_allclose(with_bad[1], without[1])
    assert with_bad[2] == without[2]


def test_statistic_maps_correct_over_the_good_channels():
    rng = np.random.default_rng(5)
    noise = rng.normal(0.0, 1.0, (2, 12, len(NAMES), N_TIMES))
    noise[0, :, 1, 30] += 2.0
    noise[0, :, NAMES.index("Oz")] += 50.0
    marks = []
    for drop in (False, True):
        now = {n: [mne.EvokedArray(p * 1e-6, _info(bads=["Oz"]), TMIN) for p in x] for n, x in zip("AB", noise)}
        for ev in (e for v in now.values() for e in v if drop):
            ev.drop_channels(["Oz"])
        d = bp.stats.topomap(now, windows=[(0.0, 0.3)], stat_method="fdr")
        marks.append(sorted(len(ln.get_xdata()) for ax in d.fig.axes for ln in ax.lines))
    assert marks[0] == marks[1]


@pytest.mark.parametrize("matrix_is", ["table", "array"])
def test_network_puts_the_edge_mask_by_name(matrix_is):
    pd = pytest.importorskip("pandas")
    m = pd.DataFrame(0.0, NAMES, NAMES)
    m.loc["Fz", "Cz"] = m.loc["Cz", "Fz"] = 0.9
    m.loc["Pz", "Oz"] = m.loc["Oz", "Pz"] = 0.8
    mask = m == 0.9

    def edges(matrix, edge_mask):
        from matplotlib.collections import LineCollection

        ax = bp.stats.network(matrix, info=_info(), edge_mask=edge_mask).ax
        lines = [c for c in ax.collections if isinstance(c, LineCollection)]
        return np.round([s for c in lines for s in c.get_segments()], 4).tolist()

    right = edges(m.to_numpy(), mask.to_numpy())
    assert len(right) == 1
    turned = mask.loc[MIXED, MIXED]
    if matrix_is == "array":
        assert edges(m.to_numpy(), turned) == right
        return
    assert edges(m.loc[MIXED, MIXED], turned) == right
    assert edges(m.loc[MIXED, MIXED], turned.to_numpy()) == right  # a plain mask stands as the matrix beside it
    assert edges(m.loc[MIXED, MIXED], mask) == right
    with pytest.raises(ValueError, match="edge_mask"):
        edges(m, mask.rename(index={"Fz": "Fpz"}, columns={"Fz": "Fpz"}))


def _reaction_times(missing=False):
    """The groups list the levels of density (and task) the other way round; ``missing``: the first has one only."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(1)
    rows = []
    for s in range(8):
        group = "HWM" if s < 4 else "LWM"
        turn = 1 if s < 4 else -1
        for dens in ["high", "low"][::turn]:
            if missing and s < 4 and dens == "low":
                continue
            for task in ["lit", "met"][::turn]:
                for rt in rng.normal(500 + 60 * (dens == "high") + 30 * (task == "met") + 200 * (s >= 4), 10, 12):
                    rows.append((f"S{s}", group, task, dens, rt, rt / 1000))
    return pd.DataFrame(rows, columns=["subject", "group", "task", "density", "RT", "ACC"])


def _hex(artist):
    from matplotlib.colors import to_hex

    colour = artist.get_color() if hasattr(artist, "get_color") else np.atleast_2d(artist.get_facecolor())[0]
    return to_hex(colour)


def _said(d):
    (key,) = d.fig.legends
    return {t.get_text(): _hex(h) for h, t in zip(key.legend_handles, key.get_texts())}


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("figure", ["ecdf", "histogram", "qq", "quantiles", "scatter"])
def test_a_level_has_one_colour_in_every_panel(figure, missing):
    options = {"quantiles": {"x": "task", "y": "RT"}, "scatter": {"x": "RT", "y": "ACC"}}.get(figure, {"x": "RT"})
    d = getattr(bp.behavior, figure)(_reaction_times(missing), hue="density", split="group", **options)
    said = _said(d)
    assert set(said) == {"high", "low"} and len(set(said.values())) == 2
    panels = [ax for ax in d.fig.axes if ax.lines or ax.collections or ax.patches]
    assert len(panels) == 2
    for ax in panels:
        named = {
            str(label): _hex(h[0] if hasattr(h, "patches") else h)
            for h, label in zip(*ax.get_legend_handles_labels())
            if str(label) in said
        }
        assert named == {k: said[k] for k in named}
    assert set(named) == set(said)


@pytest.mark.parametrize("missing", [False, True])
def test_measures_beside_a_split_keep_colours_order_and_scale(missing):
    d = bp.behavior.bar(_reaction_times(missing), x="task", y=["RT", "ACC"], hue="density", split="group")
    panels, said = [ax for ax in d.fig.axes if ax.patches], _said(d)
    assert set(said) == {"high", "low"}
    for left, right in (panels[:2], panels[2:]):
        assert left.get_ylim() == right.get_ylim()
        assert [t.get_text() for t in left.get_xticklabels()] == [t.get_text() for t in right.get_xticklabels()]
        lit = sorted((p for p in right.patches if p.get_x() < 0.5), key=lambda p: -p.get_height())
        assert [_hex(p) for p in lit] == [said["high"], said["low"]]


def test_negative_up_turns_the_waveforms_with_maps_inside():
    two = {"Face": _evoked(1), "Car": _evoked(2, offset=1.0)}
    options = {"picks": "PO8", "windows": (0.15, 0.25), "map_placement": "inset"}
    up = bp.erp.waveform_topomap(two, **options)
    with bp.theme(polarity="negative_up"):
        down = bp.erp.waveform_topomap(two, **options)
    assert "− up" in down.ax.get_ylabel()
    assert down.ax.yaxis_inverted() and not up.ax.yaxis_inverted()


@pytest.mark.parametrize("colors", [None, ["#111111", "#111111"]])
def test_panels_with_other_line_styles_keep_their_own_key(colors):
    two = {"Face": _evoked(1), "Car": _evoked(2)}
    panel = bp.erp.waveform.panel
    d = bp.compose(
        [panel(two, picks=p, colors=colors, linestyles=s) for p, s in (("PO7", ["-", "--"]), ("PO8", ["--", "-"]))]
    )
    keys = [*d.fig.legends, *(ax.get_legend() for ax in d.fig.axes if ax.get_legend() is not None)]
    said = [[(t.get_text(), h.get_linestyle()) for h, t in zip(k.legend_handles, k.get_texts())] for k in keys]
    assert sorted(said) == sorted([[("Face", "-"), ("Car", "--")], [("Face", "--"), ("Car", "-")]])


@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("differ", ["cmap", "map object", "quantity"])
def test_a_colour_bar_for_every_colour_map_and_quantity(differ, stacked):
    from matplotlib.colors import LinearSegmentedColormap

    options = {
        "cmap": [{"cmap": "viridis"}, {"cmap": "RdBu_r"}],
        "map object": [{"cmap": LinearSegmentedColormap.from_list("mine", c)} for c in (["w", "r"], ["w", "b"])],
        "quantity": [{"quantity": "Power"}, {"quantity": "Difference"}],
    }[differ]
    t, f = np.linspace(-0.1, 0.5, 20), np.arange(4.0, 12.0)
    power = np.outer(np.ones(8), np.sin(t * 10))

    def bars(looks):
        row = [bp.tfr.tfr.panel(power, times=t, freqs=f, unit="dB", vlim=(-2, 2), **o) for o in looks]
        d = bp.compose(*([p] for p in row)) if stacked else bp.compose(row)
        return sum(hasattr(ax, "_brainplot_cbar_quantity") for ax in d.fig.axes)

    assert bars(options) == 2
    if not stacked:
        assert bars([options[0], options[0]]) == 1


@pytest.mark.parametrize("placement", ["side", "below", "inset"])
def test_combo_windows_are_seconds_however_late(placement):
    ch = np.arange(1.0, len(NAMES) + 1)[:, None] * 1e-6
    t = np.arange(-1.0, 15.0, 1 / SFREQ)
    ev = mne.EvokedArray(ch * np.where(t > 1.0, 1.0, -1.0), _info(), tmin=-1.0)  # negative around 2 to 12 ms
    d = bp.erp.waveform_topomap(ev, picks="Cz", windows=(2.0, 12.0), map_placement=placement)
    images = [np.ma.asarray(im.get_array(), float) for ax in d.fig.axes for im in ax.images]
    head = next(im for im in images if im.ndim == 2 and im.shape[0] == im.shape[1])
    assert np.nanmean(np.ma.filled(head, np.nan)) > 0
    with pytest.raises(ValueError, match="in seconds"):
        bp.erp.waveform_topomap(_evoked(), picks="Cz", windows=(150, 190), map_placement=placement)
