"""Calls that used to draw a wrong or misleading figure without a word, each beside the call that must still draw."""

from __future__ import annotations

from types import SimpleNamespace
import warnings

import matplotlib
import mne
import numpy as np
import pandas as pd
import pytest

import brainplot as bp

RNG = np.random.default_rng(0)
T = np.linspace(-0.2, 0.8, 101)
FREQS = np.arange(1.0, 41.0)
POWER = 50.0 / FREQS


def _texts(d):
    return " ".join(t.get_text() for t in d.fig.findobj(matplotlib.text.Text))


def _y(d):
    return d.ax.lines[0].get_ydata()


# ---------------------------------------------------------------- source


def _values_at(time, times=(-0.2, 0.0, 0.4, 2.0)):
    from brainplot._render.source_3d import _extract_stc_hemi_values

    times = np.array(times)
    data = np.tile(np.arange(times.size, dtype=float), (4, 1))
    stc = SimpleNamespace(vertices=[np.arange(2), np.arange(2)], data=data, times=times)
    return _extract_stc_hemi_values(stc, time=time)[0]["lh"][0]


def test_cortex_time_outside_the_data():
    with pytest.raises(ValueError, match="did you mean 0.4"):
        _values_at(400)
    with pytest.raises(ValueError, match="outside the data"):
        _values_at(-1.0)
    assert _values_at(0.4) == 2 and _values_at(2.0) == 3
    assert _values_at(0.4, times=(0.4,)) == 0


def _volume():
    g = np.indices((15, 18, 15)).astype(float)
    vol = 8 * np.exp(-((g[0] - 5) ** 2 + (g[1] - 7) ** 2 + (g[2] - 8) ** 2) / 4)
    aff = np.diag([12.0, 12.0, 12.0, 1.0])
    aff[:3, 3] = (-87, -120, -70)
    return vol, aff


@pytest.mark.parametrize("draw", [bp.source.ortho, bp.source.glassbrain])
def test_volume_without_a_position(draw):
    pytest.importorskip("nilearn")
    vol, aff = _volume()
    with pytest.raises(ValueError, match="affine="):
        draw(vol)
    draw(vol, affine=aff).close()


def test_glassbrain_of_negative_values_is_not_blank():
    pytest.importorskip("nilearn")
    vol, aff = _volume()
    up, down = bp.source.glassbrain(vol, affine=aff), bp.source.glassbrain(-vol, affine=aff)
    shown = [[im.get_array() for ax in d.fig.axes for im in ax.images] for d in (up, down)]
    assert len(shown[0]) == len(shown[1]) and all(np.ma.allclose(a, b) for a, b in zip(*shown))
    assert up.caption() is None and "absolute" in down.caption().lower()


# ---------------------------------------------------------------- stats


def _info():
    info = mne.create_info(["Fp1", "Fp2", "Cz", "Pz", "Oz"], 100.0, "eeg")
    return info.set_montage("biosemi64")


def test_stats_topomap_without_a_test_draws_no_conclusion():
    t = RNG.normal(size=(5, T.size))
    how = {"times": T, "info": _info(), "windows": [(0.1, 0.2)]}
    assert "significant" not in _texts(bp.stats.topomap(t, **how))
    assert "No significant" in _texts(bp.stats.topomap(t, mask=np.zeros_like(t, dtype=bool), **how))


def test_null_says_what_it_shows():
    signed = RNG.normal(size=500)
    two = bp.stats.null(signed, observed=-1.8)
    assert "cluster" not in _texts(two) and "Absolute" in two.ax.get_xlabel()
    up = bp.stats.null(signed, observed=1.8, tail=1)
    assert up.ax.get_xlim()[0] < 0 and "Absolute" not in up.ax.get_xlabel()
    down = bp.stats.null(signed, observed=-1.8, tail=-1)
    for d, value in (
        (two, np.mean(np.abs(signed) >= 1.8)),
        (up, np.mean(signed >= 1.8)),
        (down, np.mean(signed <= -1.8)),
    ):
        assert f"{value:.3f}"[1:] in _texts(d)
    assert "Absolute" not in bp.stats.null(np.abs(signed), observed=1.8).ax.get_xlabel()
    with pytest.raises(ValueError, match="tail"):
        bp.stats.null(signed, observed=1.0, tail=2)


@pytest.mark.parametrize("kind", [dict, pd.DataFrame])
def test_forest_reads_both_ends_of_the_interval(kind):
    d = bp.stats.forest(kind({"effect": [-1.0, 0.5], "ci_low": [-2.0, 0.4], "ci_high": [-0.5, 1.0]}))
    segments = d.ax.collections[0].get_segments()
    assert np.allclose([s[:, 0] for s in segments], [[-2.0, -0.5], [0.4, 1.0]])
    for bad, match in (
        ({"effect": [1.0], "ci_low": [0.5]}, "ci_high"),
        ({"effect": [1.0], "ci_low": [1.2], "ci_high": [2.0]}, "around"),
        ({"effect": [1.0], "ci_lower": [0.5], "ci_upper": [2.0]}, "ci_lower"),
    ):
        with pytest.raises(ValueError, match=match):
            bp.stats.forest(kind(bad))


# ---------------------------------------------------------------- spectrum


def test_psd_unit_and_values_go_together():
    db = 10 * np.log10(POWER)
    d = bp.tfr.psd(POWER, freqs=FREQS, unit="µV²/Hz")
    assert np.allclose(_y(d), db) and d.ax.get_ylabel() == "PSD (dB re 1 µV²/Hz)"
    d = bp.tfr.psd(POWER, freqs=FREQS, unit="µV²/Hz", db=False)
    assert np.allclose(_y(d), POWER) and d.ax.get_ylabel() == "PSD (µV²/Hz)"
    d = bp.tfr.psd(db - 30, freqs=FREQS, unit="dB")
    assert np.allclose(_y(d), db - 30)


def test_psd_is_not_taken_for_power_or_db_by_its_sign():
    positive_db = 10 * np.log10(POWER) + 40
    with pytest.raises(ValueError, match="unit="):
        bp.tfr.psd(positive_db, freqs=FREQS)
    with pytest.raises(ValueError, match="db=False"):
        bp.tfr.psd(positive_db, freqs=FREQS, unit="dB")
    assert np.allclose(_y(bp.tfr.psd(positive_db, freqs=FREQS, unit="dB", db=False)), positive_db)
    with pytest.raises(ValueError, match="negative"):
        bp.tfr.psd(positive_db - 60, freqs=FREQS, db=True)


@pytest.mark.parametrize(
    "power_unit,stored",
    [("dB", 10 * np.log10(POWER)), ("power", POWER), ("V^2/Hz", POWER * 1e-12)],
)
def test_loaded_spectrum_keeps_its_scale(power_unit, stored):
    from brainplot._readers.schema import AnalysisBundle, PhysicalUnits, Provenance

    b = AnalysisBundle(
        data=stored[None, :, None],
        ch_names=["Pz"],
        times_ms=np.array([0.0]),
        freqs_hz=FREQS,
        units=PhysicalUnits(voltage_unit="uV", time_unit="ms", coord_unit="m", power_unit=power_unit),
        aux={"measure": "psd", "psd_2d": stored[None]},
        provenance=Provenance("x", "tfr", [], [], [], False),
    )
    d = bp.tfr.psd(b)
    assert np.allclose(_y(d), 10 * np.log10(POWER)) and d.ax.get_ylabel() == "PSD (dB re 1 µV²/Hz)"
    own = 120 if power_unit == "V^2/Hz" else 0
    assert np.allclose(_y(bp.plot(b, kind="psd")), 10 * np.log10(POWER) - own)


# ---------------------------------------------------------------- behaviour


def _table(who="code"):
    rt = RNG.normal(700, 80, 24)
    rows = {who: np.repeat(np.arange(12), 2), "type": ["met", "lit"] * 12, "RT": rt}
    return pd.DataFrame(rows).sort_values("RT", ignore_index=True)


@pytest.mark.parametrize("more", [{}, {"annotate_stats": True}])
def test_paired_does_not_join_strangers(more):
    df = _table()
    with pytest.raises(ValueError, match="subject="):
        bp.behavior.paired(df, x="type", y="RT", **more)
    d = bp.behavior.paired(df, x="type", y="RT", subject="code", **more)
    wide = df.pivot(index="code", columns="type", values="RT")
    drawn = {tuple(np.sort(line.get_ydata())) for line in d.parts["link"]}
    assert drawn == {tuple(np.sort(row)) for row in wide.to_numpy()}
    assert "one subject" in d.caption()


def test_paired_still_takes_arrays_in_the_same_order_and_numbered_conditions():
    a = RNG.normal(size=8)
    assert len(bp.behavior.paired({"A": a, "B": a + 1}).parts["link"]) == 8
    df = _table("sub")
    df["type"] = df["type"].map({"met": 1, "lit": 2})
    assert len(bp.behavior.paired(df, x="type", y="RT").parts["link"]) == 12


@pytest.mark.parametrize("draw", [bp.behavior.histogram, bp.behavior.ecdf, bp.behavior.qq])
def test_distribution_of_a_wide_table_asks_which_column(draw):
    wide = pd.DataFrame({"sub": range(20), "met": RNG.normal(800, 50, 20), "lit": RNG.normal(700, 50, 20)})
    with pytest.raises(ValueError, match="x="):
        draw(wide)
    asked, only = draw(wide, x="met"), draw(wide[["sub", "met"]])
    assert np.allclose(asked.ax.dataLim.bounds, only.ax.dataLim.bounds)


# ---------------------------------------------------------------- decoding


def test_confusion_checks_its_rows():
    good = np.array([[0.58, 0.42], [0.47, 0.53]])
    bp.decoding.confusion(good).close()
    bp.decoding.confusion([[0.33, 0.33, 0.33], [0, 0, 0], [0.2, 0.3, 0.5]]).close()  # rounded; a class without trials
    with pytest.raises(ValueError, match="transposed"):
        bp.decoding.confusion(good.T)
    with pytest.raises(ValueError, match="negative"):
        bp.decoding.confusion([[0.8, 0.2], [-0.25, 1.0]])
    with pytest.raises(ValueError, match="add up to"):
        bp.decoding.confusion(good / 2)


def test_decoding_people_are_not_curves():
    auc = RNG.normal(0.55, 0.03, (9, T.size))
    with pytest.raises(ValueError, match="ci=0.95"):
        bp.decoding.decoding(auc, times=T)
    assert len(bp.decoding.decoding(auc, times=T, ci=0.95).parts["line"]) == 1
    assert len(bp.decoding.decoding(auc[:2], times=T, labels=["A", "B"]).parts["line"]) == 2
    assert len(bp.decoding.decoding({"A": auc, "B": auc}, times=T).parts["line"]) == 2


# ---------------------------------------------------------------- ica


@pytest.fixture(scope="module")
def ica_and_epochs():
    data = RNG.normal(size=(20, 5, 200)) * 1e-5
    epochs = mne.EpochsArray(data, _info(), tmin=-0.5, verbose="error")
    ica = mne.preprocessing.ICA(3, max_iter=200, random_state=0, verbose="error")
    return ica.fit(epochs, verbose="error"), epochs


@pytest.mark.filterwarnings("ignore")
def test_ica_sheet_options_reach_the_right_panel(ica_and_epochs):
    draw = bp.ica.topomap_erpimage_psd_variance
    plain, cut = draw(*ica_and_epochs), draw(*ica_and_epochs, xlim=(-0.1, 0.4))
    assert plain.fig.axes[0].get_xlim() == cut.fig.axes[0].get_xlim()
    assert any(np.allclose(ax.get_xlim(), (-0.1, 0.4)) for ax in cut.fig.axes)
    with pytest.raises(ValueError, match="one component"):
        draw(*ica_and_epochs, picks=[0, 1, 2])
    draw(*ica_and_epochs, picks=[1]).close()
    with pytest.raises(ValueError, match="ylim"):
        draw(*ica_and_epochs, ylim=(0, 1))


# ---------------------------------------------------------------- erp


def test_gfp_needs_two_channels():
    ev = mne.EvokedArray(RNG.normal(size=(5, 50)) * 1e-6, _info())
    with pytest.raises(ValueError, match="at least two"):
        bp.erp.gfp({"met": ev.copy().pick(["Pz"])})
    with pytest.raises(ValueError, match="at least two"):
        bp.erp.gfp({"met": [ev.copy().pick(["Pz"])] * 3})
    bp.erp.gfp({"met": ev}).close()
    bp.erp.gfp({"met": np.ones((1, T.size))}, times=T, unit="uV").close()  # the GFP of one person


@pytest.mark.parametrize("draw", [bp.erp.erpimage, bp.erp.waveform, bp.erp.gfp, bp.erp.butterfly])
def test_microvolts_called_volts(draw):
    uv = RNG.normal(size=(6, T.size)) * 5
    with pytest.raises(ValueError, match="unit="):
        draw(uv, times=T, unit="V")
    draw(uv * 1e-6, times=T, unit="V").close()


# ---------------------------------------------------------------- microstates


LABELS = np.array([[0, 0, -1, 1, 1, 0], [1, 1, 1, -1, 0, 0]])


def test_unlabelled_samples_are_no_state():
    d = bp.microstate.coverage(LABELS[0])
    assert [t.get_text() for t in d.ax.get_xticklabels()] == ["0", "1"]
    assert np.allclose([b.get_height() for b in d.parts["bar"]], [60, 40])
    assert "17%" in d.caption()


def test_no_transition_across_an_unlabelled_gap():
    d = bp.microstate.transitions([0, 0, -1, 1, 1, 0])
    assert np.allclose(d.ax.images[0].get_array(), [[1, 0], [0.5, 0.5]])


def test_share_counts_everybody():
    d = bp.microstate.share(LABELS, times=np.arange(6) / 100)
    assert "-1" not in _texts(d) and "17%" in d.caption()
    top = d.parts["state"][-1].get_paths()[0].vertices
    assert np.isclose(top[np.isclose(top[:, 0], 0.02), 1].max(), 50)


def test_unlabelled_samples_stay_blank_in_the_ribbon():
    d = bp.microstate.ribbon(LABELS, by="subject", times=np.arange(6) / 100)
    assert np.ma.count_masked(d.ax.images[0].get_array()) == 2
    assert len(bp.microstate.ribbon(LABELS[0], times=np.arange(6) / 100).parts["state"]) == 3


# ---------------------------------------------------------------- pyplot


def _width_px(path):
    import matplotlib.pyplot as plt

    image = plt.imread(path)
    return image.shape[1], bool((image[..., :3] == 1).all())


def test_plt_savefig_saves_the_figure_just_drawn(tmp_path):
    import matplotlib.pyplot as plt

    plt.close("all")
    a, b = RNG.normal(size=20), RNG.normal(size=20)
    bp.behavior.box({"A": a, "B": b})  # not kept by the caller
    plt.savefig(tmp_path / "one.png", dpi=100)
    assert not _width_px(tmp_path / "one.png")[1]

    whole = bp.compose([bp.behavior.box.panel({"A": a, "B": b}), bp.behavior.histogram.panel(a)])
    plt.savefig(tmp_path / "two.png", dpi=100)
    assert abs(_width_px(tmp_path / "two.png")[0] - 100 * whole.fig.get_figwidth()) <= 1
    assert plt.get_fignums() == []

    fig, ax = plt.subplots(figsize=(3, 3))  # the caller's own figure comes first
    plt.savefig(tmp_path / "own.png", dpi=100)
    assert _width_px(tmp_path / "own.png")[0] == 300
    plt.close("all")

    whole.close()
    plt.savefig(tmp_path / "none.png")
    assert _width_px(tmp_path / "none.png")[1]  # nothing left to save: pyplot does what it always did
    plt.close("all")


# ---------------------------------------------------------------- reminders & hints


@pytest.mark.parametrize("draw", [bp.behavior.raincloud, bp.behavior.box, bp.behavior.violin])
def test_distribution_by_group_warns_on_repeated_subject_rows(draw):
    df = pd.DataFrame(
        {
            "subject": np.repeat(["s1", "s2", "s3"], 4),
            "condition": ["A", "A", "B", "B"] * 3,
            "rt": RNG.normal(600, 50, 12),
        }
    )
    with pytest.warns(UserWarning, match=r"groupby\(") as caught:
        d = draw(df, x="condition", y="rt")
    assert "single rows" in str(caught[0].message).lower()
    assert "single rows" in (d.caption() or "").lower() and "groupby" not in d.caption()
    d.close()

    # People numbered from 1 in each group are different people, not repeats.
    per_group = pd.DataFrame(
        {
            "group": np.repeat(["HC", "AD"], 6),
            "subject": [1, 1, 2, 2, 3, 3] * 2,
            "condition": ["A", "B"] * 6,
            "rt": RNG.normal(600, 50, 12),
        }
    )
    import warnings

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        d2 = draw(per_group, x="condition", y="rt")
    assert not any("single rows" in str(w.message).lower() for w in rec)
    d2.close()


def test_bar_ylim_without_zero_warns_and_ci_matches_caption():
    a = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
    b = np.array([12.0, 13.0, 14.0, 15.0, 16.0])
    for lim in ((8, 18), (18, 8)):
        with pytest.warns(UserWarning, match="bar lengths"):
            d = bp.behavior.bar({"A": a, "B": b}, ylim=lim)
        assert "bar lengths" in (d.caption() or "").lower()
        d.close()

    d_se = bp.behavior.bar({"A": a, "B": b}, ci="se")
    assert "SE" in d_se.caption() and "95%" not in d_se.caption()
    err_segs = next(c for c in d_se.ax.collections if hasattr(c, "get_segments")).get_segments()
    expected_se = np.std(a, ddof=1) / np.sqrt(len(a))
    assert np.isclose(err_segs[0][1, 1] - err_segs[0][0, 1], 2 * expected_se)
    d_se.close()

    d_90 = bp.behavior.bar({"A": a, "B": b}, ci=0.9)
    assert "90%" in d_90.caption() and "95%" not in d_90.caption()
    d_90.close()


def test_scatter_warns_and_notes_dropped_rows():
    df = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0, 5.0], "b": [2.0, np.nan, 3.0, 4.0, 5.0]})
    with pytest.warns(UserWarning, match="2 of 5"):
        d = bp.stats.scatter(df, x="a", y="b")
    assert "2 of 5" in (d.caption() or "")
    d.close()

    clean = df.dropna()
    import warnings

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        d_clean = bp.stats.scatter(clean, x="a", y="b")
    assert not rec and d_clean.caption() is None
    d_clean.close()


def test_tanova_warns_on_p_values():
    tan = bp.datasets.n170_microstates()["tanova"]
    times = tan["times"]
    for key in ("face_car_p", "scrambled_p"):
        with pytest.warns(UserWarning, match="p values"):
            d = bp.microstate.tanova({key: tan[key]}, times=times)
        assert "p values" in (d.caption() or "").lower()
        d.close()

    import warnings

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        d_diss = bp.microstate.tanova({"face_car": tan["face_car"], "scrambled": tan["scrambled"]}, times=times)
    assert not any("p values" in str(w.message).lower() for w in rec)
    d_diss.close()


def test_raster_topomap_rejects_ms_times_and_empty_window():
    t = RNG.normal(size=(5, T.size))
    with pytest.raises(ValueError, match="milliseconds"):
        bp.stats.raster_topomap(t, times=T * 1000, info=_info())
    with pytest.raises(ValueError, match="no samples"):
        bp.stats.raster_topomap(t, times=T, info=_info(), windows=(5.0, 6.0))


def test_hue_hint_names_split():
    df = pd.DataFrame({"condition": ["A", "B"] * 6, "group": ["HC", "AD"] * 6, "rt": RNG.normal(600, 50, 12)})
    with pytest.raises(ValueError, match="split="):
        bp.behavior.violin(df, x="condition", y="rt", hue="group")


def test_read_evokeds_accepts_single_file(tmp_path):
    ev = mne.EvokedArray(RNG.normal(size=(5, 50)) * 1e-6, _info(), comment="Target")
    sub_dir = tmp_path / "sub-99"
    sub_dir.mkdir()
    path = sub_dir / "sub-07-ave.fif"
    ev.save(path, verbose="error")
    table = bp.read_evokeds(path)
    assert list(table["subject"]) == ["sub-07"]
    plain = tmp_path / "demo-ave.fif"
    ev.save(plain, verbose="error")
    table2 = bp.read_evokeds(plain)
    assert list(table2["subject"]) == ["demo"]


# ---------------------------------------------------------------- signatures


@pytest.mark.parametrize(
    "domain,name",
    [
        ("stats", "topomap"),
        ("source", "cortex"),
        ("source", "ortho"),
        ("source", "glassbrain"),
    ],
)
def test_four_figures_have_real_signatures_and_help(domain, name):
    import inspect

    fn = getattr(getattr(bp, domain), name)
    params = inspect.signature(fn).parameters
    assert "args" not in params
    for hidden in ("stat_res", "active", "post_opts", "renderer"):
        assert hidden not in params
    for outer in ("title", "caption", "save", "size_mm"):
        assert outer in params
    doc = inspect.getdoc(fn) or ""
    for p_name, p in params.items():
        if p.kind is inspect.Parameter.VAR_KEYWORD:
            continue
        assert p_name in doc, f"{domain}.{name} docstring missing {p_name!r}"


def test_stats_topomap_refuses_misspelt_argument():
    t = RNG.normal(size=(5, T.size))
    with pytest.raises(TypeError, match="wndows"):
        bp.stats.topomap(t, times=T, info=_info(), wndows=[(0.1, 0.2)])


def test_nearest_hint_never_suggests_rejected_word():
    ev = bp.datasets.n170_average()["Face"]
    with pytest.raises(TypeError) as exc:
        bp.erp.butterfly_topomap(ev, window_name="N170")
    assert "did you mean 'window_name'" not in str(exc.value)


def test_nested_evoked_dict_explains_one_level_deep():
    ev = bp.datasets.n170_average()["Face"]
    nested = {"HWM": {"met": [ev], "lit": [ev]}}
    with pytest.raises(ValueError, match="one level deep") as exc:
        bp.erp.waveform(nested, picks="Pz")
    assert "split=" in str(exc.value)
    with pytest.raises(ValueError, match="one level deep"):
        bp.erp.difference(nested, picks="Pz")


def test_erpimage_transposed_matrix_suggests_transpose():
    times = np.linspace(-0.2, 0.6, 81)
    mat_wrong = RNG.normal(size=(81, 10))
    with pytest.raises(ValueError, match=r"data\.T"):
        bp.erp.erpimage(mat_wrong, times=times, unit="uV")


def test_topomap_window_holds_no_sample_suggests_seconds():
    ev = bp.datasets.n170_average()["Face"]
    with pytest.raises(ValueError, match="Times are in seconds"):
        bp.topo.topomap(ev, windows=[(300, 500)])


def test_microstate_labels_orientation_reminder():
    labels_t = np.array([["S1", "S2"]] * 10, dtype=object)
    times = np.array([0.0, 0.1])
    with pytest.warns(UserWarning, match="more rows than columns"):
        bp.microstate.share(labels_t, times=times).close()
    with pytest.warns(UserWarning, match="more rows than columns"):
        bp.microstate.coverage(labels_t).close()
    with pytest.warns(UserWarning, match="more rows than columns"):
        bp.microstate.transitions(labels_t).close()


def test_microstate_transitions_matrix_and_self_transitions():
    mat = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]])
    d = bp.microstate.transitions(mat, state_order=["A", "B", "C"])
    assert "diagonal" in (d.caption() or "").lower()
    d.close()

    d_no = bp.microstate.transitions(mat, state_order=["A", "B", "C"], self_transitions=False)
    img = np.asarray(d_no.ax.images[-1].get_array())
    assert np.allclose(np.diag(img), 0.0)
    assert np.allclose(img.sum(axis=1), 1.0)
    assert "removed" in (d_no.caption() or "").lower()
    d_no.close()

    # 3-D stack averaged
    d3 = bp.microstate.transitions(np.stack([mat, mat], axis=0), self_transitions=False)
    assert np.allclose(np.diag(d3.ax.images[-1].get_array()), 0.0)
    d3.close()

    bad = np.array([[0.5, 0.2], [0.1, 0.1]])
    with pytest.raises(ValueError, match="add up to 1"):
        bp.microstate.transitions(bad)

    seq = ["S1", "S1", "S2", "S2", "S1", "S2"]
    d_seq = bp.microstate.transitions(seq, self_transitions=False)
    assert np.allclose(np.diag(d_seq.ax.images[-1].get_array()), 0.0)
    d_seq.close()


def test_behavior_text_y_and_swapped_hint():
    df = pd.DataFrame({"rt": RNG.normal(500, 50, 10), "cond": ["met", "lit"] * 5})
    with pytest.raises(ValueError, match="swapped"):
        bp.behavior.raincloud(df, x="rt", y="cond")


def test_palette_dict_names_colors():
    ev = bp.datasets.n170_average()["Face"]
    with pytest.raises(ValueError, match="colors="):
        bp.erp.waveform({"Face": ev}, picks="Pz", palette={"Face": "#112233"})


def test_behavior_ylim_reminds_hidden_values():
    df = pd.DataFrame({"cond": ["A"] * 5 + ["B"] * 5, "rt": [1.0, 2.0, 3.0, 4.0, 100.0] * 2})
    with pytest.warns(UserWarning, match=r"2 of 10 values lie outside ylim"):
        d = bp.behavior.points(df, x="cond", y="rt", ylim=(0, 10))
    assert "2 of 10 values lie outside ylim" in (d.caption() or "")
    d.close()


def test_paired_subject_reminds_other_people_column():
    df = pd.DataFrame(
        {
            "subject": [f"s{i}" for i in range(1, 7)] * 2,
            "WM": ["low", "low", "low", "high", "high", "high"] * 2,
            "cond": ["A"] * 6 + ["B"] * 6,
            "rt": RNG.normal(500, 30, 12),
        }
    )
    with pytest.warns(UserWarning, match="subject"):
        d = bp.behavior.paired(df, x="cond", y="rt", subject="WM")
    assert "WM" in (d.caption() or "")
    d.close()


def test_distribution_refuses_tall_2d_array():
    arr = RNG.normal(size=(20, 2))
    for name in ("ecdf", "histogram", "qq"):
        with pytest.raises(ValueError, match=r"data\.T"):
            getattr(bp.stats, name)(arr)


def test_colors_accepts_plain_hyphen_for_unicode_minus():
    evokeds = bp.datasets.n170_average()
    two = {"met": evokeds["Face"], "lit": evokeds["Car"]}
    d = bp.erp.difference(two, picks="Pz", colors={"met - lit": "#1f4e9c"})
    assert d.ax.lines[0].get_color() == "#1f4e9c"
    d.close()


def _small_tfr():
    info = _info()
    times = np.linspace(-0.2, 0.6, 41)
    freqs = np.array([4.0, 8.0, 12.0, 20.0])
    data = RNG.normal(size=(len(info.ch_names), len(freqs), len(times)))
    return mne.time_frequency.AverageTFRArray(info, data, times, freqs)


def test_waveform_tfr_swapped_and_ica_evoked_errors():
    ev = bp.datasets.n170_average()["Face"]
    tfr = _small_tfr()
    with pytest.raises(TypeError, match="swap the two arguments"):
        bp.tfr.waveform_tfr(tfr, ev)

    ica = bp.datasets.n170_ica()
    with pytest.raises(TypeError, match="Epochs"):
        bp.ica.topomap_erpimage_psd_variance(ica, ev)


def test_tfr_averages_named_picks():
    tfr = _small_tfr()
    picks = tfr.ch_names[:2]
    d = bp.tfr.tfr(tfr, picks=picks)
    assert all(ch in (d.caption() or "") for ch in picks)
    d.close()


def test_connectogram_no_subplots_adjust_warning():
    import warnings

    mat = np.array([[0.0, 0.5, 0.2], [0.5, 0.0, 0.4], [0.2, 0.4, 0.0]])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        d = bp.stats.connectogram(mat)
    assert not any("subplots_adjust" in str(w.message) for w in rec)
    d.close()


def test_read_evokeds_counts_files_when_not_named(tmp_path, capsys):
    ev = mne.EvokedArray(RNG.normal(size=(5, 50)) * 1e-6, _info(), comment="Target")
    ev.save(tmp_path / "study-ave.fif", verbose="error")
    bp.read_evokeds(tmp_path)
    out = capsys.readouterr().out
    assert "1 file;" in out and "people" not in out


# ---------------------------------------------------------------- Commit 3: what the figure tells


def test_spread_behavior_captions_and_help():
    df = pd.DataFrame({"cond": ["A"] * 10 + ["B"] * 10, "rt": RNG.normal(500, 40, 20)})
    for kind, word in (("raincloud", "median"), ("box", "whisker"), ("violin", "density")):
        d = getattr(bp.behavior, kind)(df, x="cond", y="rt")
        cap = (d.caption() or "").lower()
        assert word in cap and "n = 10" in cap
        assert "every error bar is the 95% ci" not in (getattr(bp.behavior, kind).__doc__ or "").lower()
        d.close()


def test_behavior_hue_caption_says_colours():
    df = pd.DataFrame({"cond": ["A", "B"] * 10, "SND": ["low", "high"] * 10, "rt": RNG.normal(500, 40, 20)})
    for kind in ("points", "interaction"):
        d = getattr(bp.behavior, kind)(df, x="cond", y="rt", hue="SND")
        assert "Colours: SND." in (d.caption() or "")
        assert d.ax.get_legend() is not None and d.ax.get_legend().get_title().get_text() == ""
        d.close()


def test_distribution_series_name_used_as_axis_label():
    s = pd.Series(RNG.normal(500, 40, 30), name="Reaction time (ms)")
    for name in ("histogram", "ecdf"):
        d = getattr(bp.behavior, name)(s)
        assert d.ax.get_xlabel() == "Reaction time (ms)"
        d.close()
    d_qq = bp.behavior.qq(s)
    assert "Reaction time (ms)" in d_qq.ax.get_ylabel()
    d_qq.close()


def test_heatmap_skips_numbers_when_cells_too_small():
    big = RNG.normal(size=(63, 63))
    d = bp.stats.heatmap(big)
    assert len(d.parts.get("value", ())) == 0
    d.close()

    small = RNG.normal(size=(4, 4))
    d_small = bp.stats.heatmap(small)
    assert len(d_small.parts.get("value", ())) == 16
    d_small.close()

    d_force = bp.stats.heatmap(RNG.normal(size=(12, 12)), annotate=True)
    assert len(d_force.parts.get("value", ())) == 144
    d_force.close()


def test_neuro_slice_nifti_shows_lr_and_coord():
    nib = pytest.importorskip("nibabel")
    vol = RNG.normal(size=(10, 12, 14))
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    img = nib.Nifti1Image(vol, affine)
    d = bp.source.slice(img, axis=2, slice_index=6)
    assert "z = 12 mm" in d.ax.get_title()
    texts = {t.get_text() for t in d.ax.texts}
    assert {"L", "R"} <= texts
    d.close()

    d_arr = bp.source.slice(vol, axis=2, slice_index=6)
    assert "mm" not in d_arr.ax.get_title()
    assert not ({"L", "R"} & {t.get_text() for t in d_arr.ax.texts})
    d_arr.close()


def test_envelope_waveform_uses_shared_time_span_or_refuses():
    info = _info()
    ev = mne.EvokedArray(RNG.normal(size=(5, 101)) * 1e-6, info, tmin=-0.2)
    stc_overlap = mne.SourceEstimate(
        np.abs(RNG.normal(size=(4, 151))), [np.arange(2), np.arange(2)], tmin=-1.0, tstep=0.02
    )
    d = bp.source.envelope_waveform(stc_overlap, ev, picks="Cz")
    assert "shared time span" in (d.caption() or "").lower()
    for ax_i in d.fig.axes:
        if not hasattr(ax_i, "_colorbar"):
            lo, hi = ax_i.get_xlim()
            assert np.isclose(lo, -0.2, atol=0.05) and np.isclose(hi, 0.8, atol=0.05)
    d.close()

    stc_disjoint = mne.SourceEstimate(
        np.abs(RNG.normal(size=(4, 21))), [np.arange(2), np.arange(2)], tmin=2.0, tstep=0.02
    )
    with pytest.raises(ValueError, match="no shared time span"):
        bp.source.envelope_waveform(stc_disjoint, ev, picks="Cz")


def test_tfr_topomap_auto_peak_avoids_outer_border():
    tfr = _small_tfr()
    times = np.linspace(-0.2, 1.2, 71)
    freqs = np.linspace(4.0, 40.0, 37)
    data = np.zeros((len(tfr.ch_names), len(freqs), len(times)))
    data[:, 0, -1] = 100.0  # strong spike right at border (4 Hz, 1200 ms)
    data[:, 10, 30] = 50.0
    mne.time_frequency.AverageTFRArray(tfr.info, data, times, freqs)
    from brainplot._render.spectral import _normalize_timefreqs

    pts = _normalize_timefreqs(None, times, freqs, np.nanmean(data, axis=0))
    for _, t0, _, f0, _ in pts:
        assert t0 < times[-1] and f0 > freqs[0]


def test_ica_properties_caption_lists_both_scales():
    ica = bp.datasets.n170_ica()
    epochs, _ = bp.datasets.n170_trials()
    d = bp.ica.topomap_erpimage_psd_variance(ica, epochs, picks=0)
    cap = d.caption() or ""
    assert "Topomap colour scale:" in cap and "epoch activity colour scale:" in cap
    d.close()


def test_decoding_help_matches_signature():
    import inspect

    params = list(inspect.signature(bp.decoding.decoding).parameters)
    assert params[:2] == ["data", "scores"]
    doc = inspect.getdoc(bp.decoding.decoding) or ""
    assert "data :" in doc and "scores :" in doc


def test_forest_accepts_labels_and_reminds_unused():
    data = {
        "effect": [0.2, 0.5, -0.1],
        "labels": ["A", "B", "C"],
        "ci_low": [0.0, 0.2, -0.3],
        "ci_high": [0.4, 0.8, 0.1],
        "extra_col": [1, 2, 3],
    }
    with pytest.warns(UserWarning, match="extra_col"):
        d = bp.stats.forest(data)
    assert [t.get_text() for t in d.ax.get_yticklabels()] == ["A", "B", "C"]
    d.close()


def test_quantiles_ready_arrays_label_value():
    times = np.arange(10, 100, 10)
    d = bp.behavior.quantiles({"A": RNG.normal(500, 20, (5, 9))}, times=times)
    assert d.ax.get_ylabel() == "Value"
    d.close()


def test_glassbrain_negative_map_warns_about_abs():
    nib = pytest.importorskip("nibabel")
    nilearn = pytest.importorskip("nilearn")  # noqa: F841
    vol = -np.abs(RNG.normal(size=(10, 10, 10))) - 0.1
    img = nib.Nifti1Image(vol, np.diag([2.0, 2.0, 2.0, 1.0]))
    with pytest.warns(UserWarning, match="plot_abs=False"):
        d = bp.source.glassbrain(img)
    assert "plot_abs=False" in (d.caption() or "")
    d.close()


def test_large_heatmap_without_numbers_has_a_colour_key():
    d = bp.stats.heatmap(RNG.normal(size=(63, 63)))
    assert len(d.fig.axes) == 2
    d.fig.canvas.draw()
    boxes = [t.get_window_extent() for t in d.ax.get_xticklabels()]
    assert all(a.x1 < b.x0 for a, b in zip(boxes, boxes[1:]))
    d.close()
    d = bp.stats.heatmap(RNG.normal(size=(4, 4)))
    assert len(d.fig.axes) == 1  # the numbers are the key
    d.close()


def test_ylim_on_a_box_plot_counts_no_values():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bp.behavior.box({"a": np.r_[RNG.normal(size=20), 50.0]}, ylim=(-3, 3)).close()


# ---------------------------------------------------------------- found by the third newcomer
def test_paired_refuses_unequal_groups_and_a_single_one():
    with pytest.raises(ValueError, match=r"59 \(met\), 58 \(lit\).*np.nan"):
        bp.behavior.paired({"met": RNG.normal(size=59), "lit": RNG.normal(size=58)})
    with pytest.raises(ValueError, match="two or more conditions"):
        bp.behavior.paired({"met": RNG.normal(size=59)})


def test_paired_keeps_people_together_when_values_are_missing():
    a = RNG.normal(size=8)
    b = a + 1
    a[0], b[3] = np.nan, np.nan
    d = bp.behavior.paired({"A": a, "B": b})
    steps = [np.diff(line.get_ydata())[0] for line in d.parts["link"]]
    np.testing.assert_allclose(steps, np.ones(6))
    d.close()


@pytest.mark.parametrize("draw", [bp.stats.topomap, bp.stats.raster])
def test_cluster_windows_in_ms_are_refused(draw):
    info = mne.create_info(["Fz", "Cz", "Pz", "Oz", "C3", "C4"], 100.0, "eeg").set_montage("spherical_1020")
    values = RNG.normal(size=(6, len(T)))
    draw(values, times=T, info=info, windows=[(0.3, 0.5)]).close()
    with pytest.raises(ValueError, match=r"holds no sample.*\(0.3, 0.5\)"):
        draw(values, times=T, info=info, windows=[(300, 500)])


@pytest.mark.parametrize(
    "times, said",
    [
        (np.linspace(-0.2, 1.0, 9), "stats.timecourse"),
        (np.arange(0.1, 1.0, 0.1), "by 100"),
        (np.arange(9) * 100, "800"),
    ],
)
def test_quantiles_refuses_what_is_not_a_percentile(times, said):
    with pytest.raises(ValueError, match=said):
        bp.behavior.quantiles({"A": RNG.normal(size=(5, 9))}, times=times)


def _states(polarity_free):
    """A recording that goes back and forth between two maps, or between each map and its opposite."""
    info = mne.create_info(["Fz", "Cz", "Pz", "Oz", "C3", "C4"], 100.0, "eeg").set_montage("spherical_1020")
    maps = np.array([[1.0, 1, 0, -2, 0, 0], [0, 0, 0, 0, 2.0, -2]])
    sign = np.repeat([1, -1, -1, -1] if polarity_free else [1, 1, 1, 1], 20)
    data = (maps[np.repeat([0, 1, 0, 1], 20)] * sign[:, None]).T * 1e-6
    return {"K2": maps}, mne.EvokedArray(data, info)


@pytest.mark.parametrize("draw", [bp.microstate.templates_gfp, bp.microstate.templates_butterfly_ribbon])
def test_low_fit_from_opposite_maps_names_polarity(draw):
    maps, evoked = _states(polarity_free=True)
    recording = evoked if draw is bp.microstate.templates_gfp else {"K2": evoked}
    with pytest.warns(UserWarning, match="polarity='insensitive'"):
        d = draw(maps, recording, windows=(0, 0.8))
    assert "polarity='insensitive'" in d.caption()
    d.close()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="The templates explain little")
        draw(maps, recording, windows=(0, 0.8), polarity="insensitive").close()
        maps, evoked = _states(polarity_free=False)
        recording = evoked if draw is bp.microstate.templates_gfp else {"K2": evoked}
        draw(maps, recording, windows=(0, 0.8)).close()


def test_unknown_arguments_name_only_what_the_figure_takes():
    maps, evoked = _states(polarity_free=False)
    for word in ("state", "states"):
        with pytest.raises(TypeError, match="use labels="):
            bp.microstate.gfp(evoked, **{word: ["a"] * 80})
    with pytest.raises(TypeError, match="True or False"):
        bp.erp.butterfly(evoked, line=[1, 2])
    for draw, args, own in (
        (bp.erp.butterfly, (evoked,), "line_color="),
        (bp.stats.null, (RNG.normal(size=50),), "bar_color="),
        (bp.microstate.templates_gfp, (maps, evoked), "state_color="),
    ):
        with pytest.raises(TypeError, match=f"its colours are set by .*{own}"):
            draw(*args, colors=["red"])


def _raw_power():
    import mne

    times, freqs = np.linspace(-0.2, 0.6, 81), np.arange(5.0, 30.0)
    power = 1.0 + 0.5 * np.sin(np.outer(freqs, times + 1.0)) ** 2 + (times > 0.1)
    info = mne.create_info(["Pz"], 100.0, "eeg")
    return power, times, freqs, mne.time_frequency.AverageTFRArray(info, power[None], times, freqs)


def _drawn(d):
    return np.asarray(d.fig.axes[0].collections[0].get_array())


def test_a_baseline_that_is_not_applied_is_refused():
    power, times, freqs, tfr = _raw_power()
    look = dict(baseline=(-0.2, 0), mode="logratio")
    with_zero = power.copy()
    with_zero[0, -1] = 0.0
    with pytest.raises(ValueError, match="above 0"):
        bp.tfr.tfr(with_zero, times=times, freqs=freqs, **look)
    done = tfr.copy().apply_baseline((-0.2, 0), mode="ratio", verbose="ERROR")
    with pytest.raises(ValueError, match="already"):
        bp.tfr.tfr(done, picks="Pz", **look)
    with pytest.raises(ValueError, match="already"):  # the second of two conditions
        bp.tfr.tfr_topomap({"A": tfr, "B": done}, picks="Pz", timefreqs=[(0.3, 10)], **look)
    bp.tfr.tfr(done, picks="Pz")


def test_decibels_are_ten_times_the_log_ratio():
    power, times, freqs, tfr = _raw_power()
    look = dict(baseline=(-0.2, 0), mode="logratio")
    for data in ((power, dict(times=times, freqs=freqs)), (tfr, dict(picks="Pz"))):
        ratio, db = (bp.tfr.tfr(data[0], **data[1], **look, **unit) for unit in ({}, {"unit": "dB"}))
        np.testing.assert_allclose(_drawn(db), 10 * _drawn(ratio))
    with pytest.raises(ValueError, match="dB"):
        bp.tfr.tfr(power, times=times, freqs=freqs, baseline=(-0.2, 0), mode="percent", unit="dB")


def test_people_named_by_two_columns_stay_apart():
    df = pd.DataFrame(
        {
            "site": ["New York", "New York", "New", "New"],
            "id": ["1", "1", "York 1", "York 1"],
            "condition": ["A", "B"] * 2,
            "RT": [100.0, 200.0, 500.0, 400.0],
        }
    )
    d = bp.behavior.paired(df, x="condition", y="RT", subject=["site", "id"])
    lines = sorted(list(line.get_ydata()) for line in d.ax.lines if len(line.get_ydata()) == 2)
    assert [100.0, 200.0] in lines and [500.0, 400.0] in lines


def test_a_paired_test_of_three_conditions_is_refused():
    a = np.arange(1.0, 9.0)
    three = {"A": a, "B": a + 6 + a % 3, "C": a + [1, -1] * 4}
    with pytest.raises(ValueError, match="two conditions"):
        bp.behavior.paired(three, annotate_stats=True)
    two = {k: three[k] for k in "AB"}
    t, other = (
        bp.behavior.paired(two, order=o, annotate_stats=True).ax._brainplot_stats for o in (["A", "B"], ["B", "A"])
    )
    assert t["stat"] == pytest.approx(-other["stat"])


def test_letters_are_found_by_the_font_reader_of_older_matplotlib(monkeypatch):
    from matplotlib import font_manager, ft2font

    from brainplot import _qa

    reader = ft2font.FT2Font
    monkeypatch.setattr(ft2font, "FT2Font", lambda path: reader(path))  # before 3.11: no face_index
    _qa._font_charmap.cache_clear()
    assert ord("a") in _qa._font_charmap(font_manager.findfont("DejaVu Sans"))
    _qa._font_charmap.cache_clear()


def test_two_bars_are_not_wider_than_four():
    def width_mm(names):
        d = bp.behavior.bar({n: [1.0, 2.0, 3.0] for n in names})
        d.fig.canvas.draw()
        return d.ax.patches[0].get_window_extent().width / d.fig.dpi * 25.4

    assert width_mm("AB") < 1.1 * width_mm("ABCD")
