"""Regression tests for Card R1 (S2 repairs, points 1-7)."""

from __future__ import annotations


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import pytest

import brainplot as bp


@pytest.fixture(scope="module")
def s2_fixtures():
    names = (
        "Fp1 Fp2 F7 F3 Fz F4 F8 FC5 FC1 FC2 FC6 T7 C3 Cz C4 T8 CP5 CP1 CPz CP2 CP6 P7 P3 Pz P4 P8 PO7 POz PO8 O1 Oz O2"
    ).split()
    info = mne.create_info(names, 100.0, "eeg")
    info.set_montage("colin27_1005")
    t = np.arange(-20, 100) / 100.0
    f = np.arange(4.0, 30.0)
    rng = np.random.default_rng(0)

    y = np.array([info["chs"][i]["loc"][1] for i in range(len(names))])
    pat = y / np.abs(y).max()  # front-back gradient in [-1, 1]
    tf_mod = 1.0 + 0.25 * np.exp(-0.5 * ((f[:, None] - 6.0) / 2.0) ** 2 - 0.5 * ((t[None, :] - 0.5) / 0.15) ** 2)
    d_tfr = pat[:, None, None] * tf_mod[None, :, :]
    tfr = mne.time_frequency.AverageTFRArray(info, d_tfr, t, f, nave=1)

    ev_grad = mne.EvokedArray(pat[:, None] * 1e-6 * np.ones((len(names), len(t))), info, t[0])
    ev_half = mne.EvokedArray((pat * 0.5)[:, None] * 1e-6 * np.ones((len(names), len(t))), info, t[0])

    rows = []
    for s in range(6):
        grp = "HWM" if s % 2 else "LWM"
        offset = 2.0 if grp == "HWM" else -2.0
        for c in ("met", "lit", "rep"):
            data = (offset + rng.normal(scale=0.3, size=(len(names), len(t)))) * 1e-6
            rows.append(dict(subject=f"s{s}", group=grp, condition=c, evoked=mne.EvokedArray(data, info, t[0])))
    ev_table = pd.DataFrame(rows)

    beh_rows = []
    for s in range(20):
        grp = "HWM" if s % 2 else "LWM"
        for c, m in (("met", 75.0), ("lit", 90.0), ("rep", 98.0)):
            beh_rows.append(
                dict(
                    subject=f"s{s}",
                    group=grp,
                    type=c,
                    acc=min(100.0, m + rng.normal() * 4.0),
                    rt_ms=500.0 + (100.0 if c == "met" else 0.0) + rng.normal() * 25.0,
                )
            )
    beh_table = pd.DataFrame(beh_rows)
    return {
        "info": info,
        "times": t,
        "freqs": f,
        "tfr": tfr,
        "ev_grad": ev_grad,
        "ev_half": ev_half,
        "ev_table": ev_table,
        "beh_table": beh_table,
    }


def _topomap_image_arrays(disp) -> list[np.ndarray]:
    arrays = []
    for ax in disp.fig.axes:
        if getattr(ax, "_colorbar", None) is not None:
            continue
        for im in ax.images:
            arr = np.asarray(im.get_array(), dtype=float)
            arrays.append(arr)
    return arrays


# ------------------------------------------------------------------ Point 1


def test_r1_1_tfr_topomap_picks_maps_use_all_channels_and_name_plane(s2_fixtures):
    tfr = s2_fixtures["tfr"]
    d_all = bp.tfr.tfr_topomap(tfr, unit="dB", timefreqs=[(0.3, 0.8, 4, 8)])
    d_pick = bp.tfr.tfr_topomap(tfr, picks=["Cz", "CPz", "Pz"], unit="dB", timefreqs=[(0.3, 0.8, 4, 8)])
    try:
        arr_all = _topomap_image_arrays(d_all)
        arr_pick = _topomap_image_arrays(d_pick)
        assert len(arr_all) == len(arr_pick) == 1
        np.testing.assert_allclose(arr_pick[0], arr_all[0], rtol=1e-5, atol=1e-5, equal_nan=True)

        tfr_ax = d_pick.ax
        texts = [txt.get_text() for txt in tfr_ax.texts]
        assert any("Cz" in s and "CPz" in s and "Pz" in s for s in texts), f"Electrode label missing: {texts}"
        d_pick.qa(strict=True)
    finally:
        plt.close("all")


def test_r1_1_tfr_topomap_dict_picks_maps_use_all_channels(s2_fixtures):
    tfr = s2_fixtures["tfr"]
    d_all = bp.tfr.tfr_topomap({"a": tfr, "b": tfr}, unit="dB", timefreqs=[(0.3, 0.8, 4, 8)])
    d_pick = bp.tfr.tfr_topomap(
        {"a": tfr, "b": tfr}, picks=["Cz", "CPz", "Pz"], unit="dB", timefreqs=[(0.3, 0.8, 4, 8)]
    )
    try:
        arr_all = _topomap_image_arrays(d_all)
        arr_pick = _topomap_image_arrays(d_pick)
        assert len(arr_all) == len(arr_pick) == 2
        for a, b in zip(arr_all, arr_pick):
            np.testing.assert_allclose(b, a, rtol=1e-5, atol=1e-5, equal_nan=True)
    finally:
        plt.close("all")


# ------------------------------------------------------------------ Point 2


def test_r1_2_topomap_panel_tfr_windows_and_bands(s2_fixtures):
    tfr = s2_fixtures["tfr"]
    disp = bp.compose(
        [
            bp.tfr.tfr.panel(tfr, picks="Pz", unit="dB"),
            bp.topo.topomap.panel({"Met": tfr}, windows=(0.3, 0.7), bands={"Theta": (4, 8)}, unit="dB"),
        ]
    )
    try:
        imgs = _topomap_image_arrays(disp)
        assert len(imgs) >= 1
        disp.qa(strict=True)
    finally:
        plt.close("all")


def test_r1_2_topomap_single_figure_tfr_windows_and_bands(s2_fixtures):
    tfr = s2_fixtures["tfr"]
    disp = bp.topo.topomap({"Met": tfr}, windows=(0.3, 0.7), bands={"Theta": (4, 8)}, unit="dB")
    try:
        imgs = _topomap_image_arrays(disp)
        assert len(imgs) == 1
        disp.qa(strict=True)
    finally:
        plt.close("all")


def test_r1_2_topomap_panel_tfr_multiple_bands(s2_fixtures):
    tfr = s2_fixtures["tfr"]
    disp = bp.compose(
        [bp.topo.topomap.panel(tfr, windows=(0.3, 0.7), bands={"Theta": (4, 8), "Alpha": (8, 12)}, unit="dB")]
    )
    try:
        imgs = _topomap_image_arrays(disp)
        assert len(imgs) == 2
        disp.qa(strict=True)
    finally:
        plt.close("all")


# ------------------------------------------------------------------ Point 3


@pytest.mark.parametrize("split_val", [None, (), False])
def test_r1_3_evoked_table_explicit_no_split_averages_over_group(s2_fixtures, split_val):
    tab = s2_fixtures["ev_table"]
    d_auto = bp.erp.waveform(tab, picks="Pz")
    d_no = bp.erp.waveform(tab, picks="Pz", split=split_val)
    try:
        assert len(d_auto.fig.axes) == 2
        assert len(d_no.fig.axes) == 1
        # The mean of HWM (+2 uV) and LWM (-2 uV) over all 6 subjects should be near 0 uV
        met_line = d_no.fig.axes[0].lines[0].get_ydata()
        assert abs(float(np.mean(met_line))) < 0.8
    finally:
        plt.close("all")


@pytest.mark.parametrize("split_val", [None, (), False])
def test_r1_3_behavior_table_explicit_no_split_and_no_hue(s2_fixtures, split_val):
    beh = s2_fixtures["beh_table"]
    d_auto = bp.behavior.points(beh, x="type", y="acc", subject="subject")
    d_no = bp.behavior.points(beh, x="type", y="acc", subject="subject", split=split_val, hue=None)
    try:
        assert len(d_auto.fig.axes) == 2
        assert len(d_no.fig.axes) == 1
        assert d_no.fig.axes[0].get_legend() is None
    finally:
        plt.close("all")


# ------------------------------------------------------------------ Point 4


def test_r1_4_topomap_panel_order_and_labels(s2_fixtures):
    tab = s2_fixtures["ev_table"].drop(columns="group")
    d_order = bp.compose(
        [bp.topo.topomap.panel(tab, split="condition", order=["rep", "met", "lit"], windows=(0.3, 0.5))]
    )
    try:
        all_texts = [t.get_text() for ax in d_order.fig.axes for t in ax.texts if t.get_text() in ("rep", "met", "lit")]
        assert all_texts == ["rep", "met", "lit"], f"Expected order ['rep', 'met', 'lit'], got {all_texts}"
        d_order.qa(strict=True)
    finally:
        plt.close("all")

    d_lbl = bp.compose(
        [
            bp.topo.topomap.panel(
                tab,
                split="condition",
                labels={"met": "Metaphor", "lit": "Literal", "rep": "Repeated"},
                windows=(0.3, 0.5),
            )
        ]
    )
    try:
        all_texts = [t.get_text() for ax in d_lbl.fig.axes for t in ax.texts]
        assert "Metaphor" in all_texts and "Literal" in all_texts and "Repeated" in all_texts
        d_lbl.qa(strict=True)
    finally:
        plt.close("all")

    # Also with group= filter on the full table, sensors=True, average=, and refusing unsupported args
    d_grp = bp.compose(
        [
            bp.topo.topomap.panel(
                s2_fixtures["ev_table"],
                group="HWM",
                split="condition",
                order=["lit", "met", "rep"],
                sensors=True,
                times=0.35,
                average=0.05,
            )
        ]
    )
    try:
        all_texts = [t.get_text() for ax in d_grp.fig.axes for t in ax.texts if t.get_text() in ("lit", "met", "rep")]
        assert all_texts == ["lit", "met", "rep"]
    finally:
        plt.close("all")

    with pytest.raises(TypeError, match="topomap.panel"):
        bp.topo.topomap.panel(s2_fixtures["ev_grad"], windows=(0.3, 0.5), components=[("N400", 0.3, 0.5)])


# ------------------------------------------------------------------ Point 5


@pytest.mark.parametrize("kind", ["points", "bar", "box", "violin", "raincloud", "paired"])
def test_r1_5_behavior_p_values_ticks_stop_at_data_axis(s2_fixtures, kind):
    beh = s2_fixtures["beh_table"]
    common = dict(x="type", y="acc", subject="subject", split=None, ylabel="Accuracy (%)")
    if kind in ("points", "bar", "paired"):
        common["within"] = True
    fn = getattr(bp.behavior, kind)
    d_plain = fn(beh, **common)
    d_plain.fig.canvas.draw()
    ax_p = d_plain.fig.axes[0]
    lo_p, hi_p = sorted(ax_p.get_ylim())
    plain_ticks = [t for t in ax_p.get_yticks() if lo_p - 1e-9 <= t <= hi_p + 1e-9]
    plt.close("all")

    d_sig = fn(beh, **common, p_values={("met", "lit"): 0.001, ("lit", "rep"): 0.001})
    d_sig.fig.canvas.draw()
    ax_s = d_sig.fig.axes[0]
    lo_s, hi_s = sorted(ax_s.get_ylim())
    sig_ticks = [t for t in ax_s.get_yticks() if lo_s - 1e-9 <= t <= hi_s + 1e-9]
    try:
        assert max(sig_ticks) <= max(plain_ticks) + 1e-9, f"{kind}: ticks grew from {plain_ticks} to {sig_ticks}"
        assert max(sig_ticks) <= 100.0 + 1e-9
        assert hi_s > hi_p  # room for brackets stays
    finally:
        plt.close("all")


def test_r1_5_behavior_p_values_ticks_stop_for_any_unit(s2_fixtures):
    beh = s2_fixtures["beh_table"]
    d_plain = bp.behavior.points(beh, x="type", y="rt_ms", subject="subject", split=None, within=True)
    d_plain.fig.canvas.draw()
    ax_p = d_plain.fig.axes[0]
    lo_p, hi_p = sorted(ax_p.get_ylim())
    plain_ticks = [t for t in ax_p.get_yticks() if lo_p - 1e-9 <= t <= hi_p + 1e-9]
    plt.close("all")

    d_sig = bp.behavior.points(
        beh,
        x="type",
        y="rt_ms",
        subject="subject",
        split=None,
        within=True,
        p_values={("met", "lit"): 0.001, ("met", "rep"): 0.001},
    )
    d_sig.fig.canvas.draw()
    ax_s = d_sig.fig.axes[0]
    lo_s, hi_s = sorted(ax_s.get_ylim())
    sig_ticks = [t for t in ax_s.get_yticks() if lo_s - 1e-9 <= t <= hi_s + 1e-9]
    try:
        assert max(sig_ticks) <= max(plain_ticks) + 1e-9
        assert hi_s > hi_p
    finally:
        plt.close("all")


# ------------------------------------------------------------------ Point 6


def test_r1_6_tfr_topomap_size_mm_double_holds(s2_fixtures):
    tfr = s2_fixtures["tfr"]
    d_single = bp.tfr.tfr_topomap(tfr, unit="dB", timefreqs=[(0.3, 0.8, 4, 8)], size_mm="double")
    d_multi = bp.tfr.tfr_topomap({"a": tfr, "b": tfr}, unit="dB", timefreqs=[(0.3, 0.8, 4, 8)], size_mm="double")
    d_exact = bp.tfr.tfr_topomap({"a": tfr, "b": tfr}, unit="dB", timefreqs=[(0.3, 0.8, 4, 8)], size_mm=(160, 80))
    try:
        w1, _ = d_single.fig.get_size_inches() * 25.4
        w2, _ = d_multi.fig.get_size_inches() * 25.4
        w3, h3 = d_exact.fig.get_size_inches() * 25.4
        assert np.isclose(w1, 180.0, atol=1.0), f"single width {w1}"
        assert np.isclose(w2, 180.0, atol=1.0), f"multi width {w2}"
        assert np.isclose(w3, 160.0, atol=1.0) and np.isclose(h3, 80.0, atol=1.0), f"exact {(w3, h3)}"
    finally:
        plt.close("all")


# ------------------------------------------------------------------ Point 7


def test_r1_7_behavior_docstrings_p_values_and_within():
    doc = bp.behavior.points.__doc__ or ""
    assert "p_values" in doc
    assert '("met", "lit")' in doc
    assert '("met/HWM", "met/LWM")' in doc
    assert "True is enough" not in doc
    assert "within=True" in doc or "``True``" in doc


@pytest.fixture(scope="module")
def frontal():
    """A field whose peak lies between the electrodes, in V, and its power in V²."""
    names = "Fp1 Fp2 F7 F3 F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2".split()
    info = mne.create_info(names, 100.0, "eeg")
    info.set_montage("colin27_1005")
    t, f = np.arange(-50, 100) / 100.0, np.arange(4.0, 24.0)
    field = np.where([n.startswith("Fp") for n in names], 1.0, 0.05)
    evoked = mne.EvokedArray(6e-6 * field[:, None] * np.cos(6.0 * (t - 0.3)), info, t[0])
    power = np.ones((len(names), len(f), len(t))) * 1e-10 * field[:, None, None] * (1.0 + (t > 0))
    return evoked, mne.time_frequency.AverageTFRArray(info, power, t, f, nave=1)


def _beyond_the_scale(d):
    """The largest share of a drawn field that lies outside its colour scale."""
    shares = [0.0]
    for ax in d.fig.axes:
        for im in ax.images:
            a = np.ma.masked_invalid(im.get_array())
            if a.ndim == 2 and a.size:
                shares.append(float((np.abs(a) > im.norm.vmax * 1.002).mean()))
    return max(shares)


def test_a_map_of_power_is_not_labelled_as_voltage(frontal):
    d = bp.topo.topomap(frontal[1], windows=(0.3, 0.5), bands={"alpha": (8, 12)})
    (bar,) = [ax for ax in d.fig.axes if hasattr(ax, "_colorbar")]
    assert bar.get_ylabel() == "Power"
    assert 1e-10 < bar.get_ylim()[1] < 1e-9  # V², not a scale a thousand times too wide


def test_linked_maps_do_not_saturate_between_the_electrodes(frontal):
    evoked, power = frontal
    assert _beyond_the_scale(bp.erp.butterfly_topomap(evoked, times=[0.3])) == 0.0
    assert _beyond_the_scale(bp.tfr.tfr_topomap(power, picks="Cz", timefreqs=[(0.3, 0.5, 8, 12)])) == 0.0


def test_the_label_of_a_baseline_has_room_at_the_edge(frontal):
    two = {"met": frontal[1], "lit": frontal[1]}
    look = dict(picks="Cz", timefreqs=[(0.3, 0.5, 8, 12)], baseline=(-0.4, -0.1), mode="logratio")
    d = bp.tfr.tfr_topomap(two, **look)
    assert {ax.get_ylabel() for ax in d.fig.axes if hasattr(ax, "_colorbar")} == {"log10 ratio"}
    assert d.qa()["fail_count"] == 0


def test_heads_and_names_keep_their_room_on_a_small_page(frontal):
    from brainplot._guides import measure_head_outline_bbox_px

    two = {"met": frontal[0], "lit": frontal[0], "rep": frontal[0]}
    windows = [(0.3, 0.5, "N400"), (0.6, 0.9, "LPC")]
    one_column = bp.erp.waveform_topomap(two, picks="Cz", windows=windows, size_mm="single")
    wave = bp.erp.waveform.panel(two, picks="Cz")
    page = bp.compose([wave, wave], [bp.topo.topomap.panel(two, windows=(0.3, 0.5)), wave], size_mm=(88, 120))
    for d in (one_column, page):
        assert d.qa()["fail_count"] == 0
        r = d.fig.canvas.get_renderer()
        heads = [h for ax in d.fig.axes if (h := measure_head_outline_bbox_px(ax, r))]
        assert min(h[2] - h[0] for h in heads) * 25.4 / d.fig.dpi > 11.0  # the asked height presses them a little


def test_alpha_chooses_which_clusters_are_marked(frontal):
    times = frontal[0].times
    early, late = times < 0.1, times > 0.4
    result = (np.zeros(times.size), [early, late], np.array([0.001, 0.03]), np.zeros(10))
    marked = {}
    for alpha in (0.05, 0.01):
        d = bp.erp.waveform({"met": frontal[0]}, picks="Cz", mask=result, alpha=alpha)
        marked[alpha] = sum(len(line.get_xdata()) == 2 for line in d.ax.lines)
        assert f"p < {alpha:g}" in d.caption()
    assert marked[0.05] == marked[0.01] + 1
