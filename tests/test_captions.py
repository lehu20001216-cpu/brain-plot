"""Tests for complete journal-style automatic figure captions."""

from __future__ import annotations

import mne
import numpy as np
import pandas as pd

import brainplot as bp


def _make_evoked(
    seed: int = 0,
    *,
    shift: float = 0.0,
    baseline: tuple[float, float] | None = None,
    highpass: float | None = None,
    lowpass: float | None = None,
    avg_ref: bool = False,
) -> mne.EvokedArray:
    rng = np.random.default_rng(seed)
    ch_names = ["Fz", "Cz", "Pz", "PO8", "O1", "O2"]
    info = mne.create_info(ch_names, sfreq=100.0, ch_types="eeg")
    info.set_montage("easycap-M1", on_missing="ignore")
    with info._unlock():
        if highpass is not None:
            info["highpass"] = float(highpass)
        if lowpass is not None:
            info["lowpass"] = float(lowpass)
    times = np.arange(-0.1, 0.5, 0.01)
    peak = np.exp(-0.5 * ((times - 0.3) / 0.05) ** 2) * (5e-6 + shift * 1e-6)
    data = np.vstack([peak + rng.normal(0, 0.2e-6, times.size) for _ in ch_names])
    ev = mne.EvokedArray(data, info, tmin=-0.1, baseline=baseline)
    if avg_ref:
        ev.set_eeg_reference("average", projection=True, verbose=False)
    return ev


def _figure_texts(d: bp.Display) -> str:
    return " ".join(t.get_text() for ax in d.fig.axes for t in ax.texts + [ax.title, ax.xaxis.label, ax.yaxis.label])


def test_erp_waveform_caption_knows_conditions_electrode_counts_and_no_n_on_figure():
    ev_a = [_make_evoked(i, shift=0.0) for i in range(4)]
    ev_b = [_make_evoked(10 + i, shift=1.5) for i in range(4)]
    d = bp.erp.waveform({"Met": ev_a, "Lit": ev_b}, picks="PO8")
    try:
        cap = d.caption()
        assert cap is not None
        assert "Grand-average ERP waveforms" in cap
        assert "at PO8" in cap
        assert "Met and Lit" in cap
        assert "n = 4 per condition." in cap
        # Nothing guessed when not stored:
        assert "Baseline:" not in cap
        assert "filter:" not in cap.lower()
        assert "Average reference" not in cap
        assert "Negative is plotted upward" not in cap
        # U4: n = never drawn on the figure itself
        assert "n =" not in _figure_texts(d)
    finally:
        d.close()


def test_erp_waveform_caption_includes_stored_metadata_polarity_and_multi_picks():
    ev_a = [_make_evoked(i, baseline=(-0.1, 0.0), highpass=0.1, lowpass=30.0, avg_ref=True) for i in range(3)]
    ev_b = [
        _make_evoked(20 + i, shift=2.0, baseline=(-0.1, 0.0), highpass=0.1, lowpass=30.0, avg_ref=True)
        for i in range(3)
    ]
    d = bp.erp.waveform(
        {"Met": ev_a, "Lit": ev_b},
        picks=["Cz", "Pz", "PO8"],
        ci=0.95,
        mask_window=(0.25, 0.40),
        invert_y=True,
    )
    try:
        cap = d.caption()
        assert cap is not None
        assert "averaged over Cz, Pz, and PO8" in cap
        assert "95% confidence interval" in cap
        assert "250–400 ms" in cap
        assert "Baseline: −100 to 0 ms." in cap
        assert "Band-pass filter: 0.1–30 Hz." in cap
        assert "Average reference." in cap
        assert "Negative is plotted upward." in cap
        assert "n = 3 per condition." in cap
    finally:
        d.close()


def test_user_caption_still_wins():
    ev = _make_evoked(1, baseline=(-0.1, 0.0), highpass=0.1, lowpass=30.0)
    d = bp.erp.waveform(ev, picks="PO8", caption="Custom author caption.")
    try:
        assert d.caption() == "Custom author caption."
    finally:
        d.close()


def test_combined_waveform_topomap_caption_has_panel_letters_and_no_repeated_meta():
    ev_a = _make_evoked(1, shift=0.0, baseline=(-0.1, 0.0), highpass=0.1, lowpass=30.0)
    ev_b = _make_evoked(2, shift=2.0, baseline=(-0.1, 0.0), highpass=0.1, lowpass=30.0)
    d = bp.erp.waveform_topomap({"Met": ev_a, "Lit": ev_b}, picks="PO8", windows=(0.25, 0.40))
    try:
        cap = d.caption()
        assert cap is not None
        assert "(a) " in cap and "(b) " in cap
        assert "at PO8" in cap
        assert "Scalp topographies" in cap
        assert "250–400 ms" in cap
        assert cap.count("Baseline: −100 to 0 ms.") == 1
        assert cap.count("Band-pass filter: 0.1–30 Hz.") == 1
    finally:
        d.close()


def test_table_waveform_caption_combines_what_is_shown_and_people_counts():
    rows = []
    for g_idx, grp in enumerate(["LWM", "HWM"]):
        for s in range(4):
            for c_idx, cond in enumerate(["Met", "Lit"]):
                rows.append(
                    {
                        "subject": f"{grp}_{s}",
                        "group": grp,
                        "condition": cond,
                        "evoked": _make_evoked(g_idx * 100 + s * 10 + c_idx, shift=c_idx * 1.5),
                    }
                )
    tbl = pd.DataFrame(rows)
    d = bp.erp.waveform(tbl, picks="PO8", hue="condition", split="group")
    try:
        cap = d.caption()
        assert cap is not None
        assert "Every person counts once in a mean." in cap
        assert "4 (LWM)" in cap and "4 (HWM)" in cap
        assert "PO8" in cap
        assert "Met" in cap and "Lit" in cap
    finally:
        d.close()


def test_topomap_and_stats_captions():
    ev = _make_evoked(1, baseline=(-0.1, 0.0))
    dt = bp.topo.topomap(ev, times=0.3)
    try:
        cap = dt.caption()
        assert cap is not None
        assert "Scalp topography at 300 ms." in cap
        assert "Baseline: −100 to 0 ms." in cap
    finally:
        dt.close()

    rng = np.random.default_rng(7)
    t_mat = rng.normal(0, 1.0, size=(6, 40))
    times = np.linspace(-0.1, 0.3, 40)
    dr = bp.stats.raster(t_mat, times=times, ch_names=ev.ch_names, statistic="t")
    try:
        cap_r = dr.caption()
        assert cap_r is not None
        assert "raster plot" in cap_r.lower()
        assert "t" in cap_r
        # No test/alpha invented when not passed:
        assert "Statistical test:" not in cap_r
    finally:
        dr.close()

    drt = bp.stats.raster_topomap(t_mat, times=times, info=ev.info, windows=[(0.1, 0.2)])
    try:
        cap_rt = drt.caption()
        assert cap_rt is not None
        assert "(a) " in cap_rt and "(b) " in cap_rt
        assert "100–200 ms" in cap_rt
    finally:
        drt.close()
