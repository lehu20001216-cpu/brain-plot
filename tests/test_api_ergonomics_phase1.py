"""Tests for Phase 1 API ergonomics: shared _pipeline.py post-plot options, scoped style, and containers."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import mne
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import brainplot as bp

MONTAGE_NAME = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"


def _make_evoked() -> mne.EvokedArray:
    montage = mne.channels.make_standard_montage(MONTAGE_NAME)
    info = mne.create_info(ch_names=montage.ch_names[:8], sfreq=200.0, ch_types="eeg")
    info.set_montage(montage)
    times = np.linspace(-0.2, 0.6, 161)
    data = np.sin(2 * np.pi * 3.0 * times)[None, :] * np.linspace(1e-6, 4e-6, 8)[:, None]
    return mne.EvokedArray(data, info, tmin=-0.2, nave=20, verbose=False)


def test_post_plot_options_across_all_eight_domains(tmp_path: Path):
    ev = _make_evoked()
    times = np.linspace(-0.2, 0.6, 41)
    freqs = np.linspace(4.0, 30.0, 10)
    rng = np.random.default_rng(21)
    df = pd.DataFrame({"group": ["A"] * 6 + ["B"] * 6, "val": rng.normal(10, 2, 12), "x": np.arange(12, dtype=float)})

    cases = [
        (
            "erp",
            lambda p: bp.erp.plot(
                ev,
                picks=ev.ch_names[:2],
                title="ERP Title",
                xlabel="Time (s)",
                ylabel="Amp (uV)",
                xlim=(-0.1, 0.5),
                ylim=(-6.0, 6.0),
                caption="ERP cap",
                save=p,
            ),
        ),
        (
            "topo",
            lambda p: bp.topo.plot(ev, time=0.3, title="Topo Title", caption="Topo cap", save=p),
        ),
        (
            "tfr",
            lambda p: bp.tfr.plot(
                rng.normal(0, 1, (10, 41)),
                times=times,
                freqs=freqs,
                title="TFR Title",
                xlabel="Time (s)",
                ylabel="Freq (Hz)",
                caption="TFR cap",
                save=p,
            ),
        ),
        (
            "microstate",
            lambda p: bp.microstate.plot(
                ev,
                kind="gfp",
                title="GFP Title",
                xlabel="Time (s)",
                ylabel="GFP",
                caption="MS cap",
                save=p,
            ),
        ),
        (
            "decoding",
            lambda p: bp.decoding.plot(
                times,
                0.5 + 0.15 * np.sin(times * 5),
                title="MVPA Title",
                xlabel="Time (s)",
                ylabel="AUC",
                caption="Dec cap",
                save=p,
            ),
        ),
        (
            "stats",
            lambda p: bp.stats.plot(
                df,
                x="x",
                y="val",
                kind="scatter",
                title="Stats Title",
                xlabel="X",
                ylabel="Y",
                caption="Stats cap",
                save=p,
            ),
        ),
        (
            "source",
            lambda p: bp.source.plot(
                rng.normal(0, 1, (4, 41)),
                times=times,
                title="Source Title",
                xlabel="Time (s)",
                ylabel="Activation",
                caption="Src cap",
                save=p,
            ),
        ),
        (
            "behavior",
            lambda p: bp.behavior.plot(
                df,
                x="group",
                y="val",
                kind="box",
                title="Beh Title",
                xlabel="Group",
                ylabel="Score",
                caption="Beh cap",
                save=p,
            ),
        ),
    ]

    for name, fn in cases:
        out_path = tmp_path / f"{name}.png"
        disp = fn(out_path)
        try:
            assert isinstance(disp, bp.Display)
            assert disp.ax.get_title() or any(t.get_text() for t in disp.fig.texts)
            assert disp.caption() is not None and disp.caption().endswith("cap")
            assert out_path.is_file() and out_path.stat().st_size > 0
        finally:
            disp.close()


def test_scoped_style_kwargs_restore_global_state():
    rc_before = dict(matplotlib.rcParams)
    ctx_before = bp.active_style_context()
    times = np.linspace(-0.2, 0.6, 41)

    disp = bp.erp.plot(
        np.sin(times * 6.0),
        times=times,
        unit="uV",
        style="nature",
        palette="contrast",
        tone="warm",
        style_mode="fidelity",
    )
    try:
        assert getattr(disp.fig, "_brainplot_qa_mode", None) == "fidelity"
    finally:
        disp.close()

    assert dict(matplotlib.rcParams) == rc_before
    assert bp.active_style_context() == ctx_before


def test_subfig_and_cax_container_targeting_in_mosaic():
    times = np.linspace(-0.2, 0.6, 41)
    freqs = np.linspace(4.0, 30.0, 10)
    rng = np.random.default_rng(33)

    with bp.mosaic("AB", subfigure_keys={"A", "B"}, figsize=(9.0, 3.8)) as m:
        d_left = bp.tfr.plot(rng.normal(0, 1, (10, 41)), times=times, freqs=freqs, subfig=m["A"], title="TFR")
        gs = m["B"].add_gridspec(1, 2, width_ratios=[18, 1])
        ax_img = m["B"].add_subplot(gs[0, 0])
        cax_img = m["B"].add_subplot(gs[0, 1])
        d_right = bp.erp.erpimage(rng.normal(0, 1, (10, 41)), times=times, unit="uV", ax=ax_img, cax=cax_img)
        assert d_left.fig is m.fig
        assert d_right.fig is m.fig
        assert len(cax_img.collections) + len(cax_img.images) + len(cax_img.patches) > 0
        disp = m.to_display()
    disp.close()
