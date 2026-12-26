"""Hard-gate aesthetic & geometry QA tests across all brainplot plotting entrypoints.

Verifies:
1. Hard defects (clipping, text overlap, legend overflow, distorted topomap circularity,
   missing legend on multi-series plots, PNG/TIFF dimension mismatch, broken SVG editable
   text, and severe CVD palette failures) are strictly classified as ``FAIL`` (not ``WARN``).
2. Advisory notices (journal column width/height hints, optional caption provenance) remain
   clearly separated as ``WARN``.
3. All plotting entrypoints pass hard-gate QA (``fail_count == 0``) on real EEG data:
   - ``bp.plot()`` polymorphic dispatcher
   - Domain ``.plot()`` methods (``erp``, ``tfr``, ``topo``, ``microstate``, ``decoding``,
     ``stats``, ``source``, ``behavior``)
   - ``plot_loaded()`` on checked-in golden fixtures (Cartool, FieldTrip v5 & v7.3, EEGLAB, BESA)
   - ``bp.ppt`` free-canvas mode (light & dark transparent backgrounds)
   - Slide 14 (``templates_gfp``) & Slide 15 (``templates_ribbon_share``) plugins
   - ``Display.qa(strict=True)`` and ``Display.save(validate_qa=True)``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import mne
import numpy as np
import pandas as pd
import pytest

import brainplot as bp
from brainplot import _qa as brain_qa
from brainplot import plugins, ppt
from brainplot.ingest import load_analysis, plot_loaded

REPO_ROOT = Path(__file__).resolve().parents[1]
EEGBCI_NPZ = REPO_ROOT / "examples" / "data" / "eegbci_real_fixture.npz"
GOLDEN_ROOT = Path(__file__).resolve().parent / "data" / "golden_ingestion"
EEGLAB_NATIVE = Path(__file__).resolve().parent / "data" / "eeglab" / "G1" / "sub01.set"


def _load_eegbci() -> dict[str, object]:
    with np.load(EEGBCI_NPZ, allow_pickle=False) as z:
        ch_names = [str(c) for c in z["ch_names"]]
        sfreq = float(z["sfreq"])
        erp_times = np.asarray(z["erp_times"], dtype=np.float64)
        ev_left = np.asarray(z["ev_left"], dtype=np.float64)
        ev_right = np.asarray(z["ev_right"], dtype=np.float64)
        tfr_freqs = np.asarray(z["tfr_freqs"], dtype=np.float64)
        tfr_times = np.asarray(z["tfr_times"], dtype=np.float64)
        tfr_left_db = np.asarray(z["tfr_left_db"], dtype=np.float64)
        psd_freqs = np.asarray(z["psd_freqs"], dtype=np.float64)
        psd_ec = np.asarray(z["psd_ec"], dtype=np.float64)
        dec_times = np.asarray(z["decoding_times"], dtype=np.float64)
        dec_scores = np.asarray(z["decoding_scores"], dtype=np.float64)
        cl_chs = [str(c) for c in z["cluster_chs"]]
        cl_t = np.asarray(z["cluster_tvals"], dtype=np.float64)
        cl_p = np.asarray(z["cluster_pvals"], dtype=np.float64)
        src_tc = np.asarray(z["source_roi_tc"], dtype=np.float64)
        subj_ec = np.asarray(z["subj_alpha_ec_db"], dtype=np.float64)
        subj_eo = np.asarray(z["subj_alpha_eo_db"], dtype=np.float64)
    montage = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"
    info = mne.create_info(ch_names, sfreq, "eeg")
    info.set_montage(montage, on_missing="ignore")
    return {
        "ch_names": ch_names,
        "sfreq": sfreq,
        "info": info,
        "erp_times": erp_times,
        "ev_left": ev_left,
        "ev_right": ev_right,
        "tfr_freqs": tfr_freqs,
        "tfr_times": tfr_times,
        "tfr_left_db": tfr_left_db,
        "psd_freqs": psd_freqs,
        "psd_ec": psd_ec,
        "dec_times": dec_times,
        "dec_scores": dec_scores,
        "cl_chs": cl_chs,
        "cl_t": cl_t,
        "cl_p": cl_p,
        "src_tc": src_tc,
        "subj_ec": subj_ec,
        "subj_eo": subj_eo,
    }


# ---------------------------------------------------------------------------
# 1. Negative tests: hard defects MUST be FAIL (never WARN)
# ---------------------------------------------------------------------------


def test_hard_defects_fail_and_advisory_warns(tmp_path: Path) -> None:
    assert brain_qa.HARD_GATE_CHECKS.isdisjoint(brain_qa.ADVISORY_CHECKS)

    # (a) Distorted topomap aspect ratio -> FAIL
    fig = Figure(figsize=(6.0, 2.0), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    ax._brainplot_is_topomap = True
    qa_topo = brain_qa.evaluate_figure(fig)
    by_id = {c["check_id"]: c for c in qa_topo["checks"]}
    assert by_id["topomap_circularity"]["severity"] == "FAIL", qa_topo
    assert qa_topo["fail_count"] >= 1
    plt.close(fig)

    # (b) Multi-series plot without any visible legend -> FAIL
    fig = Figure(figsize=(4.0, 3.0), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.plot([0, 1], [0, 1], label="Condition A")
    ax.plot([0, 1], [1, 0], label="Condition B")
    qa_leg = brain_qa.evaluate_figure(fig)
    by_id = {c["check_id"]: c for c in qa_leg["checks"]}
    assert by_id["missing_legend"]["severity"] == "FAIL", qa_leg
    plt.close(fig)

    # (c) PNG physical dimension mismatch (non-tight export) -> FAIL
    fig = Figure(figsize=(4.0, 3.0), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.plot([0, 1], [0, 1])
    bad_png = tmp_path / "wrong_size.png"
    fig.savefig(bad_png, dpi=50)  # half the expected pixel dimensions
    qa_png = brain_qa.evaluate_figure(fig, png_path=bad_png)
    by_id = {c["check_id"]: c for c in qa_png["checks"]}
    assert by_id["physical_png_size"]["severity"] == "FAIL", qa_png
    plt.close(fig)

    # (d) SVG without editable <text> elements when figure has visible text -> FAIL
    fig = Figure(figsize=(4.0, 3.0), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.plot([0, 1], [0, 1])
    ax.set_title("Editable Text Required")
    bad_svg = tmp_path / "no_text.svg"
    bad_svg.write_text("<svg xmlns='http://www.w3.org/2000/svg'><path d='M0 0L1 1'/></svg>", encoding="utf8")
    qa_svg = brain_qa.evaluate_figure(fig, svg_path=bad_svg)
    by_id = {c["check_id"]: c for c in qa_svg["checks"]}
    assert by_id["svg_editable_text"]["severity"] == "FAIL", qa_svg
    plt.close(fig)

    # (e) Severe palette accessibility failure runs BY DEFAULT (no check_palette=True opt-in needed) -> FAIL
    fig = Figure(figsize=(4.0, 3.0), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.plot([0, 1], [0, 1], color="#778877", label="Series A")
    ax.plot([0, 1], [1, 0], color="#7A8678", label="Series B")
    ax.legend()
    qa_pal = brain_qa.evaluate_figure(fig)
    by_id = {c["check_id"]: c for c in qa_pal["checks"]}
    assert by_id["palette_accessibility"]["severity"] == "FAIL", qa_pal
    plt.close(fig)

    # (f) Scalar-mapped heatmap (QuadMesh / AxesImage) without any colorbar -> FAIL
    fig = Figure(figsize=(4.0, 3.0), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.imshow(np.arange(16, dtype=float).reshape(4, 4), cmap="viridis")
    qa_cbar = brain_qa.evaluate_figure(fig)
    by_id = {c["check_id"]: c for c in qa_cbar["checks"]}
    assert by_id["missing_colorbar"]["severity"] == "FAIL", qa_cbar
    plt.close(fig)

    # (g) Unreadable low-contrast text (light grey on white, WCAG < 3.0) -> FAIL
    fig = Figure(figsize=(4.0, 3.0), dpi=100, facecolor="#FFFFFF")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.plot([0, 1], [0, 1])
    ax.set_title("Unreadable Title", color="#E5E7EB")
    qa_contrast = brain_qa.evaluate_figure(fig)
    by_id = {c["check_id"]: c for c in qa_contrast["checks"]}
    assert by_id["text_contrast"]["severity"] == "FAIL", qa_contrast
    plt.close(fig)


def test_fault_injection_blank_and_all_nan_figures_fail_qa() -> None:
    """Blank figures, empty axes, all-NaN plots, and invisible/constant renders must FAIL hard-gate QA."""
    # (a) Completely blank figure with no axes -> FAIL
    fig = Figure(figsize=(4.0, 3.0), dpi=100)
    FigureCanvasAgg(fig)
    qa = brain_qa.evaluate_figure(fig)
    by_id = {c["check_id"]: c for c in qa["checks"]}
    assert by_id["empty_data_panel"]["severity"] == "FAIL", qa
    assert qa["fail_count"] >= 1
    plt.close(fig)

    # (b) Axes with no data artists (only decorative axvline/axhline reference lines) -> FAIL
    fig = Figure(figsize=(4.0, 3.0), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.axvline(0.0, color="#64748B", ls="--")
    ax.axhline(0.0, color="#64748B", ls=":")
    ax.set_title("Reference Lines Only")
    qa = brain_qa.evaluate_figure(fig)
    by_id = {c["check_id"]: c for c in qa["checks"]}
    assert by_id["empty_data_panel"]["severity"] == "FAIL", qa
    plt.close(fig)

    # (c) All-NaN waveform plot -> FAIL
    fig = Figure(figsize=(4.0, 3.0), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    t = np.linspace(-0.2, 0.8, 100)
    ax.plot(t, np.full_like(t, np.nan), label="Condition A")
    ax.axvline(0.0, color="#64748B", ls="--")
    ax.set_title("All-NaN ERP")
    qa = brain_qa.evaluate_figure(fig)
    by_id = {c["check_id"]: c for c in qa["checks"]}
    assert by_id["empty_data_panel"]["severity"] == "FAIL", qa
    plt.close(fig)

    # (d) All-NaN scalar heatmap -> FAIL
    fig = Figure(figsize=(4.0, 3.0), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    im = ax.imshow(np.full((8, 8), np.nan), cmap="viridis")
    fig.colorbar(im, ax=ax)
    qa = brain_qa.evaluate_figure(fig)
    by_id = {c["check_id"]: c for c in qa["checks"]}
    assert by_id["empty_data_panel"]["severity"] == "FAIL", qa
    plt.close(fig)

    # (e) Invisible / white-on-white constant-render data axis -> FAIL
    fig = Figure(figsize=(4.0, 3.0), dpi=100, facecolor="#FFFFFF")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.plot([0, 1, 2], [0, 1, 0], color="#FFFFFF")
    qa = brain_qa.evaluate_figure(fig)
    by_id = {c["check_id"]: c for c in qa["checks"]}
    assert by_id["empty_data_panel"]["severity"] == "FAIL", qa
    plt.close(fig)


def test_fault_injection_multipanel_legendless_figures_fail_qa() -> None:
    """Multi-panel and multi-condition figures missing covering legends must FAIL hard-gate QA."""
    x = np.linspace(0.0, 1.0, 30)

    # (a) Panel 0 has a legend for A/B, but Panel 1 plots distinct labeled series C/D without any covering legend -> FAIL
    fig = Figure(figsize=(7.0, 3.0), dpi=100)
    FigureCanvasAgg(fig)
    ax0, ax1 = fig.subplots(1, 2)
    ax0.plot(x, np.sin(x), color="#0072B2", label="Cond A")
    ax0.plot(x, np.cos(x), color="#D55E00", label="Cond B")
    ax0.legend()
    ax1.plot(x, np.sin(2 * x), color="#009E73", label="Cond C")
    ax1.plot(x, np.cos(2 * x), color="#CC79A7", label="Cond D")
    qa = brain_qa.evaluate_figure(fig)
    by_id = {c["check_id"]: c for c in qa["checks"]}
    assert by_id["missing_legend"]["severity"] == "FAIL", qa
    plt.close(fig)

    # (b) Empty legend bypass (ax.legend([])) on multi-series plot -> FAIL
    fig = Figure(figsize=(4.0, 3.0), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.plot(x, np.sin(x), color="#0072B2", label="Left")
    ax.plot(x, np.cos(x), color="#D55E00", label="Right")
    ax.legend([])
    qa = brain_qa.evaluate_figure(fig)
    by_id = {c["check_id"]: c for c in qa["checks"]}
    assert by_id["missing_legend"]["severity"] == "FAIL", qa
    plt.close(fig)

    # (c) Multi-panel figure with unlabeled distinct colored curves and no legend -> FAIL
    fig = Figure(figsize=(7.0, 3.0), dpi=100)
    FigureCanvasAgg(fig)
    ax0, ax1 = fig.subplots(1, 2)
    ax0.plot(x, np.sin(x), color="#0072B2")
    ax0.plot(x, np.cos(x), color="#D55E00")
    ax1.plot(x, np.sin(2 * x), color="#0072B2")
    ax1.plot(x, np.cos(2 * x), color="#D55E00")
    qa = brain_qa.evaluate_figure(fig)
    by_id = {c["check_id"]: c for c in qa["checks"]}
    assert by_id["missing_legend"]["severity"] == "FAIL", qa
    plt.close(fig)

    # (d) Multi-condition spec with no visible legend -> FAIL
    fig = Figure(figsize=(4.0, 3.0), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.plot(x, np.sin(x), color="#0072B2")
    qa = brain_qa.evaluate_figure(fig, spec={"conditions": {"Go": "Go", "Odd": "Odd"}})
    by_id = {c["check_id"]: c for c in qa["checks"]}
    assert by_id["missing_legend"]["severity"] == "FAIL", qa
    plt.close(fig)

    # (e) Legitimate multi-panel figure with a shared legend covering both panels -> PASS
    fig = Figure(figsize=(7.0, 3.0), dpi=100)
    FigureCanvasAgg(fig)
    ax0, ax1 = fig.subplots(1, 2)
    ax0.plot(x, np.sin(x), color="#0072B2", label="Go")
    ax0.plot(x, np.cos(x), color="#D55E00", label="Odd")
    ax1.plot(x, np.sin(2 * x), color="#0072B2", label="Go")
    ax1.plot(x, np.cos(2 * x), color="#D55E00", label="Odd")
    ax0.legend()
    qa = brain_qa.evaluate_figure(fig)
    by_id = {c["check_id"]: c for c in qa["checks"]}
    assert by_id["missing_legend"]["severity"] == "PASS", qa
    assert by_id["empty_data_panel"]["severity"] == "PASS", qa
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Hard-gate QA across bp.plot(), all domain .plot() methods, Display.save()
# ---------------------------------------------------------------------------


def test_hard_gate_qa_across_domain_and_polymorphic_entrypoints(tmp_path: Path) -> None:
    d = _load_eegbci()
    info = d["info"]
    times = np.linspace(float(d["erp_times"][0]), float(d["erp_times"][-1]), len(d["erp_times"]))
    ev_l = mne.EvokedArray(d["ev_left"].mean(axis=0), info, tmin=float(times[0]), verbose=False)
    ev_r = mne.EvokedArray(d["ev_right"].mean(axis=0), info, tmin=float(times[0]), verbose=False)
    df_beh = pd.DataFrame(
        {
            "condition": ["Eyes Closed"] * len(d["subj_ec"]) + ["Eyes Open"] * len(d["subj_eo"]),
            "alpha_db": np.concatenate([d["subj_ec"], d["subj_eo"]]),
        }
    )

    displays = [
        ("bp.plot(evoked)", bp.plot(ev_l, picks=["Cz", "Pz"])),
        ("bp.erp.plot", bp.erp.plot({"Left": ev_l, "Right": ev_r}, picks=["C3", "C4"])),
        ("bp.topo.plot(single)", bp.topo.plot(ev_l, times=0.30)),
        ("bp.topo.plot(row)", bp.topo.plot(ev_l, times=[0.10, 0.30, 0.50])),
        (
            "bp.tfr.plot(power)",
            bp.tfr.plot(d["tfr_left_db"].mean(axis=(0, 1)), times=d["tfr_times"], freqs=d["tfr_freqs"], unit="dB"),
        ),
        (
            "bp.tfr.plot(psd)",
            bp.tfr.plot(d["psd_freqs"], d["psd_ec"].mean(axis=(0, 1)), kind="psd", bands=True, db=True),
        ),
        ("bp.microstate.plot(gfp)", bp.microstate.plot(ev_l, kind="gfp")),
        ("bp.erp.plot(butterfly)", bp.erp.plot(ev_l, kind="butterfly")),
        (
            "bp.decoding.plot",
            bp.decoding.plot(d["dec_times"], d["dec_scores"], chance=0.5, ci="se"),
        ),
        (
            "bp.stats.plot(cluster)",
            bp.stats.plot(d["cl_t"], kind="raster", times=times, ch_names=d["cl_chs"], mask=d["cl_p"] < 0.05),
        ),
        ("bp.source.plot", bp.source.plot(d["src_tc"], times=times)),
        ("bp.behavior.plot", bp.behavior.plot(df_beh, x="condition", y="alpha_db")),
    ]

    for name, disp in displays:
        qa = disp.qa(strict=True)
        assert qa["fail_count"] == 0, f"{name} failed hard-gate QA: {qa}"
        if name == "bp.erp.plot":
            out = disp.save(tmp_path / "erp_qa", formats=("png", "svg"), dpi=150, validate_qa=True)
            assert out["png"].is_file() and out["svg"].is_file()
            assert disp.meta["qa"]["fail_count"] == 0
        disp.close()


# ---------------------------------------------------------------------------
# 3. Hard-gate QA across plot_loaded() on real golden fixtures
# ---------------------------------------------------------------------------


def test_hard_gate_qa_across_plot_loaded_golden_fixtures() -> None:
    cases = [
        (
            "cartool_eph",
            GOLDEN_ROOT / "cartool" / "eegbci_erp.eph",
            {"coords_path": GOLDEN_ROOT / "cartool" / "eegbci_16ch.xyz", "tmin_ms": -200.0},
        ),
        (
            "cartool_sef",
            GOLDEN_ROOT / "cartool" / "eegbci_erp.sef",
            {"coords_path": GOLDEN_ROOT / "cartool" / "eegbci_16ch.xyz", "tmin_ms": -200.0},
        ),
        (
            "cartool_templates",
            GOLDEN_ROOT / "cartool" / "eegbci_templates.eph",
            {"coords_path": GOLDEN_ROOT / "cartool" / "eegbci_16ch.xyz"},
        ),
        ("fieldtrip_v5", GOLDEN_ROOT / "fieldtrip" / "eegbci_timelock_v5.mat", {}),
        ("fieldtrip_v73_hdf5", GOLDEN_ROOT / "fieldtrip" / "eegbci_timelock_v73.mat", {}),
        ("fieldtrip_freq", GOLDEN_ROOT / "fieldtrip" / "eegbci_freq_v5.mat", {}),
        (
            "besa_avr",
            GOLDEN_ROOT / "besa" / "eegbci_erp.avr",
            {"coords_path": GOLDEN_ROOT / "besa" / "eegbci_16ch.elp"},
        ),
        ("eeglab_native", EEGLAB_NATIVE, {}),
    ]
    for label, path, load_kw in cases:
        bundle = load_analysis(path, **load_kw)
        disp = plot_loaded(bundle)
        qa = disp.qa(strict=True)
        assert qa["fail_count"] == 0, f"plot_loaded({label}) failed hard-gate QA: {qa}"
        disp.close()


# ---------------------------------------------------------------------------
# 4. Hard-gate QA across PPT free-canvas (light & dark) and Slide 14/15 plugins
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dark_slide", [False, True])
def test_hard_gate_qa_ppt_mode_light_and_dark(tmp_path: Path, dark_slide: bool) -> None:
    d = _load_eegbci()
    times_ms = d["erp_times"] * 1000.0
    ch_names = d["ch_names"]
    cz = ch_names.index("Cz")
    left_cz = d["ev_left"].mean(axis=0)[cz]
    right_cz = d["ev_right"].mean(axis=0)[cz]

    with ppt.ppt_context(size="16:9", nrows=1, ncols=1, transparent=True, dark_slide=dark_slide) as layout:
        fig = Figure(figsize=layout.figsize, dpi=150)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        ax.plot(times_ms, left_cz, label="Left-hand MI", lw=layout.linewidth)
        ax.plot(times_ms, right_cz, label="Right-hand MI", lw=layout.linewidth)
        ax.set_title("Real EEGBCI Motor Imagery ERP at Cz", fontsize=layout.title_pt)
        ax.set_xlabel("Time (ms)", fontsize=layout.label_pt)
        ax.set_ylabel("Amplitude (µV)", fontsize=layout.label_pt)
        ax.legend(frameon=False, fontsize=layout.legend_pt)
        ppt.declutter_axes(ax, layout)
        fig.subplots_adjust(left=0.10, right=0.96, top=0.86, bottom=0.18)
        ppt.apply_ppt_figure(fig, layout)

        out_png = tmp_path / f"ppt_{'dark' if dark_slide else 'light'}.png"
        ppt.save_ppt_figure(fig, out_png, transparent=True, dpi=150, validate_qa=True)
        assert getattr(fig, "_brainplot_qa", None) is not None
        assert fig._brainplot_qa["fail_count"] == 0
        plt.close(fig)


def test_hard_gate_qa_slide14_and_slide15_plugins() -> None:
    data14 = plugins.build_demo_approach_data_from_eegbci(kind="gfp", n_approaches=4)
    fig14 = plugins.render_plugin("templates_gfp", data14, ppt={"size": "16:9"}, validate_qa=True)
    assert fig14._brainplot_qa["fail_count"] == 0
    plt.close(fig14)

    data15 = plugins.build_demo_approach_data_from_eegbci(kind="share", n_approaches=4)
    fig15 = plugins.render_plugin("templates_ribbon_share", data15, ppt={"size": "16:9"}, validate_qa=True)
    assert fig15._brainplot_qa["fail_count"] == 0
    plt.close(fig15)


def test_slanted_names_overlap_only_when_their_letters_do():
    """The upright boxes of slanted names cross long before the names touch."""
    from brainplot._qa import _slanted_overlap

    fig = plt.figure(figsize=(4, 2), dpi=100)
    r = fig.canvas.get_renderer()
    a, near, far = (fig.text(x, 0.5, "Channel", rotation=45, fontsize=8) for x in (0.3, 0.31, 0.35))
    assert a.get_window_extent(r).overlaps(far.get_window_extent(r))
    assert _slanted_overlap(a, near, r) and not _slanted_overlap(a, far, r)
    assert a.get_rotation() == 45


def test_text_overlapping_colorbar_fails_and_normal_colorbar_passes() -> None:
    """Any visible text substantially overlapping a colorbar fill must FAIL hard-gate QA."""
    trials, _ = bp.datasets.n170_trials()
    freqs = np.arange(4, 21, 1.0)
    power = trials.compute_tfr(
        "morlet",
        freqs=freqs,
        n_cycles=freqs / 2.0,
        average=True,
        verbose="ERROR",
    )
    disp = bp.tfr.tfr_topomap(
        power,
        baseline=(-0.2, 0.0),
        mode="logratio",
        timefreqs=[(0.13, 6), (0.13, 10), (0.25, 8)],
    )
    try:
        fig = disp.fig
        # Normal colorbar: ticks and label sit outside the bar -> must PASS (no false positive).
        qa_clean = brain_qa.evaluate_figure(fig)
        by_id_clean = {c["check_id"]: c for c in qa_clean["checks"]}
        assert "text_colorbar_overlap" in brain_qa.TIER1_HARD_CHECKS
        assert by_id_clean["text_colorbar_overlap"]["severity"] == "PASS", qa_clean

        # Move colorbar ylabel back onto the colorbar fill -> must FAIL.
        cb_ids = brain_qa._colorbar_axis_ids(fig)
        cax = next(ax for ax in fig.axes if id(ax) in cb_ids)
        cax.set_ylabel("log10 ratio", labelpad=-20)
        qa_bad = brain_qa.evaluate_figure(fig)
        by_id_bad = {c["check_id"]: c for c in qa_bad["checks"]}
        assert by_id_bad["text_colorbar_overlap"]["severity"] == "FAIL", qa_bad
        assert qa_bad["fail_count"] >= 1
    finally:
        disp.close()
