"""Regression tests for two-tier QA gating, Tier-1 bypass fixes, 600 DPI performance, and Display fixes."""

from __future__ import annotations

from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Ellipse
import matplotlib.pyplot as plt
import numpy as np

from brainplot import _qa as brain_qa
from brainplot._display import Display, _resolve_root_figure


def _make_fig(figsize: tuple[float, float] = (5.0, 3.5), dpi: float = 100.0, facecolor: str = "#FFFFFF") -> Figure:
    fig = Figure(figsize=figsize, dpi=dpi, facecolor=facecolor)
    FigureCanvasAgg(fig)
    return fig


def _checks_by_id(report: dict) -> dict[str, dict]:
    return {c["check_id"]: c for c in report["checks"]}


# ---------------------------------------------------------------------------
# 1. Two-tier QA gating: House-Style vs Fidelity Mode
# ---------------------------------------------------------------------------


def test_two_tier_qa_fidelity_vs_house_mode(tmp_path: Path) -> None:
    assert brain_qa.TIER1_HARD_CHECKS.isdisjoint(brain_qa.TIER2_HOUSE_CHECKS)
    assert brain_qa.HARD_GATE_CHECKS == (brain_qa.TIER1_HARD_CHECKS | brain_qa.TIER2_HOUSE_CHECKS)
    assert "axes_overlap" in brain_qa.TIER1_HARD_CHECKS
    assert "text_contrast" in brain_qa.TIER1_HARD_CHECKS
    assert brain_qa.TIER2_HOUSE_CHECKS == frozenset({"palette_accessibility", "physical_png_size"})

    # (a) Severe palette issue + wrong physical PNG size: FAIL in house, WARN in fidelity
    fig = _make_fig(figsize=(4.0, 3.0), dpi=100.0)
    ax = fig.add_subplot(111)
    x = np.linspace(0.0, 1.0, 30)
    ax.plot(x, np.sin(x), color="#778877", label="Cond A")
    ax.plot(x, np.cos(x), color="#7A8678", label="Cond B")
    ax.legend()
    bad_png = tmp_path / "wrong_size.png"
    fig.savefig(bad_png, dpi=50)

    qa_house = brain_qa.evaluate_figure(fig, png_path=bad_png, mode="house")
    by_house = _checks_by_id(qa_house)
    assert qa_house["mode"] == "house"
    assert by_house["palette_accessibility"]["severity"] == "FAIL"
    assert by_house["physical_png_size"]["severity"] == "FAIL"
    assert qa_house["fail_count"] >= 2

    qa_fid = brain_qa.evaluate_figure(fig, png_path=bad_png, mode="fidelity")
    by_fid = _checks_by_id(qa_fid)
    assert qa_fid["mode"] == "fidelity"
    assert by_fid["palette_accessibility"]["severity"] == "WARN"
    assert by_fid["physical_png_size"]["severity"] == "WARN"
    assert qa_fid["fail_count"] == 0, qa_fid
    plt.close(fig)

    # (b) text_contrast < 3.0 MUST remain Tier-1 FAIL even in Fidelity Mode
    fig = _make_fig(figsize=(4.0, 3.0), dpi=100.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.plot(x, np.sin(x), color="#0072B2")
    ax.set_title("Unreadable Light Gray Title", color="#E5E7EB")

    qa_fid_tc = brain_qa.evaluate_figure(fig, mode="fidelity")
    by_fid_tc = _checks_by_id(qa_fid_tc)
    assert by_fid_tc["text_contrast"]["severity"] == "FAIL", qa_fid_tc
    assert qa_fid_tc["fail_count"] >= 1
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Tier-1 Bypass Fixes
# ---------------------------------------------------------------------------


def test_axes_overlap_non_inset_vs_twinx_and_inset() -> None:
    x = np.linspace(0.0, 1.0, 30)

    # (a) Overlapping non-inset axes -> FAIL in both house and fidelity modes
    fig = _make_fig(figsize=(5.0, 3.5), dpi=100.0)
    ax1 = fig.add_axes([0.10, 0.15, 0.55, 0.70])
    ax2 = fig.add_axes([0.35, 0.15, 0.55, 0.70])
    ax1.plot(x, np.sin(x), color="#0072B2")
    ax2.plot(x, np.cos(x), color="#D55E00")

    for mode in ("house", "fidelity"):
        qa = brain_qa.evaluate_figure(fig, mode=mode)
        by_id = _checks_by_id(qa)
        assert by_id["axes_overlap"]["severity"] == "FAIL", qa
    plt.close(fig)

    # (b) Twinned axes (twinx) -> PASS axes_overlap
    fig = _make_fig(figsize=(5.0, 3.5), dpi=100.0)
    ax1 = fig.add_subplot(111)
    ax2 = ax1.twinx()
    ax1.plot(x, np.sin(x), color="#0072B2")
    ax2.plot(x, np.cos(x), color="#D55E00")
    qa_twin = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_twin)["axes_overlap"]["severity"] == "PASS", qa_twin
    plt.close(fig)

    # (c) Intentional inset axes -> PASS axes_overlap
    fig = _make_fig(figsize=(5.0, 3.5), dpi=100.0)
    ax = fig.add_subplot(111)
    ax.plot(x, np.sin(x), color="#0072B2")
    ax_in = ax.inset_axes([0.55, 0.55, 0.35, 0.35])
    ax_in.plot(x, np.cos(x), color="#D55E00")
    qa_inset = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_inset)["axes_overlap"]["severity"] == "PASS", qa_inset
    plt.close(fig)


def test_per_panel_missing_colorbar() -> None:
    rng = np.random.default_rng(7)
    data_a = rng.normal(size=(8, 8))
    data_b = rng.normal(loc=5.0, scale=2.0, size=(8, 8))

    # (a) Panel 0 has a colorbar, Panel 1 is a heatmap missing its colorbar -> FAIL
    fig = _make_fig(figsize=(7.0, 3.2), dpi=100.0)
    ax0, ax1 = fig.subplots(1, 2)
    im0 = ax0.imshow(data_a, cmap="viridis")
    fig.colorbar(im0, ax=ax0)
    ax1.imshow(data_b, cmap="plasma")
    fig.tight_layout()

    qa = brain_qa.evaluate_figure(fig)
    by_id = _checks_by_id(qa)
    assert by_id["missing_colorbar"]["severity"] == "FAIL", qa
    assert any(d["panel_id"] == "panel_1" for d in by_id["missing_colorbar"]["diagnostics"])
    plt.close(fig)

    # (b) Shared colorbar explicitly spanning ax=[ax0, ax1] -> PASS
    fig = _make_fig(figsize=(7.0, 3.2), dpi=100.0)
    ax0, ax1 = fig.subplots(1, 2)
    im0 = ax0.imshow(data_a, cmap="viridis", vmin=-2.0, vmax=2.0)
    ax1.imshow(data_a * 0.8, cmap="viridis", vmin=-2.0, vmax=2.0)
    fig.colorbar(im0, ax=[ax0, ax1])
    qa_shared = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_shared)["missing_colorbar"]["severity"] == "PASS", qa_shared
    plt.close(fig)

    # (c) Shared topomap row colorbar with matching scale -> PASS
    fig = _make_fig(figsize=(7.0, 3.0), dpi=100.0)
    ax0, ax1 = fig.subplots(1, 2)
    ax0._brainplot_is_topomap = True
    ax1._brainplot_is_topomap = True
    ax0.set_aspect("equal", adjustable="box")
    ax1.set_aspect("equal", adjustable="box")
    im0 = ax0.imshow(data_a, cmap="RdBu_r", vmin=-2.0, vmax=2.0)
    ax1.imshow(data_a * 0.5, cmap="RdBu_r", vmin=-2.0, vmax=2.0)
    fig.colorbar(im0, ax=ax1)
    qa_topo = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_topo)["missing_colorbar"]["severity"] == "PASS", qa_topo
    plt.close(fig)


def test_legend_enforcement_removes_bypasses_and_fixes_fuzzy_matching() -> None:
    x = np.linspace(0.0, 1.0, 30)

    # (a) Single-panel figure with 2 unlabeled distinct colored curves and no legend -> FAIL (len >= 2 bypass removed)
    fig = _make_fig(figsize=(4.5, 3.0), dpi=100.0)
    ax = fig.add_subplot(111)
    ax.plot(x, np.sin(x), color="#0072B2")
    ax.plot(x, np.cos(x), color="#D55E00")
    qa_single = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_single)["missing_legend"]["severity"] == "FAIL", qa_single
    plt.close(fig)

    # (b) > 12 lines with 2+ distinct colored curves and no legend -> FAIL (> 12 bypass removed)
    fig = _make_fig(figsize=(4.5, 3.0), dpi=100.0)
    ax = fig.add_subplot(111)
    for idx in range(15):
        color = "#0072B2" if idx % 2 == 0 else "#D55E00"
        ax.plot(x, np.sin(x + 0.1 * idx), color=color)
    qa_many = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_many)["missing_legend"]["severity"] == "FAIL", qa_many
    plt.close(fig)

    # (c) > 12 neutral gray butterfly traces do NOT trigger missing_legend -> PASS
    fig = _make_fig(figsize=(4.5, 3.0), dpi=100.0)
    ax = fig.add_subplot(111)
    for idx in range(16):
        ax.plot(x, np.sin(x + 0.1 * idx), color="#777777", alpha=0.5)
    qa_bfly = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_bfly)["missing_legend"]["severity"] == "PASS", qa_bfly
    plt.close(fig)

    # (d) Fuzzy legend matching bug fixed: "A" must NOT match "AB"; single "AB" must NOT cover ["A", "B"]
    assert not brain_qa._legend_covers_labels(["A", "C"], {"AB", "CD"})
    assert not brain_qa._legend_covers_labels(["A", "B"], {"AB"})
    assert brain_qa._legend_covers_labels(["Left", "Right"], {"Left (n=12)", "Right (n=12)"})
    assert brain_qa._legend_covers_labels(["Cond A", "Cond B"], {"cond a", "COND B"})


def test_blank_canvas_detection_at_600_dpi_with_spines_grid_and_reflines() -> None:
    x = np.linspace(-0.2, 0.8, 80)

    # (a) 600 DPI with 2pt spines, 0ms axvline, axhline, grid lines, and white-on-white curve -> FAIL
    fig = _make_fig(figsize=(4.0, 3.0), dpi=600.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    for spine in ax.spines.values():
        spine.set_linewidth(2.0)
    ax.axvline(0.0, color="#64748B", ls="--", lw=1.0)
    ax.axhline(0.0, color="#64748B", ls=":", lw=1.0)
    ax.grid(True, color="#CBD5E1")
    ax.plot(x, np.sin(4 * x), color="#FFFFFF", lw=2.0)
    qa = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa)["empty_data_panel"]["severity"] == "FAIL", qa
    assert fig.dpi == 600.0
    plt.close(fig)

    # (b) White-on-white scatter with grid lines -> FAIL
    fig = _make_fig(figsize=(4.0, 3.0), dpi=150.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.grid(True)
    ax.scatter([0.2, 0.5, 0.8], [0.2, 0.6, 0.4], color="#FFFFFF")
    qa_sc = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_sc)["empty_data_panel"]["severity"] == "FAIL", qa_sc
    plt.close(fig)

    # (c) Out-of-range curve completely outside xlim/ylim -> FAIL
    fig = _make_fig(figsize=(4.0, 3.0), dpi=150.0)
    ax = fig.add_subplot(111)
    ax.plot(x + 100.0, np.sin(x), color="#0072B2")
    ax.set_xlim(-0.2, 0.8)
    ax.set_ylim(-1.5, 1.5)
    qa_oor = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_oor)["empty_data_panel"]["severity"] == "FAIL", qa_oor
    plt.close(fig)


def test_inset_axes_are_checked_not_skipped() -> None:
    x = np.linspace(0.0, 1.0, 30)

    # (a) Blank inset axes -> FAIL empty_data_panel
    fig = _make_fig(figsize=(5.0, 3.5), dpi=100.0)
    ax = fig.add_subplot(111)
    ax.plot(x, np.sin(x), color="#0072B2")
    _ = ax.inset_axes([0.55, 0.55, 0.35, 0.35])
    qa_blank = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_blank)["empty_data_panel"]["severity"] == "FAIL", qa_blank
    plt.close(fig)

    # (b) Low-contrast text inside inset axes -> FAIL text_contrast
    fig = _make_fig(figsize=(5.0, 3.5), dpi=100.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.plot(x, np.sin(x), color="#0072B2")
    ax_in = ax.inset_axes([0.55, 0.55, 0.35, 0.35])
    ax_in.set_facecolor("#FFFFFF")
    ax_in.plot(x, np.cos(x), color="#D55E00")
    ax_in.set_title("Faint Inset", color="#F1F5F9")
    qa_tc = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_tc)["text_contrast"]["severity"] == "FAIL", qa_tc
    plt.close(fig)

    # (c) Heatmap inside inset axes without colorbar -> FAIL missing_colorbar
    fig = _make_fig(figsize=(5.0, 3.5), dpi=100.0)
    ax = fig.add_subplot(111)
    ax.plot(x, np.sin(x), color="#0072B2")
    ax_in = ax.inset_axes([0.55, 0.55, 0.35, 0.35])
    ax_in.imshow(np.arange(16, dtype=float).reshape(4, 4), cmap="viridis")
    qa_cb = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_cb)["missing_colorbar"]["severity"] == "FAIL", qa_cb
    plt.close(fig)


def test_low_contrast_curve_visibility_and_topomap_free_aspect() -> None:
    x = np.linspace(0.0, 1.0, 30)

    # (a) Low-contrast curve (#EEEEEE on white) caught via fixed background_contrasts key
    fig = _make_fig(figsize=(4.5, 3.0), dpi=100.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.plot(x, np.sin(x), color="#0072B2", label="Visible")
    ax.plot(x, np.cos(x), color="#EEEEEE", label="Nearly Invisible")
    ax.legend()
    qa_house = brain_qa.evaluate_figure(fig, mode="house")
    assert _checks_by_id(qa_house)["palette_accessibility"]["severity"] == "FAIL", qa_house
    qa_fid = brain_qa.evaluate_figure(fig, mode="fidelity")
    assert _checks_by_id(qa_fid)["palette_accessibility"]["severity"] == "WARN", qa_fid
    plt.close(fig)

    # (b) Distorted topomap fails by default, exempt when free_aspect=True
    fig = _make_fig(figsize=(6.0, 2.0), dpi=100.0)
    ax = fig.add_subplot(111)
    ax.add_patch(Circle((0.0, 0.0), 0.5, facecolor="none", edgecolor="#111111", lw=1.5))
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    ax._brainplot_is_topomap = True

    qa_default = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_default)["topomap_circularity"]["severity"] == "FAIL", qa_default
    qa_free = brain_qa.evaluate_figure(fig, free_aspect=True)
    assert _checks_by_id(qa_free)["topomap_circularity"]["severity"] == "PASS", qa_free
    plt.close(fig)


def test_non_tight_600_dpi_tiff_and_ppt_no_false_positives(tmp_path: Path) -> None:
    x = np.linspace(0.0, 1.0, 30)
    fig = _make_fig(figsize=(4.0, 3.0), dpi=100.0)
    ax = fig.add_subplot(111)
    ax.plot(x, np.sin(x), color="#0072B2")
    fig.tight_layout()

    tiff_path = tmp_path / "export_600.tiff"
    fig.savefig(tiff_path, dpi=600, bbox_inches=None, pil_kwargs={"compression": "tiff_lzw"})
    qa_tiff = brain_qa.evaluate_figure(fig, tiff_path=tiff_path, dpi=600)
    assert _checks_by_id(qa_tiff)["tiff_artifact"]["severity"] == "PASS", qa_tiff

    # PPT free-aspect export without explicit dpi= kwarg honors embedded file DPI metadata
    png_path = tmp_path / "ppt_export.png"
    fig.savefig(png_path, dpi=300, bbox_inches=None)
    qa_ppt = brain_qa.evaluate_figure(fig, png_path=png_path, tiff_path=tiff_path, mode="ppt")
    by_ppt = _checks_by_id(qa_ppt)
    assert by_ppt["physical_png_size"]["severity"] == "PASS", qa_ppt
    assert by_ppt["tiff_artifact"]["severity"] == "PASS", qa_ppt
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Circle / Ellipse Patch Crash Fix
# ---------------------------------------------------------------------------


def test_circle_and_ellipse_patches_do_not_crash_qa() -> None:
    fig = _make_fig(figsize=(4.0, 4.0), dpi=100.0)
    ax = fig.add_subplot(111)
    ax.add_patch(Circle((0.0, 0.0), 0.6, facecolor="#E0F2FE", edgecolor="#0072B2", lw=1.5))
    ax.add_patch(Ellipse((0.2, 0.1), width=0.4, height=0.2, facecolor="#FEF3C7", edgecolor="#D55E00", lw=1.2))
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    fig.tight_layout()

    qa = brain_qa.evaluate_figure(fig)
    by_id = _checks_by_id(qa)
    assert by_id["empty_data_panel"]["severity"] == "PASS", qa
    assert qa["fail_count"] == 0, qa
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. 600 DPI QA Performance (< 0.3s target, < 1.0s CI bound)
# ---------------------------------------------------------------------------


def test_600_dpi_qa_performance_under_target() -> None:
    fig = _make_fig(figsize=(7.0, 5.0), dpi=600.0)
    axes = fig.subplots(2, 2)
    x = np.linspace(-0.2, 0.8, 250)
    axes[0, 0].plot(x, np.sin(6 * x), color="#0072B2", label="Left")
    axes[0, 0].plot(x, np.cos(6 * x), color="#D55E00", label="Right")
    axes[0, 0].legend()
    axes[0, 0].set_title("ERP")
    rng = np.random.default_rng(42)
    im1 = axes[0, 1].imshow(rng.normal(size=(30, 30)), cmap="viridis")
    fig.colorbar(im1, ax=axes[0, 1])
    axes[0, 1].set_title("TFR")
    axes[1, 0].plot(x, np.exp(-x), color="#0072B2")
    axes[1, 0].set_title("GFP")
    im2 = axes[1, 1].imshow(rng.normal(size=(30, 30)), cmap="plasma")
    fig.colorbar(im2, ax=axes[1, 1])
    axes[1, 1].set_title("Cluster")
    fig.tight_layout()

    # Warm up font/renderer caches once
    _ = brain_qa.evaluate_figure(fig)

    t0 = time.perf_counter()
    qa = brain_qa.evaluate_figure(fig)
    elapsed = time.perf_counter() - t0

    assert fig.dpi == 600.0
    assert qa["fail_count"] == 0, qa
    assert elapsed < 0.5, f"600 DPI QA took {elapsed:.3f}s (target < 0.3s, bound < 0.5s)"
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Display SubFigure, QA Context Preservation, and Immutability
# ---------------------------------------------------------------------------


def test_display_wrap_display_with_subfigures_and_old_mpl_fallback() -> None:
    fig = _make_fig(figsize=(7.0, 3.5), dpi=100.0)
    subfigs = fig.subfigures(1, 2)
    ax0 = subfigs[0].subplots()
    ax1 = subfigs[1].subplots()
    x = np.linspace(0.0, 1.0, 20)
    ax0.plot(x, np.sin(x), color="#0072B2")
    ax1.plot(x, np.cos(x), color="#D55E00")

    disp_sf = Display._wrap_display(subfigs[0], kind="erp")
    assert disp_sf.fig is fig
    assert disp_sf.ax is ax0

    disp_ax = Display._wrap_display(ax1, kind="erp")
    assert disp_ax.fig is fig
    assert disp_ax.ax is ax1

    # Simulate older Matplotlib object where get_figure() does not accept root=True
    class _LegacySubFig:
        def __init__(self, parent):
            self._parent = parent

        def get_figure(self):
            return self._parent

    class _LegacyAxes:
        def __init__(self, subfig):
            self._sf = subfig

        def get_figure(self):
            return self._sf

    assert _resolve_root_figure(_LegacyAxes(_LegacySubFig(fig))) is fig
    plt.close(fig)


def test_display_save_and_auto_repair_preserve_qa_context_and_rcparams(tmp_path: Path) -> None:
    rc_before = dict(plt.rcParams)
    x = np.linspace(0.0, 1.0, 30)

    # (a) Display.save preserves mode="fidelity" & free_aspect=True from fig/meta
    fig = _make_fig(figsize=(6.0, 2.0), dpi=100.0)
    ax = fig.add_subplot(111)
    ax.plot(x, np.sin(x), color="#778877", label="Cond A")
    ax.plot(x, np.cos(x), color="#7A8678", label="Cond B")
    ax.legend()
    ax._brainplot_is_topomap = True  # distorted aspect, should pass because free_aspect=True
    fig._brainplot_qa_mode = "fidelity"
    fig._brainplot_ppt_free_aspect = True
    fig.tight_layout()

    disp = Display(fig, ax, kind="topomap")
    out_png = tmp_path / "fidelity_save.png"
    written = disp.save(out_png, dpi=150, bbox_inches=None, validate_qa=True)
    assert written == out_png and out_png.is_file()
    qa = disp.meta["qa"]
    assert qa["mode"] == "fidelity"
    assert _checks_by_id(qa)["palette_accessibility"]["severity"] == "WARN"
    assert _checks_by_id(qa)["topomap_circularity"]["severity"] == "PASS"
    assert qa["fail_count"] == 0

    # Ensure an explicit plugin argument on Display.save is forwarded to evaluate_figure
    disp_plugin = Display(fig, ax, kind="topomap", meta={"mode": "fidelity", "free_aspect": True})
    try:
        disp_plugin.save(tmp_path / "plugin_save.png", dpi=150, bbox_inches=None, plugin="__missing_plugin__")
        raise AssertionError("Expected KeyError for unknown explicit plugin")
    except KeyError:
        pass

    # Ensure only the requested output files were created (no unrelated directories)
    assert all(p.is_file() for p in tmp_path.iterdir())
    plt.close(fig)

    # (b) auto_repair_layout forwards mode, free_aspect, and plugin
    def _render(_overrides: dict) -> Figure:
        f = _make_fig(figsize=(6.0, 2.0), dpi=100.0)
        a = f.add_subplot(111)
        a.plot(x, np.sin(x), color="#778877", label="Cond A")
        a.plot(x, np.cos(x), color="#7A8678", label="Cond B")
        a.legend()
        a._brainplot_is_topomap = True
        f.tight_layout()
        return f

    repaired_fig, repaired_qa = brain_qa.auto_repair_layout(
        _render,
        spec={},
        mode="fidelity",
        free_aspect=True,
    )
    assert repaired_qa["mode"] == "fidelity"
    assert _checks_by_id(repaired_qa)["palette_accessibility"]["severity"] == "WARN"
    assert _checks_by_id(repaired_qa)["topomap_circularity"]["severity"] == "PASS"
    assert repaired_qa["fail_count"] == 0
    plt.close(repaired_fig)

    try:
        brain_qa.auto_repair_layout(_render, spec={}, mode="fidelity", free_aspect=True, plugin="__missing_plugin__")
        raise AssertionError("Expected KeyError for unknown explicit plugin in auto_repair_layout")
    except KeyError:
        pass

    # Global plt.rcParams must remain untouched
    assert dict(plt.rcParams) == rc_before


# ---------------------------------------------------------------------------
# 6. Round 1 Review Regression Tests
# ---------------------------------------------------------------------------


def test_multichannel_colored_butterfly_exemption_and_decoding_default_legend() -> None:
    import brainplot as bp

    x = np.linspace(-0.2, 0.8, 40)

    # (a) 16-channel colored butterfly/spaghetti overlay (>12 lines, >=4 distinct colors) -> PASS missing_legend
    fig = _make_fig(figsize=(5.0, 3.0), dpi=100.0)
    ax = fig.add_subplot(111)
    cmap = plt.get_cmap("turbo")
    for ch in range(16):
        ax.plot(x, np.sin(5 * x + 0.2 * ch), color=cmap(ch / 15.0))
    qa_bfly = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_bfly)["missing_legend"]["severity"] == "PASS", qa_bfly
    plt.close(fig)

    # (b) >12 traces grouped into 3 condition colors (2 <= distinct_colors <= 3) -> still FAIL missing_legend
    fig = _make_fig(figsize=(5.0, 3.0), dpi=100.0)
    ax = fig.add_subplot(111)
    cond_colors = ["#0072B2", "#D55E00", "#009E73"]
    for subj in range(18):
        ax.plot(x, np.sin(4 * x + 0.1 * subj), color=cond_colors[subj % 3])
    qa_cond = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_cond)["missing_legend"]["severity"] == "FAIL", qa_cond
    plt.close(fig)

    # (c) Single-panel 4-curve decoding plot without explicit labels gets clean default legend and passes QA
    rng = np.random.default_rng(123)
    scores_4x40 = 0.5 + 0.15 * np.sin(np.linspace(0, 3, 40))[None, :] + 0.02 * rng.normal(size=(4, 40))
    disp = bp.decoding.plot(x, scores_4x40, chance=0.5)
    try:
        leg = disp.ax.get_legend()
        assert leg is not None
        leg_texts = [t.get_text() for t in leg.get_texts()]
        assert leg_texts == ["Series 1", "Series 2", "Series 3", "Series 4"]
        qa_dec = brain_qa.evaluate_figure(disp.fig)
        assert _checks_by_id(qa_dec)["missing_legend"]["severity"] == "PASS", qa_dec
    finally:
        disp.close()


def test_standalone_scalar_mappable_cax_colorbar() -> None:
    rng = np.random.default_rng(9)
    data = rng.normal(size=(8, 8))

    # (a) Matching standalone ScalarMappable on cax -> PASS missing_colorbar
    fig = _make_fig(figsize=(5.5, 3.2), dpi=100.0)
    ax = fig.add_axes([0.10, 0.15, 0.68, 0.72])
    cax = fig.add_axes([0.82, 0.15, 0.04, 0.72])
    ax.imshow(data, cmap="RdBu_r", vmin=-2.0, vmax=2.0)
    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(vmin=-2.0, vmax=2.0))
    fig.colorbar(sm, cax=cax)
    qa_ok = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_ok)["missing_colorbar"]["severity"] == "PASS", qa_ok
    plt.close(fig)

    # (b) Mismatched standalone ScalarMappable on cax -> FAIL missing_colorbar
    fig = _make_fig(figsize=(5.5, 3.2), dpi=100.0)
    ax = fig.add_axes([0.10, 0.15, 0.68, 0.72])
    cax = fig.add_axes([0.82, 0.15, 0.04, 0.72])
    ax.imshow(data, cmap="viridis", vmin=0.0, vmax=10.0)
    sm_wrong = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(vmin=-2.0, vmax=2.0))
    fig.colorbar(sm_wrong, cax=cax)
    qa_bad = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_bad)["missing_colorbar"]["severity"] == "FAIL", qa_bad
    plt.close(fig)


def test_white_on_white_bar_and_fill_between_with_grid_and_axvline() -> None:
    # (a) White-on-white bar chart + grid + axvline -> FAIL empty_data_panel
    fig = _make_fig(figsize=(4.5, 3.0), dpi=120.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.grid(True, color="#CBD5E1")
    ax.axvline(0.5, color="#64748B", ls="--")
    ax.bar([0, 1, 2], [1.0, 2.0, 1.5], color="#FFFFFF", edgecolor="#FFFFFF")
    qa_bar = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_bar)["empty_data_panel"]["severity"] == "FAIL", qa_bar
    plt.close(fig)

    # (b) White-on-white fill_between + grid + axvline -> FAIL empty_data_panel
    fig = _make_fig(figsize=(4.5, 3.0), dpi=120.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    x = np.linspace(0.0, 1.0, 40)
    ax.grid(True, color="#CBD5E1")
    ax.axvline(0.5, color="#64748B", ls="--")
    ax.fill_between(x, 0.0, np.sin(np.pi * x), color="#FFFFFF")
    qa_fb = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_fb)["empty_data_panel"]["severity"] == "FAIL", qa_fb
    plt.close(fig)


def test_display_qa_unknown_plugin_lenient_missing_png_fidelity_and_free_aspect_false(tmp_path: Path) -> None:
    x = np.linspace(0.0, 1.0, 30)

    # (a) Display.qa() with unknown fig._brainplot_plugin and plugin=None does NOT raise KeyError
    fig = _make_fig(figsize=(4.5, 3.0), dpi=100.0)
    ax = fig.add_subplot(111)
    ax.plot(x, np.sin(x), color="#0072B2")
    fig._brainplot_plugin = "__unknown_custom_tag__"
    disp = Display(fig, ax, kind="erp")
    qa_lenient = disp.qa()
    assert qa_lenient["fail_count"] == 0, qa_lenient

    # Explicit unknown plugin= MUST still raise KeyError
    try:
        disp.qa(plugin="__unknown_custom_tag__")
        raise AssertionError("Expected KeyError for explicit unknown plugin")
    except KeyError:
        pass

    # (b) Missing png_path in fidelity mode stays FAIL + needs_fix (does not silently pass)
    missing_png = tmp_path / "does_not_exist.png"
    qa_missing = brain_qa.evaluate_figure(fig, png_path=missing_png, mode="fidelity")
    by_missing = _checks_by_id(qa_missing)
    assert by_missing["physical_png_size"]["severity"] == "FAIL", qa_missing
    assert by_missing["physical_png_size"]["status"] == "needs_fix", qa_missing
    assert qa_missing["fail_count"] >= 1
    plt.close(fig)

    # (c) Explicit free_aspect=False overrides fig._brainplot_ppt_free_aspect = True
    fig = _make_fig(figsize=(6.0, 2.0), dpi=100.0)
    ax = fig.add_subplot(111)
    ax.add_patch(Circle((0.0, 0.0), 0.5, facecolor="none", edgecolor="#111111", lw=1.5))
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    ax._brainplot_is_topomap = True
    fig._brainplot_ppt_free_aspect = True

    qa_inherited = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_inherited)["topomap_circularity"]["severity"] == "PASS", qa_inherited

    qa_override = brain_qa.evaluate_figure(fig, free_aspect=False)
    assert _checks_by_id(qa_override)["topomap_circularity"]["severity"] == "FAIL", qa_override
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Round 2 Review Regression Tests
# ---------------------------------------------------------------------------


def test_out_of_view_poly_and_line_collections_and_white_line_collection_fail_empty_panel() -> None:
    from matplotlib.collections import LineCollection

    x = np.linspace(0.0, 1.0, 40)

    # (a) Out-of-view PolyCollection (fill_between shifted +100) + grid + axvline -> FAIL empty_data_panel
    fig = _make_fig(figsize=(4.5, 3.0), dpi=120.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.grid(True, color="#CBD5E1")
    ax.axvline(0.5, color="#64748B", ls="--")
    ax.fill_between(x + 100.0, 0.0, np.sin(np.pi * x), color="#0072B2", alpha=0.5)
    # Also add a white-on-white line to confirm out-of-view PolyCollection does NOT set has_backdrop_fill
    ax.plot(x, np.sin(np.pi * x), color="#FFFFFF")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.2, 1.2)
    qa_poly_oov = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_poly_oov)["empty_data_panel"]["severity"] == "FAIL", qa_poly_oov
    plt.close(fig)

    # (b) Out-of-view LineCollection (vlines shifted +100) + grid + axvline -> FAIL empty_data_panel
    fig = _make_fig(figsize=(4.5, 3.0), dpi=120.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.grid(True, color="#CBD5E1")
    ax.axvline(0.5, color="#64748B", ls="--")
    ax.vlines([100.2, 100.5, 100.8], 0.0, 1.0, color="#0072B2", lw=2.0)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.2)
    qa_lc_oov = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_lc_oov)["empty_data_panel"]["severity"] == "FAIL", qa_lc_oov
    plt.close(fig)

    # (c) White-on-white LineCollection (in-view vlines / LineCollection) + grid + axvline -> FAIL empty_data_panel
    fig = _make_fig(figsize=(4.5, 3.0), dpi=120.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.grid(True, color="#CBD5E1")
    ax.axvline(0.5, color="#64748B", ls="--")
    ax.vlines([0.2, 0.5, 0.8], 0.0, 1.0, color="#FFFFFF", lw=2.0)
    lc = LineCollection([[(0.1, 0.2), (0.9, 0.8)]], colors=["#FFFFFF"], linewidths=2.0)
    ax.add_collection(lc)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.2)
    qa_lc_white = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_lc_white)["empty_data_panel"]["severity"] == "FAIL", qa_lc_white
    plt.close(fig)

    # (d) Control: visible in-view LineCollection -> PASS empty_data_panel
    fig = _make_fig(figsize=(4.5, 3.0), dpi=120.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.vlines([0.2, 0.5, 0.8], 0.0, 1.0, color="#0072B2", lw=2.0)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.2)
    qa_lc_ok = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_lc_ok)["empty_data_panel"]["severity"] == "PASS", qa_lc_ok
    plt.close(fig)


def test_wrap_display_outer_subfigure_with_nested_subfigures() -> None:
    root_fig = _make_fig(figsize=(6.0, 4.0), dpi=100.0)
    outer_sf = root_fig.subfigures(1, 1)
    inner_left, inner_right = outer_sf.subfigures(1, 2)
    ax_left = inner_left.add_subplot(111)
    ax_right = inner_right.add_subplot(111)
    ax_left.plot([0, 1], [0, 1], color="#0072B2")
    ax_right.plot([0, 1], [1, 0], color="#D55E00")

    # Outer SubFigure owns no direct axes, only nested subfigures
    assert list(outer_sf.axes) == []

    disp = Display._wrap_display(outer_sf, kind="erp")
    assert disp.fig is root_fig
    assert disp.axes == [ax_left, ax_right]
    assert disp.ax is ax_left
    plt.close(root_fig)


# ---------------------------------------------------------------------------
# 8. Round 3 Review Regression Tests
# ---------------------------------------------------------------------------


def test_out_of_view_and_invisible_scatter_and_line_fail_empty_panel() -> None:
    # (a) Out-of-view scatter with color= + grid + axvline -> FAIL empty_data_panel
    fig = _make_fig(figsize=(4.5, 3.0), dpi=120.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.grid(True, color="#CBD5E1")
    ax.axvline(0.5, color="#64748B", ls="--")
    ax.scatter([100.2, 100.5, 100.8], [0.2, 0.5, 0.8], color="#0072B2")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    qa_sc_oov = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_sc_oov)["empty_data_panel"]["severity"] == "FAIL", qa_sc_oov
    plt.close(fig)

    # (b) Out-of-view scatter with c=array + grid + axvline -> FAIL empty_data_panel
    fig = _make_fig(figsize=(4.5, 3.0), dpi=120.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.grid(True, color="#CBD5E1")
    ax.axvline(0.5, color="#64748B", ls="--")
    sc_oov_c = ax.scatter([100.2, 100.5, 100.8], [0.2, 0.5, 0.8], c=[1.0, 2.0, 3.0], cmap="viridis")
    fig.colorbar(sc_oov_c, ax=ax)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    qa_sc_oov_c = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_sc_oov_c)["empty_data_panel"]["severity"] == "FAIL", qa_sc_oov_c
    plt.close(fig)

    # (c) White-on-white scatter with non-white edgecolor but linewidths=0.0 + grid -> FAIL empty_data_panel
    fig = _make_fig(figsize=(4.5, 3.0), dpi=120.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.grid(True, color="#CBD5E1")
    ax.scatter([0.2, 0.5, 0.8], [0.2, 0.6, 0.4], facecolor="#FFFFFF", edgecolor="#0072B2", linewidths=0.0)
    qa_sc_lw0 = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_sc_lw0)["empty_data_panel"]["severity"] == "FAIL", qa_sc_lw0
    plt.close(fig)

    # (d) Zero-size scatter (s=0.0) + grid -> FAIL empty_data_panel
    fig = _make_fig(figsize=(4.5, 3.0), dpi=120.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.grid(True, color="#CBD5E1")
    ax.scatter([0.2, 0.5, 0.8], [0.2, 0.6, 0.4], s=0.0, color="#0072B2")
    qa_sc_s0 = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_sc_s0)["empty_data_panel"]["severity"] == "FAIL", qa_sc_s0
    plt.close(fig)

    # (e) Invisible Line2D (linewidth=0.0, marker="None") + grid -> FAIL empty_data_panel
    fig = _make_fig(figsize=(4.5, 3.0), dpi=120.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.grid(True, color="#CBD5E1")
    ax.plot([0.1, 0.5, 0.9], [0.2, 0.8, 0.4], color="#0072B2", linewidth=0.0, marker="None")
    qa_line_lw0 = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_line_lw0)["empty_data_panel"]["severity"] == "FAIL", qa_line_lw0
    plt.close(fig)

    # (f) Control: legitimate visible scatter (color= and c=array with colorbar) -> PASS
    fig = _make_fig(figsize=(4.5, 3.0), dpi=120.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.scatter([0.2, 0.5, 0.8], [0.2, 0.6, 0.4], color="#0072B2")
    qa_sc_ok = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_sc_ok)["empty_data_panel"]["severity"] == "PASS", qa_sc_ok
    assert qa_sc_ok["fail_count"] == 0, qa_sc_ok
    plt.close(fig)

    fig = _make_fig(figsize=(5.0, 3.0), dpi=120.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    sc_c = ax.scatter([0.2, 0.5, 0.8], [0.2, 0.6, 0.4], c=[1.0, 2.0, 3.0], cmap="viridis")
    fig.colorbar(sc_c, ax=ax)
    fig.tight_layout()
    qa_sc_c_ok = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_sc_c_ok)["empty_data_panel"]["severity"] == "PASS", qa_sc_c_ok
    assert qa_sc_c_ok["fail_count"] == 0, qa_sc_c_ok
    plt.close(fig)


# ---------------------------------------------------------------------------
# 9. Anti-Gaming Blind-Spot Fix #1 Adversarial Regression Tests
# ---------------------------------------------------------------------------


def test_default_fail_closed_save_and_render_plugin_leave_no_dirty_files(tmp_path: Path) -> None:
    import pytest

    from brainplot import plugins, ppt

    # (a) Display.save() defaults to validate_qa=True: blocks blank figure and leaves no file on disk
    blank_fig = _make_fig(figsize=(4.5, 3.0), dpi=100.0)
    blank_ax = blank_fig.add_subplot(111)
    disp = Display(blank_fig, blank_ax, kind="erp")

    new_target = tmp_path / "should_not_exist.png"
    with pytest.raises(ValueError, match="Hard-gate QA failed"):
        disp.save(new_target, dpi=150)
    assert not new_target.exists(), "Failed Display.save() must not leave a new file on disk"

    # Existing file at target path must NOT be clobbered on QA failure
    existing_target = tmp_path / "existing.png"
    sentinel_bytes = b"ORIGINAL_GOOD_PNG_SENTINEL"
    existing_target.write_bytes(sentinel_bytes)
    with pytest.raises(ValueError, match="Hard-gate QA failed"):
        disp.save(existing_target, dpi=150)
    assert existing_target.read_bytes() == sentinel_bytes, "Failed Display.save() must not clobber existing file"

    # Multi-format Display.save() also leaves no dirty files on failure
    multi_stem = tmp_path / "multi_fail"
    with pytest.raises(ValueError, match="Hard-gate QA failed"):
        disp.save(multi_stem, formats=("png", "svg"), dpi=150)
    assert not (tmp_path / "multi_fail.png").exists()
    assert not (tmp_path / "multi_fail.svg").exists()

    # Explicit validate_qa=False opt-out writes file and records QA metadata without raising
    optout_target = tmp_path / "optout_blank.png"
    written = disp.save(optout_target, dpi=150, validate_qa=False)
    assert written == optout_target and optout_target.is_file()
    assert disp.meta["qa"]["fail_count"] > 0
    assert blank_fig._brainplot_qa["fail_count"] > 0
    plt.close(blank_fig)

    # (b) save_ppt_figure() defaults to validate_qa=True: blocks blank figure and leaves no dirty/clobbered file
    ppt_blank = _make_fig(figsize=(4.5, 3.0), dpi=100.0)
    ppt_blank.add_subplot(111)

    ppt_new = tmp_path / "ppt_blank.png"
    with pytest.raises(ValueError, match="PPT figure failed hard-gate QA"):
        ppt.save_ppt_figure(ppt_blank, ppt_new, dpi=150)
    assert not ppt_new.exists(), "Failed save_ppt_figure() must not leave a new file on disk"

    ppt_existing = tmp_path / "ppt_existing.png"
    ppt_existing.write_bytes(sentinel_bytes)
    with pytest.raises(ValueError, match="PPT figure failed hard-gate QA"):
        ppt.save_ppt_figure(ppt_blank, ppt_existing, dpi=150)
    assert ppt_existing.read_bytes() == sentinel_bytes, "Failed save_ppt_figure() must not clobber existing file"

    ppt_optout = tmp_path / "ppt_optout.png"
    saved_ppt = ppt.save_ppt_figure(ppt_blank, ppt_optout, dpi=150, validate_qa=False)
    assert saved_ppt == ppt_optout and ppt_optout.is_file()
    assert ppt_blank._brainplot_qa["fail_count"] > 0
    plt.close(ppt_blank)

    # (c) render_plugin() defaults to validate_qa=True: blocks blank plugin figure; validate_qa=False opts out
    plugin_name = "_test_blank_fail_closed_plugin"
    created_figs: list[Figure] = []

    def _render_blank(_data, *, ax=None, fig=None, ppt=None, **_kw):
        f = _make_fig(figsize=(4.0, 3.0), dpi=100.0)
        f.add_subplot(111)
        created_figs.append(f)
        return f

    plugins.register_plugin(
        plugins.PlotPlugin(
            name=plugin_name,
            title="Adversarial Blank Plugin",
            description="Adversarial blank plugin for fail-closed QA test",
            domain="erp",
            data_formats=("dict",),
            required_fields=("x",),
            renderer=_render_blank,
        ),
        overwrite=True,
    )
    try:
        with pytest.raises(ValueError, match="failed hard-gate QA"):
            plugins.render_plugin(plugin_name, {"x": [1, 2, 3]})
        fig_optout = plugins.render_plugin(plugin_name, {"x": [1, 2, 3]}, validate_qa=False)
        assert fig_optout._brainplot_qa["fail_count"] > 0
    finally:
        plugins._REGISTRY.pop(plugin_name, None)
        for f in created_figs:
            plt.close(f)


def test_reference_line_cannot_bypass_off_viewport_diagonal_or_all_white_image() -> None:
    # (a) Off-viewport diagonal whose bbox overlaps [0, 1] x [0, 1] + ax.axvline(0.5) -> FAIL
    fig = _make_fig(figsize=(4.5, 3.0), dpi=120.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.plot([0.0, 3.0], [3.0, 0.0], color="#0072B2", lw=2.0)
    ref_line = ax.axvline(0.5, color="#64748B", ls="--", lw=1.2)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)

    qa_diag = brain_qa.evaluate_figure(fig)
    assert ref_line.get_visible() is True, "Reference line visibility must be restored after QA"
    assert qa_diag["fail_count"] > 0, qa_diag
    assert _checks_by_id(qa_diag)["empty_data_panel"]["severity"] == "FAIL", qa_diag
    plt.close(fig)

    # (b) All-white RGB image + ax.axvline(0.5) -> FAIL
    fig = _make_fig(figsize=(4.5, 3.0), dpi=120.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.imshow(np.ones((20, 20, 3), dtype=float), extent=(0.0, 1.0, 0.0, 1.0))
    ref_line_im = ax.axvline(0.5, color="#64748B", ls="--", lw=1.2)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)

    qa_white_im = brain_qa.evaluate_figure(fig)
    assert ref_line_im.get_visible() is True, "Reference line visibility must be restored after QA"
    assert qa_white_im["fail_count"] > 0, qa_white_im
    assert _checks_by_id(qa_white_im)["empty_data_panel"]["severity"] == "FAIL", qa_white_im
    plt.close(fig)

    # (c) Control: normal waveform + 0ms axvline -> PASS
    fig = _make_fig(figsize=(4.5, 3.0), dpi=120.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    t = np.linspace(-0.2, 0.8, 100)
    ax.plot(t, np.sin(6.0 * t), color="#0072B2", lw=1.8)
    ref_zero = ax.axvline(0.0, color="#64748B", ls="--", lw=1.0)
    fig.tight_layout()

    qa_ok = brain_qa.evaluate_figure(fig)
    assert ref_zero.get_visible() is True
    assert _checks_by_id(qa_ok)["empty_data_panel"]["severity"] == "PASS", qa_ok
    assert qa_ok["fail_count"] == 0, qa_ok
    plt.close(fig)


def test_multi_axes_unlabeled_colored_curves_not_masked_by_other_subplot_legend() -> None:
    x = np.linspace(0.0, 1.0, 40)

    # (a) Subplot 1 has local legend; subplot 2 has 2 unlabeled colored curves and NO legend -> FAIL on panel_1
    fig = _make_fig(figsize=(7.5, 3.2), dpi=100.0)
    ax0, ax1 = fig.subplots(1, 2)
    ax0.plot(x, np.sin(4 * x), color="#0072B2", label="Go")
    ax0.plot(x, np.cos(4 * x), color="#D55E00", label="Odd")
    ax0.legend()

    ax1.plot(x, np.sin(2 * x), color="#0072B2")
    ax1.plot(x, np.cos(2 * x), color="#D55E00")
    fig.tight_layout()

    qa_missing = brain_qa.evaluate_figure(fig)
    leg_chk = _checks_by_id(qa_missing)["missing_legend"]
    assert leg_chk["severity"] == "FAIL", qa_missing
    assert leg_chk["panel_id"] == "panel_1", qa_missing
    assert any(d.get("panel_id") == "panel_1" for d in leg_chk["diagnostics"]), leg_chk
    plt.close(fig)

    # (b) Same two subplots covered by a figure-level shared legend -> PASS
    fig = _make_fig(figsize=(7.5, 3.6), dpi=100.0)
    ax0, ax1 = fig.subplots(1, 2)
    (l0,) = ax0.plot(x, np.sin(4 * x), color="#0072B2")
    (l1,) = ax0.plot(x, np.cos(4 * x), color="#D55E00")
    ax1.plot(x, np.sin(2 * x), color="#0072B2")
    ax1.plot(x, np.cos(2 * x), color="#D55E00")
    fig.legend([l0, l1], ["Go", "Odd"], loc="upper center", ncol=2)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.88])

    qa_shared = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_shared)["missing_legend"]["severity"] == "PASS", qa_shared
    assert qa_shared["fail_count"] == 0, qa_shared
    plt.close(fig)

    # (c) Duplicate legend strings like ["A", "A"] and ["A", "a"] must NOT satisfy >= 2 distinct colored curves
    for dup_labels in (["A", "A"], ["A", "a"]):
        fig = _make_fig(figsize=(4.5, 3.0), dpi=100.0)
        ax = fig.add_subplot(111)
        (l0,) = ax.plot(x, np.sin(4 * x), color="#0072B2")
        (l1,) = ax.plot(x, np.cos(4 * x), color="#D55E00")
        ax.legend([l0, l1], dup_labels)
        fig.tight_layout()

        qa_dup_leg = brain_qa.evaluate_figure(fig)
        assert _checks_by_id(qa_dup_leg)["missing_legend"]["severity"] == "FAIL", (dup_labels, qa_dup_leg)
        plt.close(fig)

    # (d) Case-insensitive duplicate figure-level shared legend ["A", "a"] must NOT satisfy >= 2 colored curves
    fig = _make_fig(figsize=(4.5, 3.4), dpi=100.0)
    ax = fig.add_subplot(111)
    (l0,) = ax.plot(x, np.sin(4 * x), color="#0072B2")
    (l1,) = ax.plot(x, np.cos(4 * x), color="#D55E00")
    fig.legend([l0, l1], ["A", "a"], loc="upper center", ncol=2)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.88])

    qa_dup_fig_leg = brain_qa.evaluate_figure(fig)
    assert _checks_by_id(qa_dup_fig_leg)["missing_legend"]["severity"] == "FAIL", qa_dup_fig_leg
    plt.close(fig)


def test_axvspan_and_axhspan_cannot_bypass_empty_data_panel_and_restore_canvas() -> None:
    # (a) Off-viewport diagonal + ax.axvspan(...) -> FAIL empty_data_panel
    fig = _make_fig(figsize=(4.5, 3.0), dpi=120.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    ax.plot([0.0, 3.0], [3.0, 0.0], color="#0072B2", lw=2.0)
    vspan = ax.axvspan(0.2, 0.4, color="#00FF00", alpha=0.3)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)

    qa_vspan = brain_qa.evaluate_figure(fig)
    assert vspan.get_visible() is True, "axvspan visibility must be restored after QA"
    assert qa_vspan["fail_count"] > 0, qa_vspan
    assert _checks_by_id(qa_vspan)["empty_data_panel"]["severity"] == "FAIL", qa_vspan
    plt.close(fig)

    # (b) Blank panel + ax.axhspan(...) -> FAIL empty_data_panel
    fig = _make_fig(figsize=(4.5, 3.0), dpi=120.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    hspan = ax.axhspan(0.2, 0.4, color="#00FF00", alpha=0.3)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)

    qa_hspan = brain_qa.evaluate_figure(fig)
    assert hspan.get_visible() is True, "axhspan visibility must be restored after QA"
    assert qa_hspan["fail_count"] > 0, qa_hspan
    assert _checks_by_id(qa_hspan)["empty_data_panel"]["severity"] == "FAIL", qa_hspan
    plt.close(fig)

    # (c) Normal plot with ax.axvspan(...) -> PASS, span visibility AND canvas RGBA buffer cleanly restored
    fig = _make_fig(figsize=(4.5, 3.0), dpi=100.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    x = np.linspace(0.0, 1.0, 80)
    ax.plot(x, 0.25 + 0.1 * np.sin(6.0 * x), color="#0072B2", lw=1.8)
    span = ax.axvspan(0.2, 0.4, color="#00FF00", alpha=0.3)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    fig.tight_layout()

    fig.canvas.draw()
    before_rgba = np.asarray(fig.canvas.buffer_rgba()).copy()
    green_before = (before_rgba[:, :, 1] > 230) & (before_rgba[:, :, 0] < 210) & (before_rgba[:, :, 2] < 210)
    assert int(green_before.sum()) > 100, "Precondition: green axvspan must be rendered"

    qa_ok = brain_qa.evaluate_figure(fig)
    assert qa_ok["fail_count"] == 0, qa_ok
    assert _checks_by_id(qa_ok)["empty_data_panel"]["severity"] == "PASS", qa_ok
    assert span.get_visible() is True
    after_rgba = np.asarray(fig.canvas.buffer_rgba()).copy()
    assert np.array_equal(after_rgba, before_rgba), (
        "axvspan pixels were not cleanly restored in fig.canvas.buffer_rgba() after evaluate_figure()"
    )
    plt.close(fig)

    # (d) Normal bar plot via ax.bar(...) (including unit-square limits) still passes as real data
    for unit_limits in (False, True):
        fig = _make_fig(figsize=(4.5, 3.0), dpi=100.0, facecolor="#FFFFFF")
        ax = fig.add_subplot(111, facecolor="#FFFFFF")
        if unit_limits:
            ax.bar([0.25, 0.55, 0.8], [0.4, 0.7, 0.5], width=0.18, color="#0072B2")
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
        else:
            ax.bar([0, 1, 2], [1.2, 2.4, 1.8], color="#0072B2")
        fig.tight_layout()

        qa_bar = brain_qa.evaluate_figure(fig)
        assert _checks_by_id(qa_bar)["empty_data_panel"]["severity"] == "PASS", (unit_limits, qa_bar)
        assert qa_bar["fail_count"] == 0, (unit_limits, qa_bar)
        plt.close(fig)


def test_evaluate_figure_restores_canvas_buffer_after_hiding_reference_artists() -> None:
    fig = _make_fig(figsize=(4.5, 3.0), dpi=100.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    x = np.linspace(0.0, 1.0, 80)
    ax.plot(x, 0.25 + 0.1 * np.sin(6.0 * x), color="#0072B2", lw=1.8)
    # Prominent magenta reference line far from the waveform's blue color
    ref_line = ax.axvline(0.5, color="#FF00FF", lw=3.0)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    fig.tight_layout()

    fig.canvas.draw()
    before_rgba = np.asarray(fig.canvas.buffer_rgba()).copy()
    magenta_before = (before_rgba[:, :, 0] > 200) & (before_rgba[:, :, 1] < 50) & (before_rgba[:, :, 2] > 200)
    assert int(magenta_before.sum()) > 50, "Precondition: prominent magenta axvline must be rendered"

    qa = brain_qa.evaluate_figure(fig)
    assert qa["fail_count"] == 0, qa
    assert ref_line.get_visible() is True

    after_rgba = np.asarray(fig.canvas.buffer_rgba()).copy()
    assert after_rgba.shape == before_rgba.shape
    magenta_after = (after_rgba[:, :, 0] > 200) & (after_rgba[:, :, 1] < 50) & (after_rgba[:, :, 2] > 200)
    assert int(magenta_after.sum()) == int(magenta_before.sum()), (
        "Reference-line pixels were erased from fig.canvas.buffer_rgba() after evaluate_figure()"
    )
    assert np.array_equal(after_rgba, before_rgba)
    plt.close(fig)


def test_save_ppt_figure_extensionless_path_under_default_validate_qa(tmp_path: Path) -> None:
    import pytest

    from brainplot import ppt

    # (a) Valid figure saved to extensionless path under default validate_qa=True writes .png and returns it
    fig = _make_fig(figsize=(5.0, 3.0), dpi=100.0, facecolor="#FFFFFF")
    ax = fig.add_subplot(111, facecolor="#FFFFFF")
    x = np.linspace(0.0, 1.0, 50)
    ax.plot(x, np.sin(4.0 * x), color="#0072B2", lw=2.0)
    ax.set_title("PPT Slide")
    fig.tight_layout()

    target_no_ext = tmp_path / "slide_no_ext"
    saved = ppt.save_ppt_figure(fig, target_no_ext, dpi=100)
    expected_png = tmp_path / "slide_no_ext.png"
    assert saved == expected_png
    assert expected_png.is_file()
    assert not target_no_ext.exists()
    assert fig._brainplot_qa["fail_count"] == 0
    plt.close(fig)

    # (b) Blank figure saved to extensionless path fails QA and leaves neither extensionless nor .png file behind
    blank_fig = _make_fig(figsize=(5.0, 3.0), dpi=100.0, facecolor="#FFFFFF")
    blank_fig.add_subplot(111, facecolor="#FFFFFF")

    fail_no_ext = tmp_path / "blank_slide_no_ext"
    with pytest.raises(ValueError, match="PPT figure failed hard-gate QA"):
        ppt.save_ppt_figure(blank_fig, fail_no_ext, dpi=100)
    assert not fail_no_ext.exists()
    assert not (tmp_path / "blank_slide_no_ext.png").exists()
    plt.close(blank_fig)


def test_evaluate_figure_preserves_constrained_layout_engine_and_axes_positions() -> None:
    def _build_constrained_fig():
        fig, axes = plt.subplots(1, 2, figsize=(6.0, 3.0), dpi=100.0, layout="constrained")
        x = np.linspace(-0.2, 0.6, 81)
        for ax, title in zip(axes, ("Compatible", "Conflict")):
            ax.plot(x, np.sin(6.0 * x), color="#0072B2", lw=1.6, label="Group A")
            ax.plot(x, np.cos(6.0 * x), color="#D55E00", lw=1.6, label="Group B")
            ax.axvline(0.0, color="#666666", lw=0.8, ls="--")
            ax.axhline(0.0, color="#666666", lw=0.8, ls=":")
            ax.axvspan(0.18, 0.25, color="#CBD5E1", alpha=0.25)
            ax.set_title(title)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", frameon=False, ncol=2)
        fig.suptitle("Constrained layout parity")
        return fig, axes

    fig_ref, axes_ref = _build_constrained_fig()
    fig_ref.canvas.draw()
    ref_pos = [tuple(ax.get_position().bounds) for ax in axes_ref]
    ref_rgba = np.asarray(fig_ref.canvas.buffer_rgba()).copy()
    plt.close(fig_ref)

    fig, axes = _build_constrained_fig()
    orig_engine = fig.get_layout_engine()
    assert orig_engine is not None

    qa = brain_qa.evaluate_figure(fig)
    assert qa["fail_count"] == 0, qa
    assert fig.get_layout_engine() is orig_engine
    assert [tuple(ax.get_position().bounds) for ax in axes] == ref_pos
    assert np.array_equal(np.asarray(fig.canvas.buffer_rgba()), ref_rgba)
    plt.close(fig)
