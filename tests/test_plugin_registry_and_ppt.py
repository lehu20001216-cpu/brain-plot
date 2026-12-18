"""Tests for Unified Plot Plugin Registry, Built-in Microstate Plugins (Slides 14 & 15), and Free-Aspect PPT Mode."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from brainplot._readers import tabular as brain_adapters
from brainplot import _qa as brain_qa
import brainplot as bp
from brainplot import plugins, ppt
from brainplot._render.microstate_comparison import build_demo_approach_data_from_eegbci


# ---------------------------------------------------------------------------
# 1. Unified Plot Plugin Registry + Auto-wiring into brain_adapters & brain_qa
# ---------------------------------------------------------------------------


def test_plugin_registry_crud_matching_and_integration(tmp_path):
    # Built-in microstate composite plugins are registered by default
    all_names = {p.name for p in plugins.list_plugins()}
    assert {"microstate_approach_gfp", "microstate_approach_share"}.issubset(all_names)
    ms_names = {p.name for p in plugins.list_plugins(domain="microstate")}
    assert {"microstate_approach_gfp", "microstate_approach_share"}.issubset(ms_names)

    # Custom plugin registration, duplicate guard, lookup, render, QA, and unregister
    custom_name = "test_custom_signal_plugin"

    def _custom_renderer(data, *, ax=None, fig=None, ppt=None, scale=1.0, **kwargs):
        del ppt, kwargs
        if fig is None:
            fig = Figure(figsize=(5.0, 3.0), dpi=120, layout="constrained")
            FigureCanvasAgg(fig)
        target_ax = ax if ax is not None else fig.add_subplot(111)
        x = np.asarray(data["custom_times"], dtype=float)
        y = np.asarray(data["custom_signal"], dtype=float) * float(scale)
        target_ax.plot(x, y)
        target_ax.set_xlabel("Time (ms)")
        target_ax.set_ylabel("Signal")
        fig._custom_scale_used = float(scale)
        return fig

    def _custom_qa(fig, context):
        del context
        ok = getattr(fig, "_custom_scale_used", None) == 2.0
        return {
            "check_id": "plugin_custom_scale_check",
            "panel_id": "figure",
            "severity": "PASS" if ok else "FAIL",
            "observed": f"scale={getattr(fig, '_custom_scale_used', None)}",
            "expected": "scale=2.0",
            "fix": "none" if ok else "pass scale=2.0",
            "status": "ok" if ok else "needs_fix",
        }

    custom_plugin = plugins.PlotPlugin(
        name=custom_name,
        title="Custom Signal Plugin",
        description="Unit-test plugin for registry verification.",
        domain="custom_test",
        data_formats=(".npz", ".json", "dict"),
        required_fields=("custom_times", "custom_signal"),
        optional_fields=("custom_note",),
        renderer=_custom_renderer,
        qa_checks=(plugins.PluginQARule(name="scale_check", check=_custom_qa),),
        reference_source="unit-test",
        default_params={"scale": 2.0},
    )

    try:
        plugins.register_plugin(custom_plugin)
        assert plugins.get_plugin(custom_name).title == "Custom Signal Plugin"
        assert [p.name for p in plugins.list_plugins(domain="custom_test")] == [custom_name]

        # Duplicate guard raises ValueError unless overwrite=True
        with pytest.raises(ValueError, match="already registered"):
            plugins.register_plugin(custom_plugin)
        plugins.register_plugin(custom_plugin, overwrite=True)

        # match_plugins matches dict, field list, .npz, and .json
        sample_dict = {"custom_times": [0.0, 100.0, 200.0], "custom_signal": [0.1, 0.5, 0.2]}
        assert [p.name for p in plugins.match_plugins(sample_dict)] == [custom_name]
        assert [p.name for p in plugins.match_plugins(["custom_times", "custom_signal"])] == [custom_name]

        npz_path = tmp_path / "custom_signal.npz"
        np.savez(npz_path, custom_times=np.array([0.0, 100.0]), custom_signal=np.array([1.0, 2.0]))
        insp_npz = brain_adapters.inspect_path(npz_path)
        assert custom_name in insp_npz["matched_plugins"]
        assert f"plugin:{custom_name}" in insp_npz["recommended_modules"]

        json_path = tmp_path / "custom_signal.json"
        json_path.write_text(json.dumps(sample_dict), encoding="utf-8")
        insp_json = brain_adapters.inspect_path(json_path)
        assert custom_name in insp_json["matched_plugins"]
        assert f"plugin:{custom_name}" in insp_json["recommended_modules"]

        # render_plugin stamps fig._brainplot_plugin so brain_qa.evaluate_figure executes plugin QA automatically
        fig = plugins.render_plugin(custom_name, sample_dict)
        assert getattr(fig, "_brainplot_plugin", None) == custom_name
        qa = brain_qa.evaluate_figure(fig)
        by_id = {c["check_id"]: c for c in qa["checks"]}
        assert "plugin_custom_scale_check" in by_id
        assert by_id["plugin_custom_scale_check"]["severity"] == "PASS"
        assert qa["fail_count"] == 0
        plt.close(fig)
    finally:
        plugins.unregister_plugin(custom_name)

    with pytest.raises(KeyError):
        plugins.get_plugin(custom_name)


# ---------------------------------------------------------------------------
# 2. Free-Aspect PPT Mode: Strategy B Scaling, QA Bypass, Transparency & Dark Slide
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("size_preset", "expected_aspect"),
    [
        ("16:9", 13.333 / 7.5),
        ("half_slide", 6.4 / 7.2),
        ("wide_banner", 13.0 / 3.6),
        ("square_card", 1.0),
    ],
)
def test_ppt_free_aspect_scaling_qa_and_transparent_export(tmp_path, size_preset, expected_aspect):
    # Inherit existing brain-plot style & palette without separate PPT themes
    with bp.theme("nature", palette="okabe_ito"):
        with ppt.ppt_context(size=size_preset, nrows=1, ncols=2, transparent=True, dark_slide=False) as layout:
            assert layout.aspect_ratio == pytest.approx(expected_aspect, rel=1e-2)
            assert layout.title_pt >= 7.2
            assert layout.tick_pt >= 5.5
            assert layout.linewidth >= 0.8

            fig = Figure(figsize=layout.figsize, dpi=150)
            FigureCanvasAgg(fig)
            axes = fig.subplots(1, 2)
            x = np.linspace(0, 1000, 101)
            for idx, ax in enumerate(axes):
                ax.plot(x, np.sin(2 * np.pi * (idx + 1) * x / 1000.0), lw=layout.linewidth)
                ax.set_title(f"Panel {idx + 1}", fontsize=layout.title_pt)
                ax.set_xlabel("Time (ms)", fontsize=layout.label_pt)
                if idx == 0:
                    ax.set_ylabel("Amplitude (µV)", fontsize=layout.label_pt)
                ppt.declutter_axes(ax, layout)
                # Strategy B tick decluttering enforces bounded tick count
                assert len(ax.get_xticks()) <= layout.max_xticks + 3
            fig.subplots_adjust(left=0.10, right=0.97, top=0.86, bottom=0.18, wspace=0.28)
            ppt.apply_ppt_figure(fig, layout, style="nature", palette="okabe_ito")

            # brain_qa.evaluate_figure must NOT emit fixed-size WARN (even for 13.33 in > 192 mm!)
            qa = brain_qa.evaluate_figure(fig, preset_name="brain-talk")
            check_ids = {c["check_id"] for c in qa["checks"]}
            assert "canvas_width_limit" not in check_ids
            assert "canvas_height_limit" not in check_ids
            assert "canvas_free_aspect" in check_ids
            assert qa["fail_count"] == 0, qa
            assert qa["warn_count"] == 0, qa

            # True transparent RGBA PNG export (>30% alpha == 0 pixels)
            out_png = tmp_path / f"ppt_{size_preset.replace(':', '_')}.png"
            ppt.save_ppt_figure(fig, out_png, transparent=True, dpi=150)
            assert out_png.is_file()
            from PIL import Image

            with Image.open(out_png) as im:
                assert im.mode == "RGBA"
                rgba = np.asarray(im)
            transparent_frac = float(np.mean(rgba[:, :, 3] == 0))
            assert transparent_frac > 0.30, f"Expected >30% transparent background, got {transparent_frac:.2%}"
            plt.close(fig)


def test_ppt_dark_slide_light_text_and_transparent_background(tmp_path):
    with ppt.ppt_context(width_in=10.0, height_in=4.5, transparent=True, dark_slide=True) as layout:
        fig = Figure(figsize=layout.figsize, dpi=150)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        ax.plot([0, 1, 2], [0.2, 0.8, 0.5], color="#0072B2", lw=layout.linewidth)
        ax.set_title("Dark Slide Title", fontsize=layout.title_pt)
        ax.set_xlabel("Time (ms)", fontsize=layout.label_pt)
        ax.set_ylabel("Amplitude (µV)", fontsize=layout.label_pt)
        ppt.declutter_axes(ax, layout)
        fig.subplots_adjust(left=0.10, right=0.97, top=0.86, bottom=0.18)
        ppt.apply_ppt_figure(fig, layout)

        # Light text & spines for dark slide backgrounds
        title_rgb = to_rgb(ax.title.get_color())
        spine_rgb = to_rgb(ax.spines["left"].get_edgecolor())
        assert sum(title_rgb) / 3.0 > 0.80
        assert sum(spine_rgb) / 3.0 > 0.70
        # Data line preserves palette color
        assert to_rgb(ax.get_lines()[0].get_color()) == pytest.approx(to_rgb("#0072B2"), abs=1e-2)

        out_png = tmp_path / "ppt_dark_slide.png"
        ppt.save_ppt_figure(fig, out_png, transparent=True, dpi=150)
        from PIL import Image

        with Image.open(out_png) as im:
            assert im.mode == "RGBA"
            rgba = np.asarray(im)
        assert float(np.mean(rgba[:, :, 3] == 0)) > 0.30
        plt.close(fig)


# ---------------------------------------------------------------------------
# 3. End-to-End Built-in Composite Plugins on Real EEGBCI Fixture Data
# ---------------------------------------------------------------------------


def _assert_all_topomaps_circular(fig: Figure, expected_min_count: int) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    topo_axes = [ax for ax in fig.axes if getattr(ax, "_brainplot_is_topomap", False)]
    assert len(topo_axes) >= expected_min_count
    for ax in topo_axes:
        bb = ax.get_window_extent(renderer=renderer)
        ratio = float(bb.width / bb.height)
        assert 0.99 <= ratio <= 1.01, f"Non-circular topomap {getattr(ax, '_brainplot_panel_id', '?')}: {ratio:.4f}"


def test_builtin_plugin_slide14_microstate_approach_gfp_real_eegbci(tmp_path):
    fixture = REPO_ROOT / "examples" / "data" / "eegbci_real_fixture.npz"
    assert fixture.is_file()

    data = build_demo_approach_data_from_eegbci(fixture, kind="gfp", n_approaches=8)
    # Match plugin automatically from data schema
    matched = [p.name for p in plugins.match_plugins(data)]
    assert "microstate_approach_gfp" in matched

    fig = plugins.render_plugin(
        "microstate_approach_gfp",
        data,
        ppt={"size": "16:9", "transparent": True},
    )
    _assert_all_topomaps_circular(fig, expected_min_count=8 * 4)

    qa = brain_qa.evaluate_figure(fig)
    by_id = {c["check_id"]: c for c in qa["checks"]}
    assert by_id["text_overlap"]["severity"] == "PASS", by_id["text_overlap"]
    assert by_id["canvas_clip"]["severity"] == "PASS", by_id["canvas_clip"]
    assert by_id["legend_clip"]["severity"] == "PASS", by_id["legend_clip"]
    assert by_id["plugin_topomap_circularity"]["severity"] == "PASS", by_id["plugin_topomap_circularity"]
    assert by_id["plugin_gfp_bounds"]["severity"] == "PASS", by_id["plugin_gfp_bounds"]
    assert qa["fail_count"] == 0, qa
    assert qa["warn_count"] == 0, qa

    out_png = tmp_path / "slide14_microstate_approach_gfp.png"
    ppt.save_ppt_figure(fig, out_png, transparent=True, dpi=150)
    assert out_png.is_file()
    plt.close(fig)


def test_builtin_plugin_slide15_microstate_approach_share_real_eegbci(tmp_path):
    fixture = REPO_ROOT / "examples" / "data" / "eegbci_real_fixture.npz"
    assert fixture.is_file()

    data = build_demo_approach_data_from_eegbci(fixture, kind="share", n_approaches=8)
    # Verify all 8 approach titles are distinct and include Slide 15's historically colliding titles
    titles = [a["title"] for a in data["approaches"]]
    assert len(set(titles)) == len(titles) == 8, f"Duplicate approach titles found: {titles}"
    assert "ERP · 1-level · GFP², children equal" in titles
    assert "ERP · 2-level · polarity-sensitive" in titles

    matched = [p.name for p in plugins.match_plugins(data)]
    assert "microstate_approach_share" in matched

    fig = plugins.render_plugin(
        "microstate_approach_share",
        data,
        ppt={"size": "16:9", "transparent": True},
    )
    _assert_all_topomaps_circular(fig, expected_min_count=8 * 5)

    # Ensure wrapped cell titles never strand a single orphan word like 'equal' on line 2
    for txt in fig.texts:
        s = txt.get_text()
        if "\n" in s and "ERP" in s:
            lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
            assert len(lines) == 2
            assert len(lines[1].split()) >= 2, f"Orphan word on line 2: {s!r}"

    qa = brain_qa.evaluate_figure(fig)
    by_id = {c["check_id"]: c for c in qa["checks"]}
    assert by_id["text_overlap"]["severity"] == "PASS", by_id["text_overlap"]
    assert by_id["canvas_clip"]["severity"] == "PASS", by_id["canvas_clip"]
    assert by_id["legend_clip"]["severity"] == "PASS", by_id["legend_clip"]
    assert by_id["plugin_topomap_circularity"]["severity"] == "PASS", by_id["plugin_topomap_circularity"]
    assert by_id["plugin_share_bounds"]["severity"] == "PASS", by_id["plugin_share_bounds"]
    assert qa["fail_count"] == 0, qa
    assert qa["warn_count"] == 0, qa

    out_png = tmp_path / "slide15_microstate_approach_share.png"
    ppt.save_ppt_figure(fig, out_png, transparent=True, dpi=150)
    assert out_png.is_file()
    plt.close(fig)


@pytest.mark.parametrize(
    ("plugin_name", "demo_kind"),
    [
        ("microstate_approach_gfp", "gfp"),
        ("microstate_approach_share", "share"),
    ],
)
def test_non_ppt_mode_does_not_bypass_qa_size_warnings(plugin_name, demo_kind):
    fixture = REPO_ROOT / "examples" / "data" / "eegbci_real_fixture.npz"
    data = build_demo_approach_data_from_eegbci(fixture, kind=demo_kind, n_approaches=4)

    # Non-PPT mode with oversized figsize must NOT set _brainplot_ppt_free_aspect
    # and MUST still trigger brain_qa.evaluate_figure size warnings.
    fig_non_ppt = plugins.render_plugin(plugin_name, data, ppt=False, figsize=(14.0, 11.0))
    try:
        assert not getattr(fig_non_ppt, "_brainplot_ppt_free_aspect", False)
        qa_non_ppt = brain_qa.evaluate_figure(fig_non_ppt)
        by_id_non_ppt = {c["check_id"]: c for c in qa_non_ppt["checks"]}
        assert "canvas_free_aspect" not in by_id_non_ppt
        assert "canvas_width_limit" in by_id_non_ppt
        assert by_id_non_ppt["canvas_width_limit"]["severity"] == "WARN"
        assert "canvas_height_limit" in by_id_non_ppt
        assert by_id_non_ppt["canvas_height_limit"]["severity"] == "WARN"
        assert qa_non_ppt["warn_count"] >= 2
    finally:
        plt.close(fig_non_ppt)

    # PPT mode (ppt=True) sets _brainplot_ppt_free_aspect and suppresses fixed size-limit warnings.
    fig_ppt = plugins.render_plugin(plugin_name, data, ppt=True)
    try:
        assert getattr(fig_ppt, "_brainplot_ppt_free_aspect", False) is True
        qa_ppt = brain_qa.evaluate_figure(fig_ppt)
        by_id_ppt = {c["check_id"]: c for c in qa_ppt["checks"]}
        assert "canvas_free_aspect" in by_id_ppt
        assert "canvas_width_limit" not in by_id_ppt
        assert "canvas_height_limit" not in by_id_ppt
        assert qa_ppt["warn_count"] == 0, qa_ppt
    finally:
        plt.close(fig_ppt)


def test_wrap_cell_title_avoids_orphan_second_line():
    from brainplot._render.microstate_comparison import _wrap_cell_title

    title = "ERP · 1-level · GFP², children equal"
    for cell_w_pt in (150.0, 175.0, 195.0, 205.0, 220.0, 235.0):
        wrapped, _pt = _wrap_cell_title(title, cell_w_pt, 10.9, max_lines=2)
        lines = [ln.strip() for ln in wrapped.splitlines() if ln.strip()]
        assert len(lines) <= 2
        if len(lines) == 2:
            assert len(lines[1].split()) >= 2, f"Orphan word at cell_w_pt={cell_w_pt}: {wrapped!r}"


@pytest.mark.parametrize(
    ("plugin_name", "demo_kind", "expected_states"),
    [
        ("microstate_approach_gfp", "gfp", 4),
        ("microstate_approach_share", "share", 5),
    ],
)
def test_microstate_comparison_shared_figure_title_tag_and_circularity(plugin_name, demo_kind, expected_states):
    fixture = REPO_ROOT / "examples" / "data" / "eegbci_real_fixture.npz"
    data = build_demo_approach_data_from_eegbci(fixture, kind=demo_kind, n_approaches=2)

    fig = plugins.render_plugin(plugin_name, data, ppt={"size": "16:9", "transparent": False})
    try:
        title_texts = [t for t in fig.texts if getattr(t, "_brainplot_panel_id", None) == "figure_title"]
        assert len(title_texts) == 1
        assert title_texts[0].get_text() == data["title"]

        panel_ids = {getattr(ax, "_brainplot_panel_id", None) for ax in fig.axes}
        for idx in range(2):
            for k in range(expected_states):
                assert f"app_{idx}_topo_{k}" in panel_ids
            if demo_kind == "gfp":
                assert f"app_{idx}_gfp" in panel_ids
            else:
                assert f"app_{idx}_ribbon" in panel_ids
                assert f"app_{idx}_share" in panel_ids

        _assert_all_topomaps_circular(fig, expected_min_count=2 * expected_states)
    finally:
        plt.close(fig)
