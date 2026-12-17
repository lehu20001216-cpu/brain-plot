"""Focused regression tests for ContextVar local style box, PPT/SVG fixes, bp.plot(), and CLI QA exit code."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import threading
from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

import brainplot as bp
from brainplot import _house, _preset_style, _style
from brainplot._style import (
    DARK_SLIDE_AXES_BG,
    DARK_SLIDE_BG,
    DARK_SLIDE_INK,
    active_style_context,
    contrast_ratio,
    house_context,
    ppt_context,
    resolve_active_style,
    resolve_style,
    set_style,
    svg_editable_context,
    theme,
)
from brainplot.cli import main as cli_main


def _load_worker_module():
    worker_path = Path(bp.__file__).resolve().with_name("_worker.py")
    spec = importlib.util.spec_from_file_location("_brainplot_worker_local_style_test", worker_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Fidelity local style overrides: no global rcParams leak & thread-safe
# ---------------------------------------------------------------------------


def test_fidelity_local_style_overrides_do_not_leak_globally_or_across_threads():
    set_style("brain-paper")
    rc_before = dict(matplotlib.rcParams)

    with theme(
        "brain-paper",
        mode="fidelity",
        facecolor="#F8FAFC",
        axes_facecolor="#FFFFFF",
        text_color="#111827",
        palette="okabe_ito",
        linewidth=2.25,
        grid=True,
        spines=("left", "bottom", "top"),
        topomap_sensors="o",
    ) as st:
        assert st.mode == "fidelity"
        assert st.facecolor == "#F8FAFC"
        assert st.axes_facecolor == "#FFFFFF"
        assert st.ink == "#111827"
        assert st.linewidth == pytest.approx(2.25)
        assert st.grid is True
        assert st.spines == ("top", "bottom", "left")
        assert st.topomap_sensors == "o"
        assert dict(matplotlib.rcParams) == rc_before

        ctx = active_style_context()
        assert ctx["mode"] == "fidelity"
        assert ctx["topomap_sensors"] == "o"
        assert ctx["overrides"]["facecolor"] == "#F8FAFC"
        assert ctx["overrides"]["axes_facecolor"] == "#FFFFFF"
        assert ctx["overrides"]["text_color"] == "#111827"
        assert ctx["overrides"]["linewidth"] == pytest.approx(2.25)
        assert ctx["overrides"]["grid"] is True
        assert ctx["overrides"]["spines"] == ["top", "bottom", "left"]

        # resolve_active_style preserves fidelity mode & overrides for non-legacy presets
        inherited = resolve_active_style("nature")
        assert inherited.mode == "fidelity"
        assert inherited.facecolor == "#F8FAFC"
        assert inherited.axes_facecolor == "#FFFFFF"
        assert inherited.ink == "#111827"
        assert inherited.linewidth == pytest.approx(2.25)
        assert inherited.grid is True
        assert inherited.topomap_sensors == "o"

        # legacy preset remains untouched
        leg = resolve_active_style("legacy")
        assert leg.mode == "house"
        assert leg.topomap_sensors is False

    # Restored cleanly on exit
    assert resolve_style().mode == "house"
    assert active_style_context().get("mode") is None
    assert "overrides" not in active_style_context()
    assert dict(matplotlib.rcParams) == rc_before

    # Concurrent threads with distinct ContextVar style boxes must never stomp on each other
    barrier = threading.Barrier(2)

    def _worker_a():
        with theme(
            "brain-paper",
            mode="fidelity",
            facecolor="#101828",
            text_color="#F9FAFB",
            linewidth=2.5,
            topomap_sensors=True,
        ):
            barrier.wait(timeout=5)
            cur = resolve_style()
            ctx_a = active_style_context()
            return (cur.mode, cur.facecolor, cur.ink, cur.linewidth, cur.topomap_sensors, ctx_a["mode"])

    def _worker_b():
        with theme(
            "seaborn-paper",
            mode="house",
            facecolor="#FFFBEB",
            text_color="#1F2937",
            linewidth=1.1,
            topomap_sensors=False,
        ):
            barrier.wait(timeout=5)
            cur = resolve_style()
            ctx_b = active_style_context()
            return (cur.mode, cur.facecolor, cur.ink, cur.linewidth, cur.topomap_sensors, ctx_b.get("mode"))

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(_worker_a)
        fut_b = pool.submit(_worker_b)
        res_a = fut_a.result(timeout=10)
        res_b = fut_b.result(timeout=10)

    assert res_a == ("fidelity", "#101828", "#F9FAFB", 2.5, True, "fidelity")
    assert res_b == ("house", "#FFFBEB", "#1F2937", 1.1, False, None)
    assert dict(matplotlib.rcParams) == rc_before


# ---------------------------------------------------------------------------
# 2. Dark PPT -> light/house reversible switch & high contrast
# ---------------------------------------------------------------------------


def test_ppt_dark_to_light_and_house_switch_is_reversible_with_high_contrast():
    set_style("brain-paper")
    rc_before = dict(matplotlib.rcParams)
    ctx_before = active_style_context()

    with ppt_context(dark=True, transparent=False) as dark_st:
        assert dark_st.ppt_theme == "dark"
        assert dark_st.facecolor == DARK_SLIDE_BG
        assert dark_st.axes_facecolor == DARK_SLIDE_AXES_BG
        assert dark_st.ink == DARK_SLIDE_INK
        assert matplotlib.rcParams["figure.facecolor"] == DARK_SLIDE_BG
        assert matplotlib.rcParams["axes.facecolor"] == DARK_SLIDE_AXES_BG
        assert matplotlib.rcParams["text.color"] == DARK_SLIDE_INK
        assert matplotlib.rcParams["axes.labelcolor"] == DARK_SLIDE_INK
        assert matplotlib.rcParams["axes.titlecolor"] == DARK_SLIDE_INK
        assert matplotlib.rcParams["legend.labelcolor"] == DARK_SLIDE_INK

        # Verify high WCAG contrast (> 10:1) on dark slide — no black-on-dark text
        assert contrast_ratio(dark_st.ink, dark_st.facecolor) >= 12.0
        assert contrast_ratio(dark_st.ink, dark_st.axes_facecolor) >= 10.0
        assert contrast_ratio(dark_st.muted, dark_st.axes_facecolor) >= 8.0
        assert contrast_ratio(dark_st.spine, dark_st.axes_facecolor) >= 8.0

        # Nested switch: dark PPT -> light PPT
        with ppt_context(dark=False, transparent=False) as light_st:
            assert light_st.ppt_theme == "light"
            assert light_st.facecolor == "#FFFFFF"
            assert light_st.ink != DARK_SLIDE_INK
            assert matplotlib.rcParams["figure.facecolor"] == "#FFFFFF"
            assert matplotlib.rcParams["axes.facecolor"] == "#FFFFFF"
            assert matplotlib.rcParams["text.color"] == light_st.ink
            assert contrast_ratio(light_st.ink, light_st.facecolor) >= 10.0

        # Back in dark PPT after exiting light PPT
        assert resolve_style().ppt_theme == "dark"
        assert matplotlib.rcParams["figure.facecolor"] == DARK_SLIDE_BG
        assert matplotlib.rcParams["text.color"] == DARK_SLIDE_INK

        # Nested switch: dark PPT -> house_context()
        with house_context("brain-paper") as house_st:
            assert house_st.ppt_theme is None
            assert house_st.ppt_transparent is False
            assert house_st.facecolor == "#FFFFFF"
            assert matplotlib.rcParams["figure.facecolor"] == "#FFFFFF"
            assert matplotlib.rcParams["axes.facecolor"] == "#FFFFFF"
            assert matplotlib.rcParams["savefig.transparent"] is False
            assert matplotlib.rcParams["text.color"] == house_st.ink
            assert contrast_ratio(house_st.ink, house_st.facecolor) >= 10.0

        # Back in dark PPT after exiting house_context
        assert resolve_style().ppt_theme == "dark"
        assert matplotlib.rcParams["figure.facecolor"] == DARK_SLIDE_BG

    # Fully restored after exiting outer dark PPT context
    assert active_style_context() == ctx_before
    assert dict(matplotlib.rcParams) == rc_before

    # Sequential dark -> light -> house check
    with ppt_context(dark=True, transparent=True) as dark_trans:
        assert dark_trans.ppt_theme == "dark"
        assert dark_trans.ppt_transparent is True
        assert matplotlib.rcParams["figure.facecolor"] == "none"
        assert matplotlib.rcParams["axes.facecolor"] == "none"
        assert matplotlib.rcParams["savefig.transparent"] is True
        assert matplotlib.rcParams["text.color"] == DARK_SLIDE_INK
    assert dict(matplotlib.rcParams) == rc_before

    with house_context() as hc:
        assert hc.ppt_theme is None
        assert matplotlib.rcParams["figure.facecolor"] == "#FFFFFF"
        assert matplotlib.rcParams["savefig.transparent"] is False
    assert dict(matplotlib.rcParams) == rc_before


# ---------------------------------------------------------------------------
# 3. SVG editable text (scoped rc_context, no global rcParams mutation)
# ---------------------------------------------------------------------------


def test_svg_export_preserves_editable_text_without_mutating_global_rcparams(tmp_path):
    orig_fonttype = matplotlib.rcParams["svg.fonttype"]
    matplotlib.rcParams["svg.fonttype"] = "path"
    try:
        out_svg = tmp_path / "editable_label.svg"
        with svg_editable_context():
            assert matplotlib.rcParams["svg.fonttype"] == "none"
            fig, ax = plt.subplots(figsize=(3.5, 2.2), dpi=120)
            ax.plot([0, 1, 2], [0.0, 1.0, 0.5])
            ax.set_title("Editable SVG Title")
            ax.set_xlabel("Time (ms)")
            fig.savefig(out_svg, format="svg")
            plt.close(fig)

        # Global rcParams must be untouched after exiting scoped context
        assert matplotlib.rcParams["svg.fonttype"] == "path"
        svg_text = out_svg.read_text(encoding="utf-8")
        assert "<text" in svg_text
        assert "Editable SVG Title" in svg_text

        # house_context and ppt_context also scope svg.fonttype = "none"
        with house_context():
            assert matplotlib.rcParams["svg.fonttype"] == "none"
        assert matplotlib.rcParams["svg.fonttype"] == "path"

        with ppt_context(dark=True):
            assert matplotlib.rcParams["svg.fonttype"] == "none"
        assert matplotlib.rcParams["svg.fonttype"] == "path"
    finally:
        matplotlib.rcParams["svg.fonttype"] = orig_fonttype


# ---------------------------------------------------------------------------
# 4. Decoding/PSD 162mm fallback, butterfly neutral colors, & _house ContextVar
# ---------------------------------------------------------------------------


def test_decoding_psd_panel_size_butterfly_colors_and_house_axes_contextvar():
    # Decoding/PSD use mode="waveform" — must resolve to 89mm, not 162.56mm (6.4 in) fallback
    assert _house.PANEL_SIZE_MM["waveform"] == (89.0, 80.0)
    assert _house.PANEL_SIZE_MM["psd"] == (89.0, 80.0)
    assert _house.PANEL_SIZE_MM["decoding"] == (89.0, 80.0)

    times = np.linspace(-0.1, 0.5, 61)
    scores = 0.5 + 0.2 * np.exp(-(((times - 0.25) / 0.08) ** 2))
    disp = bp.decoding.plot(times, scores, kind="timecourse")
    try:
        w_mm = disp.fig.get_figwidth() / _house.MM
        assert w_mm == pytest.approx(89.0, abs=0.5)
    finally:
        disp.close()

    # Butterfly colors avoid default-blue (#0072B2) regression on house presets
    set_style("brain-paper")
    trace_col, gfp_col = _house.resolve_butterfly_colors("brain-paper")
    assert trace_col == _house.BUTTERFLY_COLOR
    assert trace_col.upper() != "#0072B2"
    assert gfp_col == _house.MICROSTATE_TRACE

    # Explicit custom palette override on a house preset is respected
    with theme("brain-paper", palette=("#0066aa", "#ff0000")):
        custom_trace, custom_gfp = _house.resolve_butterfly_colors()
        assert custom_trace == "#0066aa"
        assert custom_gfp == _style.resolve_active_style().ink

    # journal_l_axes reads active ContextVar style tokens rather than static _house.STYLE
    with ppt_context(dark=True):
        fig, ax = plt.subplots(figsize=(3.5, 2.2), dpi=100)
        try:
            _house.journal_l_axes(ax, fig, -0.1, 0.5, (-2.0, 4.0), negative_up=False, scale=1000)
            assert ax.xaxis.label.get_color() == DARK_SLIDE_INK
            assert ax.yaxis.label.get_color() == DARK_SLIDE_INK
            assert (
                matplotlib.colors.to_hex(ax.spines["left"].get_edgecolor()).upper() == _style.DARK_SLIDE_SPINE.upper()
            )
        finally:
            plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Top-level bp.plot() kwarg forwarding & backend preservation
# ---------------------------------------------------------------------------


def test_top_level_plot_forwards_kwargs_and_preserves_backend(tmp_path):
    # Spec mode must forward kwargs to _plot/_worker instead of silently swallowing them
    captured: list[tuple] = []

    def _fake_plot(operation, spec, show, **options):
        captured.append((operation, spec, show, options))
        return [tmp_path / "out.png"]

    with patch.object(bp, "_plot", _fake_plot):
        bp.plot({"kind": "erp", "data": "dummy"}, show=False, custom_option="hello", dpi=300)

    assert len(captured) == 1
    assert captured[0][0] == "erp"
    assert captured[0][3] == {"custom_option": "hello", "dpi": 300}

    # Unexpected positional args on spec input raise TypeError rather than being silently ignored
    with pytest.raises(TypeError, match="positional"):
        bp.plot({"kind": "erp", "data": "dummy"}, "extra_pos_arg", show=False)

    # Backend preservation: bp.plot() must NOT overwrite the user's active Matplotlib backend
    orig_backend = matplotlib.get_backend()
    try:
        matplotlib.use("svg", force=True)
        assert matplotlib.get_backend().lower() == "svg"
        times = np.linspace(-0.1, 0.5, 31)
        data = np.sin(2 * np.pi * times)
        disp = bp.plot(data, times=times, unit="uV")
        try:
            assert matplotlib.get_backend().lower() == "svg"
        finally:
            disp.close()
    finally:
        matplotlib.use(orig_backend, force=True)


# ---------------------------------------------------------------------------
# 6. CLI returns non-zero exit code when QA reports FAIL
# ---------------------------------------------------------------------------


def test_cli_returns_nonzero_exit_code_on_qa_fail(tmp_path, capsys):
    # Create a tiny valid compose spec whose figure QA we force to FAIL
    csv_path = tmp_path / "tiny.csv"
    csv_path.write_text("time_ms,condition,value\n0,A,1.0\n100,A,2.0\n0,B,0.5\n100,B,1.5\n", encoding="utf-8")
    spec = {
        "out_dir": str(tmp_path / "out_fail"),
        "name": "qa_fail_fig",
        "layout": {"cols": 1},
        "datasets": {"d": {"path": str(csv_path)}},
        "panels": [{"type": "erp_table", "dataset": "d", "x": "time_ms", "y": "value", "hue": "condition"}],
    }
    spec_path = tmp_path / "fail_spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    failing_qa = {
        "overall": "FAIL",
        "fail_count": 1,
        "warn_count": 0,
        "checks": [
            {
                "check_id": "text_contrast",
                "panel_id": "panel_a",
                "severity": "FAIL",
                "observed": "1.1:1 black-on-dark",
                "expected": ">=4.5:1",
                "fix": "use light ink on dark background",
                "status": "needs_fix",
            }
        ],
    }

    with patch("brainplot._spec.compose.evaluate_figure", return_value=failing_qa):
        rc = cli_main(["compose", str(spec_path)])
    cap = capsys.readouterr()
    assert rc != 0
    assert "QA FAIL" in cap.err
    assert "text_contrast" in cap.err

    # Also verify _worker._extract_qa_failure catches FAIL from _run.json
    worker_mod = _load_worker_module()
    fake_png = tmp_path / "sample.png"
    fake_png.write_bytes(b"png")
    (tmp_path / "sample_run.json").write_text(json.dumps({"qa": failing_qa}), encoding="utf-8")
    err_msg = worker_mod._extract_qa_failure(None, [fake_png])
    assert err_msg is not None and "QA FAIL" in err_msg and "text_contrast" in err_msg


# ---------------------------------------------------------------------------
# 7. Complete style tokens round-trip through _worker._do()
# ---------------------------------------------------------------------------


def test_worker_round_trips_complete_style_tokens_including_fidelity_ppt_and_sensors(tmp_path):
    worker_mod = _load_worker_module()
    dist_csv = tmp_path / "dist.csv"
    dist_csv.write_text(
        "subject,condition,value\nS1,A,1.0\nS2,A,1.5\nS3,A,1.2\nS1,B,2.0\nS2,B,2.4\nS3,B,2.1\n",
        encoding="utf-8",
    )

    set_style("brain-paper")
    with ppt_context(
        dark=True,
        transparent=False,
        style="brain-paper",
        mode="fidelity",
        facecolor="#0B1120",
        axes_facecolor="#111827",
        text_color="#F8FAFC",
        linewidth=2.0,
        grid=True,
        spines=("left", "bottom"),
        topomap_sensors="o",
        accessible=True,
        panel_label_case="upper",
    ):
        ctx = active_style_context()

    # Outside context, active style is clean default
    assert resolve_style().mode == "house"
    assert resolve_style().ppt_theme is None
    assert resolve_style().topomap_sensors is False

    observed: list[dict] = []
    from brainplot._spec import distribution as dist_mod

    orig_plot_dist = dist_mod.plot_distribution

    def _spy_dist(spec, **options):
        st = resolve_active_style("brain-paper")
        observed.append(
            {
                "mode": st.mode,
                "ppt_theme": st.ppt_theme,
                "facecolor": st.facecolor,
                "axes_facecolor": st.axes_facecolor,
                "ink": st.ink,
                "linewidth": st.linewidth,
                "grid": st.grid,
                "spines": st.spines,
                "topomap_sensors": st.topomap_sensors,
                "accessible": st.accessible,
                "panel_label_case": st.panel_label_case,
            }
        )
        return orig_plot_dist(spec, **options)

    with patch.object(dist_mod, "plot_distribution", _spy_dist):
        worker_mod._do(
            {
                "operation": "distribution",
                "spec": {
                    "data": str(dist_csv),
                    "kind": "ecdf",
                    "value": "value",
                    "group": "condition",
                    "out": str(tmp_path / "worker_out" / "ecdf"),
                },
                "style_context": ctx,
            }
        )

    assert len(observed) == 1
    got = observed[0]
    assert got["mode"] == "fidelity"
    assert got["ppt_theme"] == "dark"
    assert got["facecolor"] == "#0B1120"
    assert got["axes_facecolor"] == "#111827"
    assert got["ink"] == "#F8FAFC"
    assert got["linewidth"] == pytest.approx(2.0)
    assert got["grid"] is True
    assert got["spines"] == ("bottom", "left")
    assert got["topomap_sensors"] == "o"
    assert got["accessible"] is True
    assert got["panel_label_case"] == "upper"

    # Must reset cleanly after _do() completes
    assert resolve_style().mode == "house"
    assert resolve_style().ppt_theme is None
    assert resolve_style().topomap_sensors is False


# ---------------------------------------------------------------------------
# 8. erp_image.py import has no backend side effect & _preset_style shim works
# ---------------------------------------------------------------------------


def test_erp_image_import_does_not_overwrite_backend():
    code = (
        "import matplotlib; matplotlib.use('svg'); "
        "import brainplot._spec.erp_image; "
        "assert matplotlib.get_backend().lower() == 'svg', matplotlib.get_backend()"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_preset_style_shim_delegates_cleanly_to_style():
    assert _preset_style.IdentityRegistry is _style.IdentityRegistry
    assert _preset_style.get_preset is _style.get_preset
    assert _preset_style.rc_params is _style.rc_params
    assert _preset_style.contrast_ratio is _style.contrast_ratio
    assert _preset_style.audit_palette is _style.audit_palette
    assert _preset_style.panel_label is _style.panel_label


# ---------------------------------------------------------------------------
# 9. Round-1 blind review regression tests
# ---------------------------------------------------------------------------


def test_nested_dark_ppt_overrides_do_not_leak_into_house_or_light_ppt():
    set_style("brain-paper")
    with ppt_context(dark=True, facecolor="#0B1120", text_color="#F8FAFC", linewidth=2.2) as dark_st:
        assert dark_st.facecolor == "#0B1120"
        assert dark_st.ink == "#F8FAFC"
        assert active_style_context()["overrides"]["facecolor"] == "#0B1120"
        assert active_style_context()["overrides"]["text_color"] == "#F8FAFC"

        # Nested light PPT must clear outer dark local overrides cleanly
        with ppt_context(dark=False) as light_st:
            assert light_st.ppt_theme == "light"
            assert light_st.facecolor == "#FFFFFF"
            assert light_st.ink != "#F8FAFC"
            assert "overrides" not in active_style_context()
            inherited_light = resolve_active_style("nature")
            assert inherited_light.facecolor == "#FFFFFF"
            assert inherited_light.ink != "#F8FAFC"

        # Nested house_context() without explicit style must also clear outer dark local overrides
        with house_context() as house_st:
            assert house_st.ppt_theme is None
            assert house_st.facecolor == "#FFFFFF"
            assert house_st.ink != "#F8FAFC"
            assert "overrides" not in active_style_context()
            inherited_house = resolve_active_style("nature")
            assert inherited_house.facecolor == "#FFFFFF"
            assert inherited_house.ink != "#F8FAFC"

        # Outer dark overrides are cleanly restored after nested exits
        assert active_style_context()["overrides"]["facecolor"] == "#0B1120"
        assert active_style_context()["overrides"]["text_color"] == "#F8FAFC"


def test_multi_figure_qa_failure_and_isolated_cli_qa_fail(tmp_path, capsys):
    worker_mod = _load_worker_module()
    pass_qa = {"overall": "PASS", "fail_count": 0, "warn_count": 0, "checks": []}
    fail_qa = {
        "overall": "FAIL",
        "fail_count": 1,
        "warn_count": 0,
        "checks": [
            {
                "check_id": "canvas_clip",
                "panel_id": "panel_b",
                "severity": "FAIL",
                "observed": "label clipped outside canvas",
            }
        ],
    }

    fig1 = tmp_path / "fig1.png"
    fig2 = tmp_path / "fig2.png"
    fig1.write_bytes(b"png1")
    fig2.write_bytes(b"png2")
    (tmp_path / "fig1_run.json").write_text(json.dumps({"qa": pass_qa}), encoding="utf-8")
    (tmp_path / "fig2_run.json").write_text(json.dumps({"qa": fail_qa}), encoding="utf-8")

    # fig1 is PASS and fig2 is FAIL: _extract_qa_failure must NOT break on fig1
    err = worker_mod._extract_qa_failure(None, [fig1, fig2])
    assert err is not None
    assert "QA FAIL" in err
    assert "fig2" in err
    assert "canvas_clip" in err

    # Also verify --isolated CLI returns non-zero exit code when isolated worker reports QA FAIL
    csv_path = tmp_path / "isolated_clip.csv"
    csv_path.write_text("time_ms,condition,value\n0,A,1.0\n100,A,2.0\n0,B,0.5\n100,B,1.5\n", encoding="utf-8")
    spec = {
        "out_dir": str(tmp_path / "out_isolated_fail"),
        "name": "isolated_qa_fail_fig",
        "width_mm": 26,
        "height_mm": 60,
        "layout": {"cols": 1},
        "datasets": {"d": {"path": str(csv_path)}},
        "panels": [
            {
                "type": "erp_table",
                "dataset": "d",
                "x": "time_ms",
                "y": "value",
                "hue": "condition",
                "title": "Very Long Panel Title That Clips Outside 26mm Canvas",
            }
        ],
    }
    spec_path = tmp_path / "isolated_fail_spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    # Narrow 26mm canvas triggers real canvas_clip/text_overlap QA FAIL inside the isolated worker subprocess
    rc = cli_main(["--isolated", "compose", str(spec_path)])
    cap = capsys.readouterr()
    assert rc != 0
    assert "QA FAIL" in cap.err


def test_custom_sequence_palette_round_trips_through_context_and_worker(tmp_path):
    worker_mod = _load_worker_module()
    dist_csv = tmp_path / "pal_dist.csv"
    dist_csv.write_text(
        "subject,condition,value\nS1,A,1.0\nS2,A,1.5\nS3,A,1.2\nS1,B,2.0\nS2,B,2.4\nS3,B,2.1\n",
        encoding="utf-8",
    )

    custom_pal = ["#FF0000", "#00FF00"]
    set_style("brain-paper")
    with theme("brain-paper", mode="fidelity", palette=custom_pal):
        ctx = active_style_context()
        assert ctx["palette"] == custom_pal
        # Must be JSON-serializable for subprocess worker IPC
        assert json.loads(json.dumps(ctx))["palette"] == custom_pal

    observed_colors: list[tuple[str, ...]] = []
    observed_palettes: list[object] = []
    from brainplot._spec import distribution as dist_mod

    orig_plot_dist = dist_mod.plot_distribution

    def _spy_dist(spec, **options):
        observed_colors.append(resolve_active_style("brain-paper").colors)
        observed_palettes.append(active_style_context()["palette"])
        return orig_plot_dist(spec, **options)

    with patch.object(dist_mod, "plot_distribution", _spy_dist):
        worker_mod._do(
            {
                "operation": "distribution",
                "spec": {
                    "data": str(dist_csv),
                    "kind": "ecdf",
                    "value": "value",
                    "group": "condition",
                    "out": str(tmp_path / "pal_out" / "ecdf"),
                },
                "style_context": ctx,
            }
        )

    assert observed_colors == [("#FF0000", "#00FF00")]
    assert observed_palettes == [custom_pal]


def test_render_axes_honors_active_facecolor_spines_and_butterfly_colors():
    from brainplot._render import _axes as render_axes
    from brainplot._render import microstate as render_microstate

    set_style("brain-paper")
    with theme(
        "brain-paper",
        mode="fidelity",
        facecolor="#0F172A",
        axes_facecolor="#1E293B",
        spines=("left", "bottom", "top"),
    ):
        fig, ax = plt.subplots(figsize=(3.0, 2.0), dpi=100)
        try:
            render_axes.apply_style(ax, style="nature")
            assert matplotlib.colors.to_hex(ax.get_facecolor()).upper() == "#1E293B"
            assert ax.spines["left"].get_visible() is True
            assert ax.spines["bottom"].get_visible() is True
            assert ax.spines["top"].get_visible() is True
            assert ax.spines["right"].get_visible() is False
        finally:
            plt.close(fig)

    # Butterfly on default brain-paper uses _house.resolve_butterfly_colors (neutral charcoal, not default blue)
    times = np.linspace(-0.1, 0.3, 41)
    amp = np.vstack([np.sin(2 * np.pi * times), np.cos(2 * np.pi * times)])
    ax_bf = render_microstate.plot_butterfly(amp, times=times, unit="uV", show_gfp=True)
    try:
        expected_trace, expected_gfp = _house.resolve_butterfly_colors("brain-paper")
        line_colors = [matplotlib.colors.to_hex(ln.get_color()).upper() for ln in ax_bf.get_lines()]
        assert line_colors[0] == expected_trace.upper()
        assert line_colors[0] != "#0072B2"
        assert line_colors[-1] == expected_gfp.upper()
    finally:
        plt.close(ax_bf.figure)

    # Butterfly inside dark PPT context also uses resolve_butterfly_colors
    with ppt_context(dark=True):
        ax_dark = render_microstate.plot_butterfly(amp, times=times, unit="uV", show_gfp=True)
        try:
            expected_trace, expected_gfp = _house.resolve_butterfly_colors()
            line_colors = [matplotlib.colors.to_hex(ln.get_color()).upper() for ln in ax_dark.get_lines()]
            assert line_colors[0] == expected_trace.upper()
            assert line_colors[-1] == expected_gfp.upper()
            assert matplotlib.colors.to_hex(ax_dark.get_facecolor()).upper() == DARK_SLIDE_AXES_BG.upper()
        finally:
            plt.close(ax_dark.figure)


def test_linewidth_validation_and_immutable_overrides_default():
    for bad_lw in (True, False, float("nan"), float("inf"), float("-inf"), 0.0, -1.5):
        with pytest.raises(ValueError, match="linewidth"):
            resolve_style("brain-paper", linewidth=bad_lw)
        with pytest.raises(ValueError, match="linewidth"):
            with theme("brain-paper", linewidth=bad_lw):
                pass

    set_style("brain-paper")
    default_ov = _style._current_overrides.get()
    with pytest.raises(TypeError):
        default_ov["facecolor"] = "#000000"  # type: ignore[index]


def test_round2_butterfly_custom_palette_and_dark_gfp_contrast():
    from brainplot._render import microstate as render_microstate

    times = np.linspace(-0.1, 0.3, 41)
    amp = np.vstack([np.sin(2 * np.pi * times), -np.sin(2 * np.pi * times)])

    # 1. Explicit custom palette on brain-paper must be honored by plot_butterfly
    try:
        set_style("brain-paper", palette=("#0066aa", "#ff0000"))
        ax_custom = render_microstate.plot_butterfly(amp, times=times, unit="uV", show_gfp=True)
        try:
            assert matplotlib.colors.to_hex(ax_custom.lines[0].get_color()).lower() == "#0066aa"
        finally:
            plt.close(ax_custom.figure)
    finally:
        set_style("brain-paper")

    # 2. plot_gfp under ppt_context(dark=True) must render high-contrast trace (not #171b21)
    with ppt_context(dark=True):
        ax_gfp = render_microstate.plot_gfp(amp, times=times, unit="uV")
        try:
            trace_hex = matplotlib.colors.to_hex(ax_gfp.lines[0].get_color()).upper()
            assert trace_hex != _house.MICROSTATE_TRACE.upper()
            assert trace_hex == DARK_SLIDE_INK.upper()
            assert contrast_ratio(trace_hex, DARK_SLIDE_AXES_BG) >= 4.5
            assert matplotlib.colors.to_hex(ax_gfp.figure.get_facecolor()).upper() == DARK_SLIDE_BG.upper()
            assert matplotlib.colors.to_hex(ax_gfp.yaxis.label.get_color()).upper() == DARK_SLIDE_INK.upper()
        finally:
            plt.close(ax_gfp.figure)

    # 3. Butterfly under ppt_context(dark=True, palette=...) honors custom palette with dark-slide GFP ink
    with ppt_context(dark=True, palette=("#38BDF8", "#F472B6")):
        ax_bf_dark_pal = render_microstate.plot_butterfly(amp, times=times, unit="uV", show_gfp=True)
        try:
            assert matplotlib.colors.to_hex(ax_bf_dark_pal.lines[0].get_color()).upper() == "#38BDF8"
            assert matplotlib.colors.to_hex(ax_bf_dark_pal.lines[-1].get_color()).upper() == DARK_SLIDE_INK.upper()
        finally:
            plt.close(ax_bf_dark_pal.figure)


def test_round2_time_axis_house_font_and_new_ax_fidelity_facecolor():
    from brainplot._render import _axes as render_axes
    from brainplot._render import microstate as render_microstate

    times = np.linspace(-0.1, 0.3, 41)
    amp = np.vstack([np.sin(2 * np.pi * times), -np.sin(2 * np.pi * times)])

    # time_axis(..., style="nature") under ppt_context(dark=True) must use dark-slide ink
    with ppt_context(dark=True):
        fig, ax = plt.subplots(figsize=(3.0, 2.0), dpi=100)
        try:
            render_axes.time_axis(ax, times, "ms", mode="microstate", style="nature")
            assert matplotlib.colors.to_hex(ax.xaxis.label.get_color()).upper() == DARK_SLIDE_INK.upper()
        finally:
            plt.close(fig)

    # house_font() fallback and plot_butterfly/plot_gfp ylabel sizes follow active.font_size
    with theme("brain-talk") as talk_style:
        assert render_axes.house_font().get_size_in_points() == pytest.approx(talk_style.font_size)
        ax_bf = render_microstate.plot_butterfly(amp, times=times, unit="uV")
        ax_gfp = render_microstate.plot_gfp(amp, times=times, unit="uV")
        try:
            assert ax_bf.yaxis.label.get_fontsize() == pytest.approx(talk_style.font_size)
            assert ax_gfp.yaxis.label.get_fontsize() == pytest.approx(talk_style.font_size)
        finally:
            plt.close(ax_bf.figure)
            plt.close(ax_gfp.figure)

    # new_ax() in fidelity theme applies active.facecolor to newly created Figure
    with theme(
        "brain-paper",
        mode="fidelity",
        facecolor="#0F172A",
        axes_facecolor="#1E293B",
        text_color="#F8FAFC",
    ):
        ax_new = render_microstate.plot_gfp(amp, times=times, unit="uV")
        try:
            assert matplotlib.colors.to_hex(ax_new.figure.get_facecolor()).upper() == "#0F172A"
            assert matplotlib.colors.to_hex(ax_new.get_facecolor()).upper() == "#1E293B"
            assert matplotlib.colors.to_hex(ax_new.lines[0].get_color()).upper() == "#F8FAFC"
        finally:
            plt.close(ax_new.figure)


def test_round2_nested_same_polarity_ppt_context_clears_stale_overrides():
    set_style("brain-paper")
    with ppt_context(dark=True, transparent=True, facecolor="#112233", text_color="#DDEEFF", linewidth=2.0) as outer:
        assert outer.facecolor == "#112233"
        assert outer.ink == "#DDEEFF"
        assert outer.ppt_transparent is True
        assert _style._current_overrides.get().get("facecolor") == "#112233"
        assert _style._current_overrides.get().get("text_color") == "#DDEEFF"

        with ppt_context(dark=True, transparent=False) as inner:
            assert inner.facecolor == DARK_SLIDE_BG
            assert inner.axes_facecolor == DARK_SLIDE_AXES_BG
            assert inner.ink == DARK_SLIDE_INK
            assert inner.ppt_transparent is False
            assert inner.linewidth == pytest.approx(2.0)
            inner_ov = _style._current_overrides.get()
            assert "facecolor" not in inner_ov
            assert "axes_facecolor" not in inner_ov
            assert "text_color" not in inner_ov
            assert inner_ov.get("linewidth") == pytest.approx(2.0)

            resolved_nature = resolve_active_style("nature")
            assert resolved_nature.facecolor == DARK_SLIDE_BG
            assert resolved_nature.ink == DARK_SLIDE_INK
            ctx = active_style_context()
            assert "facecolor" not in ctx.get("overrides", {})
            assert "text_color" not in ctx.get("overrides", {})

        # Outer overrides must be cleanly restored after inner exits
        assert _style._current_overrides.get().get("facecolor") == "#112233"
        assert _style._current_overrides.get().get("text_color") == "#DDEEFF"
        assert resolve_active_style().facecolor == "#112233"
        assert resolve_active_style().ink == "#DDEEFF"


def test_round3_same_polarity_light_ppt_nesting_and_theme_ppt_light_reset():
    set_style("brain-paper")
    paper_default = _style._PRESETS["brain-paper"]
    nature_default = _style._PRESETS["nature"]

    # 1. Same-polarity light ppt_context nesting resets unprovided outer color overrides cleanly
    with ppt_context(
        dark=False,
        facecolor="#112233",
        axes_facecolor="#223344",
        text_color="#DDEEFF",
        linewidth=2.0,
    ) as outer:
        assert outer.facecolor == "#112233"
        assert outer.axes_facecolor == "#223344"
        assert outer.ink == "#DDEEFF"
        assert outer.linewidth == pytest.approx(2.0)

        with ppt_context(dark=False) as inner:
            assert inner.ppt_theme == "light"
            assert inner.facecolor == paper_default.facecolor
            assert inner.axes_facecolor == paper_default.axes_facecolor
            assert inner.ink == paper_default.ink
            assert inner.spine == paper_default.spine
            assert inner.muted == paper_default.muted
            assert inner.linewidth == pytest.approx(2.0)

            inner_ov = _style._current_overrides.get()
            assert "facecolor" not in inner_ov
            assert "axes_facecolor" not in inner_ov
            assert "text_color" not in inner_ov
            assert inner_ov.get("linewidth") == pytest.approx(2.0)

            assert resolve_active_style() == inner
            resolved_nature = resolve_active_style("nature")
            assert resolved_nature.facecolor == nature_default.facecolor
            assert resolved_nature.axes_facecolor == nature_default.axes_facecolor
            assert resolved_nature.ink == nature_default.ink
            assert resolved_nature.linewidth == pytest.approx(2.0)

            ctx = active_style_context()
            assert ctx["ppt"]["theme"] == "light"
            assert ctx["ppt"]["dark"] is False
            assert ctx.get("overrides") == {"linewidth": 2.0}

        # Outer light overrides must be cleanly restored after inner exits
        assert resolve_active_style().facecolor == "#112233"
        assert resolve_active_style().axes_facecolor == "#223344"
        assert resolve_active_style().ink == "#DDEEFF"
        assert _style._current_overrides.get().get("facecolor") == "#112233"

    # 2. theme(ppt_theme="light") inside ppt_context(dark=True) restores all light preset defaults
    with ppt_context(dark=True, facecolor="#0B1120", text_color="#F8FAFC"):
        with theme(ppt_theme="light") as st:
            assert st.ppt_theme == "light"
            assert st.facecolor == paper_default.facecolor
            assert st.axes_facecolor == paper_default.axes_facecolor
            assert st.ink == paper_default.ink
            assert st.spine == paper_default.spine
            assert st.muted == paper_default.muted
            assert st.guide == paper_default.guide
            assert st.zero_v_color == paper_default.zero_v_color
            assert st.zero_h_color == paper_default.zero_h_color
            assert st.window_color == paper_default.window_color
            assert st.tfr_zero_color == paper_default.tfr_zero_color
            assert st.butterfly_color == paper_default.butterfly_color
            assert "facecolor" not in active_style_context().get("overrides", {})
            assert "text_color" not in active_style_context().get("overrides", {})
            resolved_nature = resolve_active_style("nature")
            assert resolved_nature.facecolor == nature_default.facecolor
            assert resolved_nature.ink == nature_default.ink


def test_round3_direct_style_ink_override_and_explicit_lancet_butterfly():
    from brainplot._render import microstate as render_microstate

    set_style("brain-paper")
    # Explicit palette="lancet" on brain-paper must not be swallowed as default charcoal
    lancet_st = resolve_style("brain-paper", palette="lancet")
    trace_col, _ = _house.resolve_butterfly_colors(lancet_st)
    assert trace_col == _house.LANCET[0]

    # Direct Style with overridden ink (without ContextVar text_color override) is honored
    custom_ink_st = resolve_style("brain-paper", text_color="#AA1155")
    _, gfp_col = _house.resolve_butterfly_colors(custom_ink_st)
    assert gfp_col == "#AA1155"

    times = np.linspace(-0.1, 0.3, 41)
    amp = np.vstack([np.sin(2 * np.pi * times), -np.sin(2 * np.pi * times)])
    ax_gfp = render_microstate.plot_gfp(amp, times=times, unit="uV", style=custom_ink_st)
    try:
        assert matplotlib.colors.to_hex(ax_gfp.lines[0].get_color()).upper() == "#AA1155"
    finally:
        plt.close(ax_gfp.figure)


def test_style_legacy_property_and_erp_waveform_legacy_spines():
    from dataclasses import fields

    set_style("brain-paper")
    legacy_st = resolve_active_style("legacy")
    house_st = resolve_active_style("brain-paper")
    assert legacy_st.legacy is True
    assert legacy_st.mode == "house"
    assert house_st.legacy is False
    assert resolve_active_style("nature").legacy is False
    assert resolve_active_style("default").legacy is False
    assert "legacy" not in {f.name for f in fields(_style.Style)}
    assert active_style_context() == {
        "style": "brain-paper",
        "palette": None,
        "tone": "cool",
        "panel_label_case": "lower",
        "polarity": "positive_up",
        "cmap": "RdBu_r",
        "accessible": False,
        "topomap_sensors": False,
    }

    times = np.linspace(-0.1, 0.5, 61)
    data = np.sin(2 * np.pi * times)
    ax = bp.plot_erp_waveform(data, times=times, unit="uV", style="legacy")
    try:
        assert ax.spines["bottom"].get_position() == ("data", 0)
    finally:
        plt.close(ax.figure)
