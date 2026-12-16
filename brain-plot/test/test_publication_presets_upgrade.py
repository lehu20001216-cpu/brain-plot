"""Regression suite for the publication-grade aesthetic, typesetting, and style-preset upgrade."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "brain-plot"
for p in (str(ROOT), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import brainplot as bp  # noqa: E402
from brainplot._house import format_tick_value, normalize_zero  # noqa: E402
from brainplot._style import format_panel_label, resolve_style  # noqa: E402
from brainplot._tokens import (  # noqa: E402
    DIVERGING_CMAPS,
    MICROSTATE_HATCHES,
    MULTI_CONDITION_DASHES,
    OKABE_ITO_PRINT,
    SEABORN_COLORBLIND,
    SELECTABLE_STYLE_PRESETS,
    STYLE_ALIASES,
    TOKEN_PRESETS,
    VISUAL_TONES,
    resolve_preset_name,
)
from brainplot.cli import _CLI_STYLE_CHOICES, _build_parser  # noqa: E402
from brainplot._preset_style import PALETTES, contrast_ratio, get_preset, panel_label  # noqa: E402


def _make_info() -> mne.Info:
    names = ["Fp1", "Fp2", "Fz", "Cz", "Pz", "O1", "O2"]
    info = mne.create_info(names, 250, "eeg")
    info.set_montage("biosemi64")
    return info


def test_no_negative_zero_ticks_formatter_and_renders():
    assert normalize_zero(-0.0) == 0.0
    assert normalize_zero(-1e-12) == 0.0
    for val in (-0.0, -1e-12, 0.0):
        assert format_tick_value(val) == "0"
        assert format_tick_value(val * 1000.0) == "0"

    t = np.linspace(-0.2, 0.6, 81)
    freqs = np.linspace(4.0, 30.0, 12)
    tfr = np.sin(t)[None, :] * np.linspace(0.5, 1.5, freqs.size)[:, None]
    fig, ax = plt.subplots()
    bp.tfr.plot(tfr, times=t, freqs=freqs, ax=ax)
    fig.canvas.draw()
    labels = [lbl.get_text() for lbl in ax.get_xticklabels()]
    assert all(lbl not in {"-0", "−0", "-0.0", "−0.0"} for lbl in labels), labels
    plt.close(fig)


def test_topomap_title_anchor_alignment_with_neighbor():
    info = _make_info()
    data = np.linspace(-2.0, 4.0, len(info.ch_names))

    fig, (ax_wave, ax_topo) = plt.subplots(1, 2, figsize=(6.0, 2.5))
    t = np.linspace(-0.2, 0.6, 81)
    bp.erp.plot(np.sin(10 * t), times=t, unit="uV", ax=ax_wave)
    bp.topo.plot(data, info=info, unit="uV", time=0.30, ax=ax_topo)
    assert ax_topo.get_anchor() == "N"
    plt.close(fig)

    # Legacy mode retains original default anchor
    fig_leg, ax_leg = plt.subplots()
    bp.topo.plot(data, info=info, unit="uV", time=0.30, ax=ax_leg, style="legacy")
    assert ax_leg.get_anchor() == "C"
    plt.close(fig_leg)


def test_cluster_raster_ytick_fontsize_publication_legible():
    t = np.linspace(-0.2, 0.6, 81)
    stats = np.random.default_rng(0).standard_normal((8, t.size))
    channels = [f"Ch{i}" for i in range(8)]

    fig, ax = plt.subplots()
    bp.stats.plot(stats, kind="cluster", times=t, channels=channels, ax=ax)
    sizes = [lbl.get_fontsize() for lbl in ax.get_yticklabels()]
    assert sizes and all(sz >= 5.5 for sz in sizes), sizes
    plt.close(fig)

    fig_leg, ax_leg = plt.subplots()
    bp.stats.plot(stats, kind="cluster", times=t, channels=channels, ax=ax_leg, style="legacy")
    leg_sizes = [lbl.get_fontsize() for lbl in ax_leg.get_yticklabels()]
    assert leg_sizes and all(sz == pytest.approx(5.0) for sz in leg_sizes)
    plt.close(fig_leg)


def test_nature_170mm_max_height_cap_and_widths():
    for name in ("brain-paper", "nature"):
        tok = TOKEN_PRESETS[name]
        assert tok.canvas.max_height_mm == pytest.approx(170.0)
        assert tok.canvas.single_col_mm == pytest.approx(89.0)
        assert tok.canvas.double_col_mm == pytest.approx(183.0)
        preset = get_preset(name)
        assert preset["max_height_mm"] == pytest.approx(170.0)


def test_print_safe_okabe_ito_palette_and_diverging_cmaps():
    assert OKABE_ITO_PRINT == (
        "#0072B2",
        "#D55E00",
        "#008A64",
        "#B86092",
        "#332288",
        "#222222",
    )
    for color in OKABE_ITO_PRINT:
        assert round(contrast_ratio(color, "#FFFFFF"), 2) >= 3.87, f"{color} contrast too low"

    assert PALETTES["okabe_ito_print"] == list(OKABE_ITO_PRINT)
    assert "lancet" in PALETTES
    assert "okabe_ito" in PALETTES
    assert PALETTES["colorblind"] == list(SEABORN_COLORBLIND)
    assert DIVERGING_CMAPS == ("RdBu_r", "coolwarm", "PuOr_r")
    assert resolve_style("brain-paper").cmap == "RdBu_r"
    assert resolve_style("brain-paper", cmap="PuOr_r").cmap == "PuOr_r"


def test_visual_tones_4a_4b_4c_hierarchy():
    assert set(VISUAL_TONES) == {"cool", "warm", "black"}

    cool = resolve_style("brain-paper")
    assert cool.tone == "cool"
    assert cool.ink == "#1A222C"
    assert cool.spine == "#3F4D5C"
    assert cool.zero_v_color == "#8C99A6"
    assert cool.zero_v_lw == pytest.approx(0.6)
    assert cool.zero_h_color == "#C5CFD9"
    assert cool.zero_h_lw == pytest.approx(0.5)
    assert cool.window_color == "#EEF2F6"
    assert cool.linewidth == pytest.approx(1.15)
    assert cool.sem_alpha == pytest.approx(0.13)

    with bp.theme("brain-paper", tone="warm"):
        warm = resolve_style()
        assert warm.tone == "warm"
        assert warm.ink == "#262320"
        assert warm.spine == "#57504A"
        assert warm.zero_v_color == "#9E958C"
        assert warm.zero_h_color == "#D5CEC6"
        assert warm.window_color == "#F4F1EC"

    with bp.theme("brain-paper", tone="black"):
        blk = resolve_style()
        assert blk.tone == "black"
        assert blk.ink == "#000000"
        assert blk.spine == "#000000"


def test_panel_label_case_5a_default_and_5b_selectable():
    assert [panel_label(i) for i in range(3)] == ["a", "b", "c"]
    assert [panel_label(i, case="upper") for i in range(3)] == ["A", "B", "C"]
    with bp.theme("brain-paper", panel_label_case="upper"):
        assert [format_panel_label(i) for i in range(3)] == ["A", "B", "C"]
        assert [panel_label(i) for i in range(3)] == ["A", "B", "C"]
    assert [format_panel_label(i) for i in range(3)] == ["a", "b", "c"]


def test_erp_polarity_6b_default_and_6a_selectable():
    t = np.linspace(-0.2, 0.6, 81)
    y = np.sin(8 * t)

    # Default 6B: positive up
    fig, ax = plt.subplots()
    bp.erp.plot(y, times=t, unit="uV", ax=ax)
    assert not ax.yaxis_inverted()
    plt.close(fig)

    # 6A via polarity="negative_up"
    fig, ax = plt.subplots()
    bp.erp.plot(y, times=t, unit="uV", ax=ax, polarity="negative_up")
    assert ax.yaxis_inverted()
    plt.close(fig)

    # 6A via invert_y=True
    fig, ax = plt.subplots()
    bp.erp.plot(y, times=t, unit="uV", ax=ax, invert_y=True)
    assert ax.yaxis_inverted()
    plt.close(fig)

    # 6A via theme context
    with bp.theme("brain-paper", polarity="negative_up"):
        fig, ax = plt.subplots()
        bp.erp.plot(y, times=t, unit="uV", ax=ax)
        assert ax.yaxis_inverted()
        plt.close(fig)


def test_multi_condition_dash_redundancy_and_top_strip_legend():
    t = np.linspace(-0.2, 0.6, 81)
    conds_3 = np.vstack([np.sin(8 * t + i * 0.5) for i in range(3)])
    conds_5 = np.vstack([np.sin(8 * t + i * 0.4) for i in range(5)])

    # k < 4 -> solid lines
    fig, ax = plt.subplots()
    bp.erp.plot(conds_3, times=t, unit="uV", labels=["C0", "C1", "C2"], ax=ax)
    assert [ln.get_linestyle() for ln in ax.lines[:3]] == ["-", "-", "-"]
    plt.close(fig)

    # k >= 4 -> automatic dash redundancy + exterior top-strip legend
    assert len(MULTI_CONDITION_DASHES) == 6
    fig, ax = plt.subplots()
    bp.erp.plot(conds_5, times=t, unit="uV", labels=[f"C{i}" for i in range(5)], ax=ax)
    dash_states = [ln.is_dashed() for ln in ax.lines[:5]]
    assert dash_states == [False, True, True, True, True]
    leg = ax.get_legend()
    assert leg is not None
    bbox = leg.get_bbox_to_anchor().transformed(ax.transAxes.inverted())
    assert bbox.y0 >= 1.0
    plt.close(fig)

    # Explicit disable of dash redundancy
    fig, ax = plt.subplots()
    bp.erp.plot(conds_5, times=t, unit="uV", labels=[f"C{i}" for i in range(5)], ax=ax, dash_redundancy=False)
    assert all(not ln.is_dashed() for ln in ax.lines[:5])
    plt.close(fig)

    # Windows with k=2 also trigger clean exterior top-strip legend
    fig, ax = plt.subplots()
    bp.erp.plot(
        np.vstack([np.sin(8 * t), np.cos(8 * t)]),
        times=t,
        unit="uV",
        labels=["A", "B"],
        windows=[(0.30, 0.45, "P3")],
        ax=ax,
    )
    leg = ax.get_legend()
    assert leg is not None
    bbox = leg.get_bbox_to_anchor().transformed(ax.transAxes.inverted())
    assert bbox.y0 >= 1.0
    plt.close(fig)


def test_microstate_segmentation_solid_default_and_accessible_hatch():
    t = np.linspace(0.0, 0.5, 51)
    states = np.repeat(np.arange(4), 13)[: t.size]
    gfp = 1.0 + 0.3 * np.sin(12 * t)

    # Default Option 8B: clean solid color blocks (no hatch)
    fig, ax = plt.subplots()
    bp.microstate.plot(gfp, kind="gfp", times=t, labels=states, unit="uV", ax=ax)
    hatches_default = [p.get_hatch() for p in ax.collections if hasattr(p, "get_hatch") and p.get_hatch()]
    assert hatches_default == []
    plt.close(fig)

    # Accessible mode overlays hatches
    fig, ax = plt.subplots()
    bp.microstate.plot(gfp, kind="gfp", times=t, labels=states, unit="uV", ax=ax, accessible=True)
    hatches_acc = [p.get_hatch() for p in ax.collections if hasattr(p, "get_hatch") and p.get_hatch()]
    assert hatches_acc and all(h in MICROSTATE_HATCHES for h in hatches_acc)
    plt.close(fig)

    # plot_sequence solid default vs accessible hatch
    fig, ax = plt.subplots()
    bp.microstate.plot(states, kind="sequence", times=t, ax=ax)
    assert [p.get_hatch() for p in ax.patches if p.get_hatch()] == []
    plt.close(fig)

    fig, ax = plt.subplots()
    bp.microstate.plot(states, kind="sequence", times=t, ax=ax, accessible=True)
    seq_hatches = [p.get_hatch() for p in ax.patches if p.get_hatch()]
    assert seq_hatches and all(h in MICROSTATE_HATCHES for h in seq_hatches)
    plt.close(fig)


def test_three_selectable_style_presets_and_no_mne_preset():
    assert SELECTABLE_STYLE_PRESETS == ("brain-paper", "seaborn-paper", "fieldtrip")
    assert resolve_preset_name("default") == "brain-paper"
    assert resolve_preset_name("seaborn") == "seaborn-paper"
    assert resolve_preset_name("fieldtrip-classic") == "fieldtrip"

    # Explicitly NO MNE default preset anywhere
    all_names = set(TOKEN_PRESETS) | set(STYLE_ALIASES) | set(_CLI_STYLE_CHOICES)
    for forbidden in ("mne", "mne-default", "mne_default", "mne-paper"):
        assert forbidden not in all_names
        with pytest.raises(ValueError):
            resolve_style(forbidden)

    # Seaborn paper preset tokens
    sb = resolve_style("seaborn")
    assert sb.name == "seaborn-paper"
    assert sb.colors == SEABORN_COLORBLIND
    assert sb.cmap == "coolwarm"
    assert sb.title_size == pytest.approx(8.0)
    assert sb.font_size == pytest.approx(8.0)
    assert sb.tick_size == pytest.approx(7.5)
    assert sb.ink == "#262626"
    assert sb.axes_linewidth == pytest.approx(1.0)
    assert sb.tick_length == pytest.approx(4.8)
    assert sb.grid is False
    assert sb.linewidth == pytest.approx(1.25)
    assert sb.sem_alpha == pytest.approx(0.18)
    assert sb.zero_v_color == "#666666"
    assert sb.window_color == "#E5E7EB"
    assert sb.window_alpha == pytest.approx(0.55)

    # FieldTrip classic preset tokens
    ft = resolve_style("fieldtrip-classic")
    assert ft.name == "fieldtrip"
    assert ft.cmap == "viridis"
    assert ft.tfr_zero_color == "#FFFFFF"
    assert ft.tfr_zero_lw == pytest.approx(0.7)
    assert ft.topomap_sensors is False
    assert ft.font_size == pytest.approx(7.5)
    assert ft.ink == "#333333"
    assert ft.axes_linewidth == pytest.approx(0.7)
    assert ft.grid is True
    assert ft.guide == "#E5E7EB"
    assert ft.grid_linewidth == pytest.approx(0.45)
    assert ft.linewidth == pytest.approx(1.2)
    assert ft.sem_alpha == pytest.approx(0.16)

    # Verify FieldTrip grid ON for ERP/curve axes and OFF for topomap/TFR
    t = np.linspace(-0.2, 0.6, 81)
    freqs = np.linspace(4.0, 30.0, 10)
    tfr = np.ones((freqs.size, t.size))
    info = _make_info()
    topo = np.linspace(-1.0, 1.0, len(info.ch_names))

    with bp.theme("fieldtrip"):
        fig, (ax_erp, ax_tfr, ax_topo) = plt.subplots(1, 3, figsize=(9, 2.5))
        bp.erp.plot(np.sin(8 * t), times=t, unit="uV", ax=ax_erp)
        bp.tfr.plot(tfr, times=t, freqs=freqs, ax=ax_tfr)
        bp.topo.plot(topo, info=info, unit="uV", time=0.2, ax=ax_topo)
        assert ax_erp.yaxis.get_gridlines()[0].get_visible()
        assert ax_tfr.collections[0].get_cmap().name == "viridis"
        assert ax_topo.images[0].get_cmap().name == "viridis"
        assert not ax_tfr.xaxis.get_gridlines()[0].get_visible()
        plt.close(fig)


def test_cli_style_flags_parsing():
    parser = _build_parser()
    args = parser.parse_args(
        [
            "--style",
            "seaborn-paper",
            "--tone",
            "warm",
            "--panel-label-case",
            "upper",
            "--polarity",
            "negative_up",
            "--accessible",
            "version",
        ]
    )
    assert args.style == "seaborn-paper"
    assert args.tone == "warm"
    assert args.panel_label_case == "upper"
    assert args.polarity == "negative_up"
    assert args.accessible is True

    args2 = parser.parse_args(["erp", "--style", "fieldtrip", "--accessible", "spec.json"])
    assert args2.style == "fieldtrip"
    assert args2.accessible is True

    args3 = parser.parse_args(["--accessible", "sequence", "spec.json"])
    assert args3.accessible is True

    args4 = parser.parse_args(["sequence", "spec.json"])
    assert args4.accessible is False

    with pytest.raises(SystemExit):
        parser.parse_args(["--style", "mne", "version"])


def test_worker_and_cli_style_propagation_end_to_end(tmp_path):
    import importlib.util
    import json

    from brainplot.cli import main as cli_main

    worker_path = Path(bp.__file__).resolve().with_name("_worker.py")
    spec = importlib.util.spec_from_file_location("_brainplot_worker_test", worker_path)
    worker_mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(worker_mod)

    style_ctx = {
        "style": "seaborn-paper",
        "palette": "colorblind",
        "tone": "warm",
        "panel_label_case": "upper",
        "polarity": "negative_up",
        "cmap": "coolwarm",
        "accessible": True,
    }

    # Unit-level propagation checks across operation categories
    erp_spec = worker_mod._apply_style_context("erp", {}, style_ctx)
    assert erp_spec["style"] == "seaborn-paper"
    assert erp_spec["polarity"] == "negative_up"
    assert erp_spec["cmap"] == "coolwarm"
    assert "tone" not in erp_spec
    assert "accessible" not in erp_spec

    compose_spec = worker_mod._apply_style_context("compose", {}, style_ctx)
    assert compose_spec["preset"] == "seaborn-paper"
    assert compose_spec["palette"] == "colorblind"
    assert compose_spec["tone"] == "warm"
    assert compose_spec["panel_label_case"] == "upper"
    assert compose_spec["polarity"] == "negative_up"
    assert compose_spec["accessible"] is True

    seq_spec = worker_mod._apply_style_context("sequence", {}, style_ctx)
    assert seq_spec["preset"] == "seaborn-paper"
    assert seq_spec["tone"] == "warm"
    assert seq_spec["accessible"] is True
    assert seq_spec["hatch"] is True

    # Strict-schema operations (distribution) must not receive unknown keys
    dist_spec = worker_mod._apply_style_context("distribution", {"kind": "ecdf"}, style_ctx)
    assert dist_spec["preset"] == "seaborn-paper"
    assert "tone" not in dist_spec
    assert "accessible" not in dist_spec
    assert "cmap" not in dist_spec

    # Real subprocess + CLI end-to-end check using sequence plot (exercises _do + _run_sequence + CLI --accessible)
    csv_path = tmp_path / "states.csv"
    csv_path.write_text(
        "subject,trial,state,start_ms,end_ms\n"
        "S01,T1,A,0,120\n"
        "S01,T1,B,120,260\n"
        "S01,T1,C,260,400\n"
        "S02,T1,A,0,150\n"
        "S02,T1,C,150,300\n"
        "S02,T1,B,300,400\n",
        encoding="utf-8",
    )
    out_theme = tmp_path / "out_theme"
    spec_theme = {
        "data": str(csv_path),
        "kind": "occupancy",
        "out_dir": str(out_theme),
        "title": "Subprocess Theme Propagation",
    }
    with bp.theme(
        "seaborn-paper",
        tone="warm",
        panel_label_case="upper",
        polarity="negative_up",
        cmap="coolwarm",
        accessible=True,
    ):
        paths = bp.microstate.plot(spec_theme, kind="sequence", show=False)
    assert paths and any(Path(p).is_file() for p in paths)

    out_cli = tmp_path / "out_cli"
    spec_cli_path = tmp_path / "seq_spec.json"
    spec_cli_path.write_text(
        json.dumps(
            {
                "data": str(csv_path),
                "kind": "scanpath",
                "out_dir": str(out_cli),
                "title": "CLI Accessible Propagation",
            }
        ),
        encoding="utf-8",
    )
    try:
        rc = cli_main(
            [
                "--style",
                "seaborn-paper",
                "--tone",
                "warm",
                "--panel-label-case",
                "upper",
                "--polarity",
                "negative_up",
                "--accessible",
                "sequence",
                str(spec_cli_path),
            ]
        )
        assert rc == 0
        ctx = bp.active_style_context()
        assert ctx["style"] == "seaborn-paper"
        assert ctx["tone"] == "warm"
        assert ctx["panel_label_case"] == "upper"
        assert ctx["polarity"] == "negative_up"
        assert ctx["cmap"] == "coolwarm"
        assert ctx["accessible"] is True
        assert any(out_cli.rglob("*.png"))
    finally:
        bp.set_style("brain-paper")


def test_residual_polarity_defaults_in_brain_plot(tmp_path):
    from brainplot._spec import compose as brain_plot
    from brainplot._preset_style import IdentityRegistry

    erp_csv = tmp_path / "erp_table.csv"
    erp_csv.write_text(
        "group,condition,subject_id,time_ms,channel,value\n"
        "Ctrl,Std,S1,-100,Cz,0.1\n"
        "Ctrl,Std,S1,100,Cz,2.5\n"
        "Ctrl,Std,S1,300,Cz,4.2\n"
        "Ctrl,Std,S2,-100,Cz,-0.2\n"
        "Ctrl,Std,S2,100,Cz,2.1\n"
        "Ctrl,Std,S2,300,Cz,3.8\n",
        encoding="utf-8",
    )
    panel_spec = {"type": "erp_table", "channel": "Cz"}
    reg = IdentityRegistry("brain-paper")

    # Default polarity is positive_up (not inverted)
    fig, ax = plt.subplots()
    brain_plot._draw_erp_table_panel(ax, panel_spec, erp_csv, reg)
    assert not ax.yaxis_inverted()
    plt.close(fig)

    # Legacy default polarity preserves negative_up (inverted)
    fig, ax = plt.subplots()
    brain_plot._draw_erp_table_panel(ax, panel_spec, erp_csv, reg, default_polarity="negative_up")
    assert ax.yaxis_inverted()
    plt.close(fig)

    # Explicit negative_up overrides positive_up default
    fig, ax = plt.subplots()
    brain_plot._draw_erp_table_panel(ax, {**panel_spec, "polarity": "negative_up"}, erp_csv, reg)
    assert ax.yaxis_inverted()
    plt.close(fig)


# --- Consolidated opt-in presentation style checks (formerly test_style_upgrade.py) ---


def _check_profile_render(tmp_path, preset, width):
    import xml.etree.ElementTree as ET

    from brainplot._preset_style import IdentityRegistry as PresetIdentityRegistry
    from brainplot._preset_style import get_preset, quiet_grid, rc_params

    p = get_preset(preset)
    registry = PresetIdentityRegistry.for_preset(preset)
    with plt.rc_context(rc_params(preset)):
        fig, ax = plt.subplots(figsize=(width / 25.4, 80 / 25.4))
        for index in range(7):
            ax.plot(
                [0, 1, 2, 3],
                [index, index + 0.4, index - 0.3, index + 0.2],
                label=f"Response {index + 1}",
                **registry.series_encoding(str(index)),
            )
        quiet_grid(ax)
        ax.set_title("Response time and group contrasts")
        ax.set_xlabel("Time (ms)")
        ax.legend(ncols=2)
        assert not ax.spines["right"].get_visible()
        assert ax.get_axisbelow() is True
        assert any(line.get_visible() for line in ax.get_ygridlines())
        assert not any(line.get_visible() for line in ax.get_xgridlines())
        assert tuple(round(value * 25.4) for value in fig.get_size_inches()) == (width, 80)
        out_svg, out_png = tmp_path / "plot.svg", tmp_path / "plot.png"
        fig.savefig(out_svg, metadata={"Date": None})
        fig.savefig(out_png, dpi=p["dpi"])
        assert out_png.stat().st_size >= 10_000
        root = ET.parse(out_svg).getroot()
        assert root.attrib["width"].endswith("pt")
        assert any(
            node.text == "Response time and group contrasts" for node in root.iter("{http://www.w3.org/2000/svg}text")
        )
        out_again = tmp_path / "repeat.svg"
        fig.savefig(out_again, metadata={"Date": None})
        assert out_svg.read_bytes() == out_again.read_bytes()
        plt.close(fig)


@pytest.mark.parametrize(
    ("preset", "width"),
    [("brain-editorial", 180), ("brain-accessible", 180), ("brain-talk", 192)],
)
def test_profile_render_presets(tmp_path, preset, width):
    _check_profile_render(tmp_path, preset, width)


def test_paper_identity_and_typography_preserved():
    from brainplot._preset_style import PALETTES, get_preset, rc_params
    from brainplot._preset_style import IdentityRegistry as PresetIdentityRegistry

    reg = PresetIdentityRegistry.for_preset("brain-paper")
    assert [reg.color_for_series(name) for name in "AB"] == [
        (PALETTES["okabe_ito_print"][0], "-"),
        (PALETTES["okabe_ito_print"][1], "-"),
    ]
    assert "marker" not in reg.series_encoding("A")
    assert "axes.titlelocation" not in rc_params("brain-paper")
    assert get_preset("brain-paper")["font_size"] == 7.0


def test_accessible_colors_and_stable_secondary_encodings():
    from brainplot._preset_style import PALETTES, contrast_ratio
    from brainplot._preset_style import IdentityRegistry as PresetIdentityRegistry

    reg = PresetIdentityRegistry.for_preset("brain-accessible")
    styles = [reg.series_encoding(str(i)) for i in range(7)]
    assert len({s["linestyle"] for s in styles}) == 7
    assert len({s["marker"] for s in styles}) == 7
    assert all(contrast_ratio(s["color"], "white") >= 3 for s in styles)
    assert reg.series_encoding("2", "#124444") == styles[2]
    override = PresetIdentityRegistry.for_preset("brain-accessible", palette_name="lancet")
    assert override.color_for_series("A", "#123456", "--") == ("#123456", "--")
    assert override.color_for_series("B")[0] == PALETTES["lancet"][1]


def test_label_contrast_and_long_panel_names():
    from brainplot._preset_style import contrast_ratio, panel_label, readable_ink

    for background in ("black", "white", "#777777", "#32646f", "#da4758"):
        assert contrast_ratio(readable_ink(background), background) >= 4.5
    assert [panel_label(i) for i in (0, 25, 26, 51, 52, 701, 702)] == ["a", "z", "aa", "az", "ba", "zz", "aaa"]
    assert [panel_label(i, "legacy") for i in (0, 25)] == ["A", "Z"]
    assert panel_label(26, "nature") == "aa"
    for index in (-1, 1.5, True):
        with pytest.raises(ValueError):
            panel_label(index)
