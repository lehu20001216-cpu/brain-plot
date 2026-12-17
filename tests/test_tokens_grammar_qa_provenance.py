"""Unit tests for Design Tokens & CVD/grayscale audit, Grammar+IdentityRegistry, Layout QA, and Schema/Provenance."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brainplot._readers import tabular as brain_adapters
from brainplot._spec import compose as brain_plot
from brainplot import _qa as brain_qa
from brainplot import _preset_style as brain_style
from brainplot._spec import grammar as grammar_plot
from brainplot._spec import neuro_map as neuro_map_plot
from brainplot import _provenance as provenance
import brainplot
from brainplot import _house, _style, _tokens


# ---------------------------------------------------------------------------
# 1. Design Tokens & CVD-Safe Palettes
# ---------------------------------------------------------------------------


def test_design_tokens_unify_house_style_and_journal_presets():
    journal_presets = (
        "brain-paper",
        "brain-slide",
        "nature",
        "cell",
        "neuroimage",
        "elife",
        "brain-editorial",
        "brain-accessible",
        "brain-talk",
        "legacy",
    )
    for name in journal_presets:
        tok = brain_style.get_tokens(name)
        assert isinstance(tok, _tokens.DesignTokens)
        preset = brain_style.get_preset(name)
        assert preset["width_mm"] == tok.canvas.width_mm
        assert preset["double_col_mm"] == tok.canvas.double_col_mm
        assert preset["single_col_mm"] == tok.canvas.single_col_mm
        assert preset["font_size"] == tok.typography.font_size
        assert preset["axes_linewidth"] == tok.strokes.axes_linewidth
        assert brain_style.rc_params(name)["font.size"] == tok.typography.font_size
        # In-memory brainplot theme supports lossless switching across all journal presets
        with brainplot.theme(name, palette="okabe_ito") as active:
            assert active.name == name
            assert active.colors == _tokens.PALETTE_DEFINITIONS["okabe_ito"]

    assert brain_style.resolve_journal_width_mm("nature", "single") == 89.0
    assert brain_style.resolve_journal_width_mm("nature", "mid") == 120.0
    assert brain_style.resolve_journal_width_mm("nature", "double") == 183.0
    assert brain_style.resolve_journal_width_mm("cell", "single") == 85.0
    assert brain_style.resolve_journal_width_mm("neuroimage", "double") == 190.0
    assert brain_style.resolve_journal_width_mm("elife", "single") == 88.0
    assert brain_style.resolve_journal_width_mm("brain-slide", "single") == 90.0
    assert _house.STYLE == brain_style.rc_params("brain-paper")
    assert _house.LANCET == brain_style.PALETTES["lancet"]
    assert _house.WIDTH_PRESETS_MM["neuroimage-190"] == 190.0
    assert _house.WIDTH_PRESETS_MM["elife-180"] == 180.0
    assert _style.resolve_style("neuroimage").name == "neuroimage"
    assert _style.resolve_style("elife").name == "elife"

    with pytest.raises(ValueError, match="Unknown columns"):
        brain_style.resolve_journal_width_mm("nature", "quad")


def test_cvd_simulation_and_grayscale_palette_audit():
    # Pure red and green become close under deuteranopia
    red_d = brain_style.simulate_cvd("#ED0000", "deuteranopia")
    green_d = brain_style.simulate_cvd("#42B540", "deuteranopia")
    assert brain_style.perceptual_distance(red_d, green_d) < brain_style.perceptual_distance("#ED0000", "#42B540")

    # Grayscale conversion preserves relative luminance ordering
    g_dark = brain_style.to_grayscale_hex("#1C2637")
    g_light = brain_style.to_grayscale_hex("#E69F00")
    assert brain_style.relative_luminance(g_dark) < brain_style.relative_luminance(g_light)

    # CVD-safe palettes pass for 4 series
    okabe_report = brain_style.audit_palette("okabe_ito", n_colors=4)
    assert okabe_report["cvd_safe"] is True
    assert okabe_report["min_delta_e"]["deuteranopia"] >= 12.0
    assert brain_style.is_cvd_safe("okabe_ito", n_colors=4) is True

    contrast_report = brain_style.audit_palette("contrast", n_colors=4, redundant_encoding=True)
    assert contrast_report["background_safe"] is True
    assert contrast_report["min_delta_e"]["deuteranopia"] >= 20.0
    assert contrast_report["min_delta_e"]["protanopia"] >= 20.0
    assert contrast_report["passed"] is True

    # Red + green custom palette fails deuteranopia without redundant encoding, passes with it
    rg = ["#D62728", "#2CA02C"]
    rg_fail = brain_style.audit_palette(rg, redundant_encoding=False)
    assert rg_fail["cvd_safe"] is False
    assert rg_fail["passed"] is False
    assert rg_fail["recommendations"]

    rg_mitigated = brain_style.audit_palette(rg, redundant_encoding=True)
    assert rg_mitigated["passed"] is True

    with pytest.raises(ValueError, match="Unknown CVD deficiency"):
        brain_style.simulate_cvd("#0072B2", "achromatopsia")
    with pytest.raises(ValueError, match="Unknown palette"):
        brain_style.audit_palette("nonexistent_palette")


# ---------------------------------------------------------------------------
# 2. Declarative Grammar & Cross-Panel IdentityRegistry
# ---------------------------------------------------------------------------


def test_grammar_facets_and_cross_panel_identity_registry(tmp_path):
    rng = np.random.default_rng(7)
    # ERP table with two conditions: Alpha, Beta
    times = np.linspace(-100, 500, 31)
    erp_rows = []
    for cond, amp in (("Alpha", -3.0), ("Beta", -1.2)):
        for s in range(4):
            wave = amp * np.exp(-((times - 300) ** 2) / (2 * 60**2)) + 0.2 * rng.normal(size=len(times))
            for t_ms, v in zip(times, wave):
                erp_rows.append(
                    {
                        "group": "All",
                        "condition": cond,
                        "subject_id": f"S{s}",
                        "channel": "Cz",
                        "time_ms": t_ms,
                        "value": v,
                    }
                )
    erp_csv = tmp_path / "erp.csv"
    pd.DataFrame(erp_rows).to_csv(erp_csv, index=False)

    # Faceted behavioral timeseries where facet "TaskB" intentionally omits "Alpha"
    # so without IdentityRegistry pre-registration "Beta" would shift to color 0!
    beh_rows = []
    for task in ("TaskA", "TaskB"):
        conds = ("Alpha", "Beta") if task == "TaskA" else ("Beta",)
        for cond in conds:
            for t in (0, 100, 200, 300):
                for s in range(4):
                    beh_rows.append(
                        {
                            "subject_id": f"S{s}",
                            "task": task,
                            "condition": cond,
                            "time_ms": t,
                            "score": (1.0 if cond == "Alpha" else 0.5) + 0.001 * t + rng.normal(0, 0.05),
                        }
                    )
    beh_csv = tmp_path / "beh_facets.csv"
    pd.DataFrame(beh_rows).to_csv(beh_csv, index=False)

    # Direct facet check with redundant encoding (brain-accessible)
    reg = brain_style.IdentityRegistry.for_preset("brain-accessible")
    fig = plt.figure(figsize=(6, 3))
    gs = fig.add_gridspec(1, 1)
    df_beh = pd.read_csv(beh_csv)
    ax0 = grammar_plot.draw_grammar_panel(
        fig,
        gs[0, 0],
        df_beh,
        {
            "geom": "timeseries",
            "x": "time_ms",
            "y": "score",
            "hue": "condition",
            "facet_col": "task",
            "ref_lines": [{"axis": "x", "value": 100}],
        },
        registry=reg,
    )
    facet_axes = ax0._brainplot_facet_axes
    assert len(facet_axes) == 2
    # Beta color/linestyle/marker in TaskB must match Beta in TaskA (locked via IdentityRegistry!)
    expected_beta = reg.series_encoding("Beta")
    task_b_data_lines = [ln for ln in facet_axes[1].get_lines() if ln.get_label() == "Beta"]
    assert len(task_b_data_lines) == 1
    assert matplotlib.colors.to_hex(task_b_data_lines[0].get_color()).lower() == expected_beta["color"].lower()
    assert task_b_data_lines[0].get_marker() == expected_beta["marker"]
    # Shared facet legend: only top-right facet has legend, left facet has no duplicate legend
    assert facet_axes[0].get_legend() is None
    assert facet_axes[1].get_legend() is not None
    assert [t.get_text() for t in facet_axes[1].get_legend().get_texts()] == ["Alpha", "Beta"]
    # Structural ref_line applied consistently to both facets
    assert len(facet_axes[0].get_lines()) >= 3  # 2 data lines + 1 ref_line
    assert len(facet_axes[1].get_lines()) >= 2  # 1 data line + 1 ref_line
    plt.close(fig)

    # Full Figure Contract v2.0 composition with shared_legend and sharey_with
    spec = {
        "spec_version": "2.0",
        "name": "fig_registry_shared",
        "preset": "brain-accessible",
        "width_mm": 183,
        "height_mm": 105,
        "claim": "Cross-panel IdentityRegistry locks colors, linestyles, markers, and unified legend.",
        "time_locked_to": "stimulus onset",
        "shared_legend": "bottom",
        "check_palette": True,
        "out_dir": str(tmp_path / "out"),
        "layout": {"rows": 1, "cols": 2},
        "datasets": {"erp": {"path": str(erp_csv)}, "beh": {"path": str(beh_csv)}},
        "panels": [
            {"type": "erp_table", "dataset": "erp", "channel": "Cz", "title": "ERP Cz", "row": 0, "col": 0},
            {
                "type": "grammar",
                "dataset": "beh",
                "geom": "timeseries",
                "x": "time_ms",
                "y": "score",
                "hue": "condition",
                "facet_col": "task",
                "ref_lines": [{"axis": "x", "value": 100}],
                "row": 0,
                "col": 1,
            },
        ],
    }
    assert brain_plot.validate_contract(spec, base_dir=tmp_path) == []
    rec = brain_plot.compose_figure(spec, base_dir=tmp_path)
    assert Path(rec["outputs"]["png"]).exists()
    assert rec["qa"]["fail_count"] == 0, rec["qa"]
    pal_check = next(c for c in rec["qa"]["checks"] if c["check_id"] == "palette_accessibility")
    assert pal_check["severity"] == "PASS"

    # sharey_with validation rejects forward references
    bad_sharey = {
        "panels": [
            {"type": "erp_table", "data": str(erp_csv), "sharey_with": 1},
            {"type": "erp_table", "data": str(erp_csv)},
        ]
    }
    assert any("sharey_with" in e for e in brain_plot.validate_contract(bad_sharey))


# ---------------------------------------------------------------------------
# 3. Constraint-Based Layout & QA
# ---------------------------------------------------------------------------


def test_qa_locatable_diagnostics_and_auto_repair():
    # (a) Clipped text & clipped legend diagnostics include panel_id, role, edges, overflow_px
    fig, ax = plt.subplots(figsize=(3.0, 2.2), dpi=100)
    ax._brainplot_panel_id = "panel_a"
    ax.plot([0, 1], [0, 1], label="Condition Alpha Long Label")
    ax.text(1.15, 0.5, "OverflowRightAnnotation", transform=ax.transAxes)
    ax.legend(loc="center left", bbox_to_anchor=(0.95, 0.5))
    qa = brain_qa.evaluate_figure(fig, preset_name="cell")
    plt.close(fig)

    by_id = {c["check_id"]: c for c in qa["checks"]}
    assert by_id["canvas_clip"]["severity"] == "FAIL"
    assert any(
        d["panel_id"] == "panel_a" and "right" in d["edges"] and d["overflow_px"] > 0
        for d in by_id["canvas_clip"]["diagnostics"]
    )
    assert by_id["legend_clip"]["severity"] == "FAIL"
    assert by_id["legend_clip"]["diagnostics"][0]["panel_id"] == "panel_a"

    # (b) auto_repair_layout resolves crowded x-tick overlaps via targeted rotation
    def _render_crowded(overrides):
        f = plt.figure(figsize=(85 * brain_style.MM, 65 * brain_style.MM), dpi=150, layout="constrained")
        f.get_layout_engine().set(**overrides)
        a = f.add_subplot(1, 1, 1)
        a._brainplot_panel_id = "panel_a"
        cats = ["VeryLongCondOne", "VeryLongCondTwo", "VeryLongCondThree", "VeryLongCondFour"]
        a.bar(range(len(cats)), [1.0, 2.0, 1.5, 2.5])
        a.set_xticks(range(len(cats)))
        a.set_xticklabels(cats)
        a.set_ylabel("Value")
        return f

    fig_rep, qa_rep = brain_qa.auto_repair_layout(_render_crowded, spec={}, preset_name="cell")
    plt.close(fig_rep)
    assert qa_rep["fail_count"] == 0, qa_rep
    assert any("rotated crowded x-tick labels" in act for r in qa_rep["repairs_applied"] for act in r["actions"])


def test_narrow_journal_widths_compose_cleanly(tmp_path):
    csv_path = tmp_path / "narrow.csv"
    pd.DataFrame(
        {
            "x": [1, 2, 3, 4, 5, 6],
            "y": [2.1, 3.0, 3.8, 5.2, 5.9, 7.1],
            "group": ["Ctrl", "Ctrl", "Ctrl", "Exp", "Exp", "Exp"],
        }
    ).to_csv(csv_path, index=False)
    for preset_name in ("cell", "nature", "brain-slide"):
        w_mm = brain_style.resolve_journal_width_mm(preset_name, "single")
        spec = {
            "spec_version": "2.0",
            "name": f"narrow_{preset_name}",
            "preset": preset_name,
            "width_mm": w_mm,
            "height_mm": 72.0,
            "claim": "Single-column journal width renders without clipping.",
            "time_locked_to": "response",
            "out_dir": str(tmp_path / f"out_{preset_name}"),
            "panels": [
                {
                    "type": "stats_scatter",
                    "data": str(csv_path),
                    "x": "x",
                    "y": "y",
                    "group_col": "group",
                    "title": f"{preset_name} {w_mm:g}mm",
                },
            ],
        }
        rec = brain_plot.compose_figure(spec, base_dir=tmp_path)
        assert rec["qa"]["fail_count"] == 0, (preset_name, rec["qa"])


# ---------------------------------------------------------------------------
# 4. Semantic Schema Inference & Coordinate Reference Space / Provenance
# ---------------------------------------------------------------------------


def test_semantic_schema_inference_and_validation(tmp_path):
    df = pd.DataFrame(
        {
            "subject_id": ["S1", "S1", "S1", "S1", "S2", "S2", "S2", "S2"],
            "group": ["Ctrl", "Ctrl", "Ctrl", "Ctrl", "Pat", "Pat", "Pat", "Pat"],
            "condition": ["Go", "Go", "NoGo", "NoGo", "Go", "Go", "NoGo", "NoGo"],
            "time_ms": [0, 100, 0, 100, 0, 100, 0, 100],
            "rt": [410.0, 425.0, 460.0, 480.0, 430.0, 445.0, 500.0, 515.0],
            "accuracy": [0.95, 0.90, 0.85, 0.88, 0.92, 0.91, 0.80, 0.82],
            "n400_uv": [-2.1, -2.5, -3.4, -3.1, -1.8, -2.0, -2.9, -2.7],
            "freq_hz": [6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0],
        }
    )
    schema = brain_adapters.infer_table_schema(df)
    assert schema["roles"]["subject"] == "subject_id"
    assert schema["roles"]["group"] == "group"
    assert schema["roles"]["condition"] == "condition"
    assert schema["roles"]["time"] == "time_ms"
    assert schema["units"]["time_ms"]["unit"] == "ms"
    assert schema["units"]["rt"] == {"unit": "ms", "basis": "range"}
    assert schema["units"]["accuracy"] == {"unit": "proportion", "basis": "range"}
    assert schema["units"]["n400_uv"]["unit"] == "µV"
    assert schema["units"]["freq_hz"]["unit"] == "Hz"
    assert schema["n_subjects"] == 2
    assert schema["repeated_measures"] is True
    assert schema["is_trial_level"] is False

    # Validated pass
    validated = brain_adapters.validate_table_schema(
        df,
        required_roles=("subject", "condition", "time"),
        expected_units={"time_ms": "ms", "accuracy": "proportion", "n400_uv": "µV"},
        require_finite=("rt", "n400_uv"),
    )
    assert validated["dimensions"] == {"n_rows": 8, "n_cols": 8}

    # Unit mismatch warning when column named in seconds has millisecond-scale values
    df_warn = pd.DataFrame({"time_s": [0.0, 200.0, 400.0], "value": [1.0, 2.0, 3.0]})
    s_warn = brain_adapters.infer_table_schema(df_warn)
    assert any("seconds" in w and "ms" in w for w in s_warn["warnings"])

    # Validation raises clear errors on missing role, wrong unit, or NaN
    with pytest.raises(ValueError, match="missing required semantic role 'channel'"):
        brain_adapters.validate_table_schema(df, required_roles=("channel",))
    with pytest.raises(ValueError, match="does not match expected unit 's'"):
        brain_adapters.validate_table_schema(df, expected_units={"time_ms": "s"})
    df_nan = df.copy()
    df_nan.loc[0, "rt"] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        brain_adapters.validate_table_schema(df_nan, require_finite=("rt",))

    # inspect_path attaches schema for CSV tables
    csv_path = tmp_path / "beh_schema.csv"
    df.to_csv(csv_path, index=False)
    info = brain_adapters.inspect_path(csv_path)
    assert "schema" in info
    assert info["schema"]["roles"]["subject"] == "subject_id"


def test_coordinate_reference_space_and_provenance(tmp_path):
    # Explicit normalization & aliases
    mni = provenance.normalize_coordinate_space("mni_152")
    assert mni["space"] == "MNI152" and mni["units"] == "mm" and mni["source_of_truth"] == "explicit"

    tal = provenance.normalize_coordinate_space("talairach")
    assert tal["space"] == "Talairach" and tal["units"] == "mm"

    # NIfTI sform_code inference (4 -> MNI152, 3 -> Talairach)
    sform_mni = provenance.normalize_coordinate_space(sform_code=4)
    assert sform_mni["space"] == "MNI152" and sform_mni["source_of_truth"] == "nifti_sform"
    sform_tal = provenance.normalize_coordinate_space(qform_code=3)
    assert sform_tal["space"] == "Talairach" and sform_tal["source_of_truth"] == "nifti_qform"

    # Surface mesh default
    surf = neuro_map_plot.resolve_neuro_coordinate_space({"type": "brain_surface", "mesh": "fsaverage5"})
    assert surf["space"] == "fsaverage5" and surf["source_of_truth"] == "surface_mesh"

    # Strict rejects unknown space
    with pytest.raises(ValueError, match="Unknown coordinate_space"):
        provenance.normalize_coordinate_space("mars_atlas_99", strict=True)

    # provenance.seal embeds optional metadata while remaining backwards-compatible
    inp = tmp_path / "input.csv"
    inp.write_text("a,b\n1,2\n", encoding="utf-8")
    stem = tmp_path / "fig_v01"
    (tmp_path / "fig_v01.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    captured = provenance.capture([inp])
    provenance.seal(stem, captured, metadata={"coordinate_space": mni, "preset": "nature"})
    receipt = json.loads((tmp_path / "fig_v01.png.provenance.json").read_text(encoding="utf-8"))
    assert receipt["metadata"]["coordinate_space"]["space"] == "MNI152"
    assert receipt["metadata"]["preset"] == "nature"

    # compose_figure records coordinate_space in _run.json and _caption.md
    csv_path = tmp_path / "coords_scatter.csv"
    pd.DataFrame({"x": [1, 2, 3, 4], "y": [2, 3, 5, 6]}).to_csv(csv_path, index=False)
    spec = {
        "spec_version": "2.0",
        "name": "fig_coord_prov",
        "preset": "neuroimage",
        "width_mm": 120,
        "height_mm": 80,
        "claim": "ROI coordinates recorded in MNI152 reference space.",
        "time_locked_to": "stimulus onset",
        "out_dir": str(tmp_path / "out"),
        "panels": [
            {
                "type": "stats_scatter",
                "data": str(csv_path),
                "x": "x",
                "y": "y",
                "title": "MNI152 ROI Summary",
                "coordinate_space": "MNI152",
            }
        ],
    }
    rec = brain_plot.compose_figure(spec, base_dir=tmp_path)
    stem_out = Path(rec["outputs"]["png"]).with_suffix("")
    cap_txt = Path(f"{stem_out}_caption.md").read_text(encoding="utf-8")
    assert "## Coordinate Reference Spaces" in cap_txt
    assert "MNI152 (mm)" in cap_txt
    assert any(p.get("coordinate_space", {}).get("space") == "MNI152" for p in rec["provenance"])
