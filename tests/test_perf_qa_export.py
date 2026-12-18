"""Regression tests for QA single-draw probing, single-pass PNG/TIFF export, and split artifact QA."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from PIL import Image
import pytest

from brainplot import _export, _qa


def _checks_by_id(report: dict) -> dict[str, dict]:
    return {c["check_id"]: c for c in report["checks"]}


def _make_erp_grid(n_panels: int, *, dpi: float = 100.0):
    nrows = int(np.ceil(np.sqrt(n_panels)))
    ncols = int(np.ceil(n_panels / nrows))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.2 * nrows), dpi=dpi, layout="constrained")
    axes_flat = np.atleast_1d(axes).ravel()
    t = np.linspace(-0.2, 0.8, 120)
    for idx, ax in enumerate(axes_flat):
        if idx >= n_panels:
            ax.set_visible(False)
            continue
        ax.plot(t, np.sin(2 * np.pi * 2.0 * t + idx * 0.3), color="#0072B2", lw=1.6, label="Cond A")
        ax.plot(t, np.cos(2 * np.pi * 2.0 * t + idx * 0.2), color="#D55E00", lw=1.6, label="Cond B")
        ax.axvline(0.0, color="#555555", ls="--", lw=0.8)
        ax.axhline(0.0, color="#555555", ls=":", lw=0.8)
        ax.axvspan(0.25, 0.40, color="#CBD5E1", alpha=0.25)
        ax.set_title(f"Ch {idx + 1}")
        if idx == 0:
            ax.legend(frameon=False, fontsize=7)
    return fig


@pytest.mark.parametrize("n_panels", [1, 4, 9])
@pytest.mark.parametrize("dpi", [100.0, 300.0])
def test_evaluate_figure_single_draw_on_agg_with_reference_artists(n_panels: int, dpi: float) -> None:
    fig = _make_erp_grid(n_panels, dpi=dpi)
    try:
        orig_engine = fig.get_layout_engine()
        before_rgba = None
        if dpi <= _qa._QA_PROBE_MAX_DPI:
            fig.canvas.draw()
            before_rgba = np.asarray(fig.canvas.buffer_rgba()).copy()

        draw_calls = 0
        orig_draw = fig.canvas.draw

        def _counting_draw(*args, **kwargs):
            nonlocal draw_calls
            draw_calls += 1
            return orig_draw(*args, **kwargs)

        with patch.object(fig.canvas, "draw", side_effect=_counting_draw):
            qa = _qa.evaluate_figure(fig)

        assert draw_calls == 1, f"Expected exactly 1 full canvas.draw() call, got {draw_calls}"
        assert qa["fail_count"] == 0, qa
        assert _checks_by_id(qa)["empty_data_panel"]["severity"] == "PASS"
        assert float(fig.dpi) == dpi
        assert fig.get_layout_engine() is orig_engine

        if before_rgba is not None:
            after_rgba = np.asarray(fig.canvas.buffer_rgba()).copy()
            assert np.array_equal(after_rgba, before_rgba), (
                "Agg canvas buffer must match Draw #1 pixel-for-pixel after evaluate_figure()"
            )
    finally:
        plt.close(fig)


@pytest.mark.parametrize("hide_mode", ["invisible", "alpha_zero"])
def test_transparent_ppt_axis_with_ref_line_and_clip_hidden_data_fails_empty_panel(hide_mode: str) -> None:
    fig = plt.figure(figsize=(5.0, 3.0), dpi=100.0)
    try:
        fig.patch.set_facecolor("none")
        fig.patch.set_alpha(0.0)
        ax = fig.add_subplot(111)
        if hide_mode == "invisible":
            ax.patch.set_visible(False)
        else:
            ax.patch.set_facecolor("none")
            ax.patch.set_alpha(0.0)

        # Data line lies inside xlim/ylim (passes structural check), but is clipped away outside ax.bbox.
        (line,) = ax.plot([0.1, 0.9], [0.2, 0.8], color="#0072B2", lw=2.0)
        line.set_clip_box(mtransforms.Bbox.from_bounds(0.0, 0.0, 1.0, 1.0))
        ref_line = ax.axvline(0.5, color="#D55E00", lw=2.5)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)

        qa = _qa.evaluate_figure(fig, mode="ppt", free_aspect=True)
        chk = _checks_by_id(qa)["empty_data_panel"]
        assert chk["severity"] == "FAIL", qa
        assert any(d.get("reason") == "zero_visual_content_in_axes" for d in chk["diagnostics"]), chk
        assert ref_line.get_visible() is True
    finally:
        plt.close(fig)


def test_text_contrast_over_axvspan_preserved_when_dpi_downgraded() -> None:
    fig, ax = plt.subplots(figsize=(4.5, 3.0), dpi=300.0)
    try:
        x = np.linspace(0.0, 1.0, 60)
        ax.plot(x, 0.2 + 0.1 * np.sin(6 * x), color="#0072B2", lw=1.8)
        # Dark shaded axvspan with dark text directly on top -> must fail text_contrast even when dpi_downgraded=True.
        ax.axvspan(0.25, 0.75, color="#111111", alpha=0.95)
        ax.text(0.5, 0.7, "Dark on Dark", ha="center", va="center", color="#1A1A1A", fontsize=10)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)

        qa = _qa.evaluate_figure(fig)
        assert _checks_by_id(qa)["text_contrast"]["severity"] == "FAIL", qa
        assert float(fig.dpi) == 300.0
    finally:
        plt.close(fig)


def test_non_agg_fallback_skips_draw3_when_dpi_downgraded() -> None:
    fig, ax = plt.subplots(figsize=(4.5, 3.0), dpi=300.0)
    try:
        (line,) = ax.plot([0.1, 0.9], [0.2, 0.8], color="#0072B2", lw=2.0)
        line.set_clip_box(mtransforms.Bbox.from_bounds(0.0, 0.0, 1.0, 1.0))
        ref_line = ax.axvline(0.5, color="#D55E00", lw=2.0)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)

        draw_calls = 0
        orig_draw = fig.canvas.draw

        def _counting_draw(*args, **kwargs):
            nonlocal draw_calls
            draw_calls += 1
            return orig_draw(*args, **kwargs)

        with (
            patch.object(fig.canvas, "copy_from_bbox", None),
            patch.object(fig.canvas, "restore_region", None),
            patch.object(fig.canvas, "draw", side_effect=_counting_draw),
        ):
            qa = _qa.evaluate_figure(fig)

        # Draw #1 + Draw #2 only (Draw #3 skipped because dpi_downgraded=True).
        assert draw_calls == 2, f"Expected 2 draws in downgraded non-Agg fallback, got {draw_calls}"
        assert _checks_by_id(qa)["empty_data_panel"]["severity"] == "FAIL", qa
        assert ref_line.get_visible() is True
    finally:
        plt.close(fig)


def test_png_export_with_metadata_dpi_single_pass_no_image_open_and_no_mutation(tmp_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.0, 2.5), dpi=100.0)
    try:
        x = np.linspace(0.0, 1.0, 50)
        ax.plot(x, np.sin(4.0 * x), color="#0072B2", lw=1.8)
        ax.set_title("PNG Single-Pass Test")

        # Reference output via legacy Pillow re-save for pixel/DPI parity comparison.
        ref_png = tmp_path / "ref.png"
        fig.savefig(ref_png, dpi=200)
        with Image.open(ref_png) as im_ref:
            im_ref.save(ref_png, dpi=(150.0, 150.0))
        with Image.open(ref_png) as im_ref:
            ref_pixels = np.asarray(im_ref).copy()
            ref_dpi = im_ref.info.get("dpi")

        caller_pil_kw = {"compress_level": 6}
        caller_savefig_kw = {"pil_kwargs": caller_pil_kw}

        with patch("PIL.Image.open", side_effect=AssertionError("Image.open must not be called for PNG export")):
            res = _export.export_figure(
                fig,
                tmp_path / "out",
                formats=["png"],
                dpi=200,
                savefig_kwargs=caller_savefig_kw,
                png_metadata_dpi=(150.0, 150.0),
            )

        # Caller dicts must remain untouched.
        assert caller_pil_kw == {"compress_level": 6}
        assert caller_savefig_kw == {"pil_kwargs": {"compress_level": 6}}

        out_png = res["outputs"]["png"]
        assert out_png.is_file()
        with Image.open(out_png) as im_out:
            assert np.array_equal(np.asarray(im_out), ref_pixels)
            assert im_out.info.get("dpi") == ref_dpi
    finally:
        plt.close(fig)


@pytest.mark.parametrize("bbox_inches", [None, "tight"])
def test_tiff_export_uses_uncompressed_intermediate_tiff_and_preserves_output(
    tmp_path: Path, bbox_inches: str | None
) -> None:
    fig, ax = plt.subplots(figsize=(4.0, 2.5), dpi=100.0)
    try:
        x = np.linspace(0.0, 1.0, 50)
        ax.plot(x, np.cos(4.0 * x), color="#D55E00", lw=1.8)
        ax.set_title("TIFF Raw Intermediate Test")

        ref_kw = {"bbox_inches": bbox_inches} if bbox_inches is not None else {}
        ref_buf = io.BytesIO()
        fig.savefig(ref_buf, format="png", dpi=200, **ref_kw)
        ref_buf.seek(0)
        ref_tiff = tmp_path / "ref.tiff"
        with Image.open(ref_buf) as im_ref:
            im_ref.convert("RGB").save(ref_tiff, format="TIFF", compression="tiff_lzw", dpi=(200.0, 200.0))
        with Image.open(ref_tiff) as im_ref:
            ref_pixels = np.asarray(im_ref).copy()
            ref_dpi = im_ref.info.get("dpi")

        seen_calls: list[dict] = []
        orig_savefig = fig.savefig

        def _spy_savefig(*args, **kwargs):
            seen_calls.append(dict(kwargs))
            return orig_savefig(*args, **kwargs)

        caller_pil_kw = {}
        caller_savefig_kw = {"pil_kwargs": caller_pil_kw, **ref_kw}
        with patch.object(fig, "savefig", side_effect=_spy_savefig):
            res = _export.export_figure(
                fig,
                tmp_path / "out",
                formats=["tiff"],
                dpi=200,
                savefig_kwargs=caller_savefig_kw,
            )

        assert len(seen_calls) == 1
        assert seen_calls[0].get("format") == "tiff"
        assert seen_calls[0].get("pil_kwargs", {}).get("compression") == "raw"
        assert caller_pil_kw == {}

        out_tiff = res["outputs"]["tiff"]
        assert out_tiff.is_file()
        with Image.open(out_tiff) as im_out:
            assert im_out.mode == "RGB"
            assert im_out.info.get("compression") == "tiff_lzw"
            assert im_out.info.get("dpi") == ref_dpi
            assert np.array_equal(np.asarray(im_out), ref_pixels)
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    ("mode", "free_aspect", "tight_export"),
    [
        ("house", False, False),
        ("fidelity", False, False),
        ("ppt", True, True),
    ],
)
def test_evaluate_exported_artifacts_matches_evaluate_figure_with_zero_draws(
    tmp_path: Path,
    mode: str,
    free_aspect: bool,
    tight_export: bool,
) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 3.0), dpi=120.0)
    try:
        x = np.linspace(0.0, 1.0, 60)
        ax.plot(x, np.sin(5.0 * x), color="#0072B2", lw=1.6)
        ax.set_title("Split Artifact QA")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        fig.tight_layout()

        spec = {"tight_export": tight_export}
        savefig_kw = {"bbox_inches": "tight"} if tight_export else {}
        exported = _export.export_figure(
            fig,
            tmp_path / "fig",
            formats=["png", "svg", "pdf", "eps", "tiff"],
            dpi=120,
            savefig_kwargs=savefig_kw,
        )["outputs"]

        pre_qa = _qa.evaluate_figure(fig, spec=spec, mode=mode, free_aspect=free_aspect)
        pre_qa["repairs_applied"] = [{"round": 1, "actions": ["sample"]}]
        pre_qa_snapshot = dict(pre_qa)
        pre_checks_snapshot = list(pre_qa["checks"])

        full_qa = _qa.evaluate_figure(
            fig,
            spec=spec,
            mode=mode,
            free_aspect=free_aspect,
            dpi=120,
            png_path=exported["png"],
            svg_path=exported["svg"],
            pdf_path=exported["pdf"],
            eps_path=exported["eps"],
            tiff_path=exported["tiff"],
        )

        with patch.object(fig.canvas, "draw", side_effect=AssertionError("Must not call fig.canvas.draw()")):
            standalone = _qa.evaluate_exported_artifacts(
                fig,
                spec=spec,
                mode=mode,
                free_aspect=free_aspect,
                dpi=120,
                png_path=exported["png"],
                svg_path=exported["svg"],
                pdf_path=exported["pdf"],
                eps_path=exported["eps"],
                tiff_path=exported["tiff"],
            )
            merged = _qa.evaluate_exported_artifacts(
                fig,
                spec=spec,
                mode=mode,
                free_aspect=free_aspect,
                dpi=120,
                png_path=exported["png"],
                svg_path=exported["svg"],
                pdf_path=exported["pdf"],
                eps_path=exported["eps"],
                tiff_path=exported["tiff"],
                base_qa=pre_qa,
            )

        # Standalone returns exactly the 5 artifact checks.
        assert [c["check_id"] for c in standalone["checks"]] == [
            "physical_png_size",
            "svg_editable_text",
            "pdf_artifact",
            "eps_artifact",
            "tiff_artifact",
        ]
        assert standalone["fail_count"] == 0

        # Merged QA matches full evaluate_figure identically and preserves extra keys without mutating base_qa.
        assert merged["repairs_applied"] == [{"round": 1, "actions": ["sample"]}]
        merged_no_extra = {k: v for k, v in merged.items() if k != "repairs_applied"}
        assert merged_no_extra == full_qa
        assert pre_qa == pre_qa_snapshot
        assert pre_qa["checks"] == pre_checks_snapshot
    finally:
        plt.close(fig)


def test_evaluate_exported_artifacts_recalculates_fail_and_warn_counts(tmp_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.0, 2.5), dpi=100.0)
    try:
        ax.plot([0, 1], [0, 1], color="#0072B2")
        ax.set_title("Mismatch Test")
        pre_qa_house = _qa.evaluate_figure(fig, mode="house")
        pre_qa_fid = _qa.evaluate_figure(fig, mode="fidelity")

        # Write a PNG at 50 DPI while telling QA to expect 100 DPI -> physical_png_size mismatch
        # (FAIL in house mode, WARN in fidelity mode).
        wrong_png = tmp_path / "wrong.png"
        fig.savefig(wrong_png, dpi=50)

        with patch.object(fig.canvas, "draw", side_effect=AssertionError("Must not call fig.canvas.draw()")):
            merged_house = _qa.evaluate_exported_artifacts(fig, png_path=wrong_png, dpi=100, base_qa=pre_qa_house)
            merged_fid = _qa.evaluate_exported_artifacts(fig, png_path=wrong_png, dpi=100, base_qa=pre_qa_fid)

        assert _checks_by_id(merged_house)["physical_png_size"]["severity"] == "FAIL"
        assert merged_house["fail_count"] == pre_qa_house["fail_count"] + 1
        assert merged_house["overall"] == "FAIL"

        assert _checks_by_id(merged_fid)["physical_png_size"]["severity"] == "WARN"
        assert merged_fid["fail_count"] == pre_qa_fid["fail_count"]
        assert merged_fid["warn_count"] == pre_qa_fid["warn_count"] + 1
        assert merged_fid["overall"] == "WARN"
    finally:
        plt.close(fig)
