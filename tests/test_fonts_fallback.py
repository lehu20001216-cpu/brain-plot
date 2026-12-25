"""Tests for font fallback (CJK / non-Latin) and missing-glyph hard-gate QA."""

from __future__ import annotations

import io
from pathlib import Path

import mne
import numpy as np
import pytest
from PIL import Image

import brainplot as bp
from brainplot._render import _axes
from brainplot._tokens import CJK_FALLBACK_FONTS, FONT_ORDER


def _make_evoked(seed: int = 0, shift: float = 0.0) -> mne.EvokedArray:
    rng = np.random.default_rng(seed)
    ch_names = ["Fz", "Cz", "Pz", "PO8", "O1", "O2"]
    info = mne.create_info(ch_names, sfreq=100.0, ch_types="eeg")
    info.set_montage("easycap-M1", on_missing="ignore")
    times = np.arange(-0.1, 0.5, 0.01)
    peak = np.exp(-0.5 * ((times - 0.3) / 0.05) ** 2) * (5e-6 + shift * 1e-6)
    data = np.vstack([peak + rng.normal(0, 0.2e-6, times.size) for _ in ch_names])
    return mne.EvokedArray(data, info, tmin=-0.1)


def _render_rgba(fig) -> np.ndarray:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGBA"))


def test_house_families_order_and_fallback_selection(monkeypatch):
    _axes._families.cache_clear()
    fams = _axes.house_families()
    assert fams, "house_families() must return at least one font family"
    assert fams[0] in FONT_ORDER

    # Host-independent check: simulate a machine with only Arimo + Noto Sans CJK SC.
    allowed = {"Arimo", "Noto Sans CJK SC"}

    def fake_findfont(fp, fallback_to_default=True):
        fam = fp.get_family()[0]
        if fam in allowed:
            return f"/fake/{fam}.ttf"
        raise ValueError(f"missing {fam}")

    monkeypatch.setattr(_axes, "findfont", fake_findfont)
    _axes._families.cache_clear()
    try:
        resolved = _axes.house_families()
        assert resolved == ("Arimo", "Noto Sans CJK SC")
    finally:
        _axes._families.cache_clear()


def test_latin_pixels_unchanged_with_cjk_fallback(monkeypatch):
    ev_a = _make_evoked(1, shift=0.0)
    ev_b = _make_evoked(2, shift=1.5)

    _axes._families.cache_clear()
    d_with_fallback = bp.erp.waveform(
        {"Met": [ev_a, ev_b], "Lit": [ev_b, ev_a]},
        picks="PO8",
        title="Metaphor",
        xlabel="Time (ms)",
        ylabel="Amplitude (µV)",
    )
    img_with = _render_rgba(d_with_fallback.fig)
    d_with_fallback.close()

    latin_only = tuple(f for f in _axes.house_families() if f in FONT_ORDER)
    monkeypatch.setattr(_axes, "house_families", lambda: latin_only)
    d_latin_only = bp.erp.waveform(
        {"Met": [ev_a, ev_b], "Lit": [ev_b, ev_a]},
        picks="PO8",
        title="Metaphor",
        xlabel="Time (ms)",
        ylabel="Amplitude (µV)",
    )
    img_only = _render_rgba(d_latin_only.fig)
    d_latin_only.close()

    assert img_with.shape == img_only.shape
    assert np.array_equal(img_with, img_only), "Latin text rendering must not change by a single pixel"


def test_missing_glyph_qa_stops_and_names_character(monkeypatch, tmp_path: Path):
    ev_a = _make_evoked(1)
    ev_b = _make_evoked(2, shift=1.0)

    # Host-independent: restrict font chain to Latin-only so Chinese characters have no glyph.
    latin_only = tuple(f for f in _axes.house_families() if f in FONT_ORDER) or ("DejaVu Sans",)
    monkeypatch.setattr(_axes, "house_families", lambda: latin_only)

    d = bp.erp.waveform({"Met": [ev_a], "Lit": [ev_b]}, picks="PO8", title="隐喻")
    try:
        report = d.qa()
        assert report["overall"] == "FAIL"
        glyph_checks = [c for c in report["checks"] if c["check_id"] == "missing_glyph"]
        assert len(glyph_checks) == 1
        chk = glyph_checks[0]
        assert chk["severity"] == "FAIL"
        assert "隐" in chk["observed"] and "喻" in chk["observed"]

        out = tmp_path / "blocked.png"
        with pytest.raises(ValueError, match="隐"):
            d.save(out)
        assert not out.exists()
    finally:
        d.close()


def test_unassigned_character_fails_qa_even_with_cjk_fonts():
    ev = _make_evoked(3)
    d = bp.erp.waveform(ev, picks="PO8", title="Glyph \ue001 test")
    try:
        report = d.qa()
        glyph_checks = [c for c in report["checks"] if c["check_id"] == "missing_glyph"]
        assert glyph_checks and glyph_checks[0]["severity"] == "FAIL"
        assert "U+E001" in glyph_checks[0]["observed"]
    finally:
        d.close()


def test_chinese_figure_passes_qa_and_exports_png_pdf_svg(tmp_path: Path):
    fams = _axes.house_families()
    has_cjk = any(f in CJK_FALLBACK_FONTS for f in fams)
    if not has_cjk:
        pytest.skip("No CJK fallback font installed on this host")

    ev_a = _make_evoked(1, shift=0.0)
    ev_b = _make_evoked(2, shift=2.0)
    d = bp.erp.waveform(
        {"隐喻": [ev_a, _make_evoked(3, 0.2)], "字面": [ev_b, _make_evoked(4, 1.8)]},
        picks="PO8",
        title="隐喻效应",
        xlabel="时间 (ms)",
        ylabel="振幅 (µV)",
    )
    try:
        report = d.qa()
        glyph_checks = [c for c in report["checks"] if c["check_id"] == "missing_glyph"]
        assert glyph_checks and glyph_checks[0]["severity"] == "PASS"
        assert report["fail_count"] == 0

        outs = d.save(tmp_path / "chinese_erp", formats=("png", "pdf", "svg"), dpi=150)
        for fmt in ("png", "pdf", "svg"):
            assert outs[fmt].exists() and outs[fmt].stat().st_size > 0
        svg_text = outs["svg"].read_text(encoding="utf-8")
        assert "隐喻效应" in svg_text
        assert "字面" in svg_text
        assert "时间" in svg_text
    finally:
        d.close()

    # Also check topomap title with Chinese text.
    dt = bp.topo.topomap(ev_a, times=0.3, title="隐喻地形图")
    try:
        rep_t = dt.qa()
        glyph_t = [c for c in rep_t["checks"] if c["check_id"] == "missing_glyph"]
        assert glyph_t and glyph_t[0]["severity"] == "PASS"
    finally:
        dt.close()
