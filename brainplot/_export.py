"""Unified render-time figure export helper for brain-plot.

Supports PNG, SVG, PDF, EPS (with transparency detection and warning), and lossless LZW TIFF
using Matplotlib and Pillow without external binaries.
"""

from __future__ import annotations

import io
from collections.abc import Iterable
from pathlib import Path

SUPPORTED_FORMATS: tuple[str, ...] = ("png", "svg", "pdf", "eps", "tiff")


def validate_formats(formats: Iterable[str] | None) -> list[str]:
    """Validate and normalize a sequence of output format names."""
    if formats is None:
        return ["png", "svg"]
    if isinstance(formats, str) or not isinstance(formats, (list, tuple, set)):
        raise ValueError(f"formats must be a list of format names from {list(SUPPORTED_FORMATS)}")
    out: list[str] = []
    for raw in formats:
        if not isinstance(raw, str):
            raise ValueError(f"format entry must be a string, got {type(raw).__name__}")
        fmt = raw.strip().lower()
        if fmt == "tif":
            fmt = "tiff"
        if fmt == "pptx":
            raise ValueError(
                "Unsupported export format 'pptx': brainplot does not write PowerPoint files directly. "
                "Save an SVG instead (e.g. d.save('figure.svg')) and insert it in PowerPoint, where "
                "'Convert to Shape' makes it editable. Use bp.ppt.ppt_context(size=...) for slide sizes "
                "(and bp.ppt_context(dark=...) for light/dark slide styling)."
            )
        if fmt not in SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported export format {raw!r}; supported formats: {', '.join(SUPPORTED_FORMATS)}")
        if fmt not in out:
            out.append(fmt)
    if not out:
        raise ValueError(f"formats cannot be empty; supported formats: {', '.join(SUPPORTED_FORMATS)}")
    return out


def resolve_formats(
    spec: dict | Iterable[str] | None = None, preset_cfg: dict | None = None, *, style: str | None = None
) -> list[str]:
    """Resolve output formats from spec['formats'] (or a format list), falling back to preset defaults or ['png', 'svg']."""
    if isinstance(spec, dict):
        if spec.get("formats") is not None:
            return validate_formats(spec["formats"])
        if style is None:
            style = spec.get("style") or spec.get("preset")
    elif spec is not None:
        return validate_formats(spec)
    if preset_cfg is None and style:
        try:
            from brainplot._tokens import TOKEN_PRESETS, resolve_preset_name

            tok = TOKEN_PRESETS.get(resolve_preset_name(style) if isinstance(style, str) else style)
            if tok is not None:
                preset_cfg = tok.to_preset_dict()
        except Exception:
            preset_cfg = None
    if preset_cfg is not None and preset_cfg.get("default_formats"):
        return validate_formats(preset_cfg["default_formats"])
    return ["png", "svg"]


def _figure_has_transparency(fig) -> bool:
    """Return True if any visible artist on the figure uses alpha < 1.0."""
    for artist in fig.findobj():
        try:
            if not artist.get_visible():
                continue
            alpha = artist.get_alpha()
            if alpha is not None and float(alpha) < 1.0:
                return True
        except Exception:
            continue
    return False


def export_figure(
    fig,
    stem: Path | str,
    *,
    formats: Iterable[str] | None = None,
    style: str | None = None,
    preset: str | None = None,
    dpi: int = 600,
    savefig_kwargs: dict | None = None,
    png_metadata_dpi: tuple[float, float] | None = None,
) -> dict:
    """Save a Matplotlib figure to all requested formats and return written paths and warnings.

    Returns
    -------
    dict
        ``{"outputs": {fmt: Path, ...}, "warnings": [str, ...]}``
    """
    fmt_list = resolve_formats(formats, style=style or preset)
    stem_path = Path(stem)
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    extra_kw = dict(savefig_kwargs or {})
    outputs: dict[str, Path] = {}
    warnings: list[str] = []

    import matplotlib as mpl

    from ._svg import named_groups

    vector_rc = {"pdf.fonttype": 42, "ps.fonttype": 42}

    for fmt in fmt_list:
        dest = Path(f"{stem_path}.{fmt}")
        if fmt == "png":
            png_kw = dict(extra_kw)
            if png_metadata_dpi is not None:
                pil_kw = dict(png_kw.get("pil_kwargs") or {})
                pil_kw["dpi"] = png_metadata_dpi
                png_kw["pil_kwargs"] = pil_kw
            fig.savefig(dest, dpi=dpi, **png_kw)
            outputs["png"] = dest
        elif fmt == "svg":
            with named_groups(fig, dest):
                fig.savefig(dest, **extra_kw)
            outputs["svg"] = dest
        elif fmt == "pdf":
            with mpl.rc_context(vector_rc):
                fig.savefig(dest, **extra_kw)
            outputs["pdf"] = dest
        elif fmt == "eps":
            if _figure_has_transparency(fig):
                warnings.append(
                    "EPS does not support native transparency; semi-transparent artists were flattened/opaque in EPS."
                )
            with mpl.rc_context(vector_rc):
                fig.savefig(dest, format="eps", dpi=dpi, **extra_kw)
            outputs["eps"] = dest
        elif fmt == "tiff":
            from PIL import Image

            buf = io.BytesIO()
            tiff_kw = dict(extra_kw)
            pil_kw = dict(tiff_kw.get("pil_kwargs") or {})
            pil_kw["compression"] = "raw"
            tiff_kw["pil_kwargs"] = pil_kw
            fig.savefig(buf, format="tiff", dpi=dpi, **tiff_kw)
            buf.seek(0)
            with Image.open(buf) as im:
                rgb = im.convert("RGB") if im.mode == "RGBA" else im
                tiff_dpi = png_metadata_dpi if png_metadata_dpi is not None else (float(dpi), float(dpi))
                rgb.save(dest, format="TIFF", compression="tiff_lzw", dpi=tiff_dpi)
            outputs["tiff"] = dest

    return {"outputs": outputs, "warnings": warnings}
