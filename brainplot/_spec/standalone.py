"""Shared standalone plotting runner and CLI helpers for single-figure brain-plot scripts."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from brainplot._qa import evaluate_figure
from brainplot._preset_style import MM, get_preset, rc_params
from brainplot._export import export_figure, resolve_formats


def resolve_path(raw: str | Path | None, base_dir: Path | None = None) -> Path | None:
    """Resolve a path relative to base_dir when not already absolute."""
    if raw is None:
        return None
    p = Path(raw)
    if base_dir is not None and not p.is_absolute():
        p = (Path(base_dir) / p).resolve()
    return p


def run_standalone_plot(
    spec: dict,
    *,
    base_dir: Path | None = None,
    default_width_key: str = "single_col_mm",
    default_height_mm: float = 80.0,
    layout: str | None = "constrained",
    savefig_kwargs: dict | None = None,
    render_fn: Callable,
    provenance_fn: Callable | None = None,
) -> dict:
    """Execute a standalone single-panel plot with unified styling, multi-format export, QA, and _run.json."""
    preset = spec.get("preset") or spec.get("style") or "brain-paper"
    p_cfg = get_preset(preset)
    default_w = p_cfg.get(default_width_key, p_cfg["width_mm"])
    w_mm = float(spec.get("width_mm", default_w))
    h_mm = float(spec.get("height_mm", default_height_mm))
    dpi = int(spec.get("dpi", p_cfg["dpi"]))
    formats = resolve_formats(spec, p_cfg)

    out_stem = resolve_path(spec["out"], base_dir=base_dir)
    assert out_stem is not None
    out_stem.parent.mkdir(parents=True, exist_ok=True)

    with plt.rc_context(rc_params(preset)):
        fig_kw: dict = {"figsize": (w_mm * MM, h_mm * MM), "dpi": dpi}
        if layout is not None:
            fig_kw["layout"] = layout
        fig = plt.figure(**fig_kw)
        gs = fig.add_gridspec(1, 1)
        render_meta = render_fn(fig, gs[0, 0], preset, p_cfg)
        exp = export_figure(fig, out_stem, formats=formats, dpi=dpi, savefig_kwargs=savefig_kwargs)
        outputs = exp["outputs"]
        qa = evaluate_figure(
            fig,
            spec=spec,
            preset_name=preset,
            png_path=outputs.get("png"),
            svg_path=outputs.get("svg"),
            pdf_path=outputs.get("pdf"),
            eps_path=outputs.get("eps"),
            tiff_path=outputs.get("tiff"),
        )
        plt.close(fig)

    prov = (
        provenance_fn(render_meta)
        if provenance_fn is not None
        else (render_meta if isinstance(render_meta, dict) else {})
    )
    if exp["warnings"]:
        prov = dict(prov)
        prov["export_warnings"] = exp["warnings"]

    rec = {
        "outputs": {k: str(v) for k, v in outputs.items()},
        "provenance": prov,
        "qa": qa,
        "spec": spec,
    }
    Path(f"{out_stem}_run.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf8")
    return rec


def run_standalone_cli(
    script_name: str,
    plot_fn: Callable,
    argv: list[str] | None = None,
) -> int:
    """Standard `python <script> plot <spec.json>` CLI entry point with --help and exit code 2 on misuse."""
    args = list(sys.argv[1:] if argv is None else argv)
    usage = f"Usage: python {script_name} plot <spec.json>"
    if args and args[0] in ("-h", "--help"):
        print(usage)
        return 0
    if len(args) < 2 or args[0] != "plot":
        print(usage, file=sys.stderr)
        return 2
    sp = Path(args[1])
    out = plot_fn(json.loads(sp.read_text(encoding="utf8")), base_dir=sp.parent)
    png = out["outputs"].get("png", next(iter(out["outputs"].values()), ""))
    print(f"wrote {png} (QA: {out['qa']['overall']})")
    return 0
