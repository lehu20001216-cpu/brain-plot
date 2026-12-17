"""Private subprocess entry point; all legacy plotting globals live here."""

import importlib
import io
import json
import os
import sys
import types
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any


_PLOTS = {
    "erp": ("brainplot._spec.erp", "plot", "erp"),
    "erp_explore": ("brainplot._spec.erp", "explore", "erp"),
    "microstate": ("brainplot._spec.microstate", "plot", "microstate"),
    "tfr": ("brainplot._spec.tfr", "plot", "erp"),
    "cluster": ("brainplot._spec.cluster", "plot", "erp"),
    "source": ("brainplot._spec.source", "plot", "erp"),
    "behavior": ("brainplot._spec.behavior", "plot_behavior", None),
    "erp_image": ("brainplot._spec.erp_image", "plot_erp_image", None),
    "conn": ("brainplot._spec.conn", "plot_conn", None),
    "distribution": ("brainplot._spec.distribution", "plot_distribution", None),
    "grammar": ("brainplot._spec.grammar", "plot_grammar", None),
    "neuro_map": ("brainplot._spec.neuro_map", "plot_neuro_map", None),
    "sequence": ("brainplot._spec.sequence", None, None),
    "stats": ("brainplot._spec.stats", "plot_stats", None),
    "psd": ("brainplot._spec.psd", "plot_psd_spec", None),
    "mvpa": ("brainplot._spec.mvpa", "plot_mvpa_spec", None),
    "compose": ("brainplot._spec.compose", "compose_figure", None),
}

_MNE_STYLE_OPS = {"erp", "erp_explore", "microstate", "tfr", "cluster", "source"}
_PALETTE_OPS = {"compose", "behavior", "grammar", "stats"}
_STRICT_SPEC_OPS = {"distribution", "erp", "erp_explore", "microstate", "cluster", "tfr", "source"}
_CMAP_OPS = {"erp", "microstate", "tfr", "erp_image", "conn", "grammar", "mvpa", "behavior"}
_BASE_DIR_OPS = {
    "compose",
    "behavior",
    "erp_image",
    "conn",
    "distribution",
    "grammar",
    "neuro_map",
    "stats",
    "psd",
    "mvpa",
}


def _apply_style_context(name, spec, style_ctx):
    """Apply forwarded brainplot.set_style() defaults when the spec omits explicit style/preset."""
    if not isinstance(spec, dict) or not isinstance(style_ctx, dict):
        return spec
    spec = dict(spec)
    ctx_style = style_ctx.get("style")
    ctx_palette = style_ctx.get("palette")
    ctx_tone = style_ctx.get("tone")
    ctx_polarity = style_ctx.get("polarity")
    ctx_panel_case = style_ctx.get("panel_label_case")
    ctx_cmap = style_ctx.get("cmap")
    ctx_accessible = style_ctx.get("accessible")
    ctx_hatch = style_ctx.get("hatch")
    ctx_topomap_sensors = style_ctx.get("topomap_sensors")
    if ctx_style:
        if name in _MNE_STYLE_OPS:
            if "style" not in spec:
                spec["style"] = ctx_style
        else:
            if "preset" not in spec and "style" not in spec:
                spec["preset"] = ctx_style
    if isinstance(ctx_palette, str) and ctx_palette and name in _PALETTE_OPS and "palette" not in spec:
        spec["palette"] = ctx_palette
    if ctx_tone and name not in _STRICT_SPEC_OPS and "tone" not in spec:
        spec["tone"] = ctx_tone
    if ctx_polarity and name in {"erp", "erp_explore", "cluster", "erp_image", "compose"} and "polarity" not in spec:
        spec["polarity"] = ctx_polarity
    if ctx_panel_case and name == "compose" and "panel_label_case" not in spec:
        spec["panel_label_case"] = ctx_panel_case
    if ctx_cmap and name in _CMAP_OPS and "cmap" not in spec:
        if name != "tfr" or spec.get("measure", "power") == "power" or ctx_cmap != "RdBu_r":
            spec["cmap"] = ctx_cmap
    if ctx_accessible and name not in _STRICT_SPEC_OPS and "accessible" not in spec:
        spec["accessible"] = True
    if ctx_topomap_sensors and name in {"erp", "erp_explore", "tfr"} and "sensors" not in spec:
        spec["sensors"] = ctx_topomap_sensors
    if name in {"sequence", "microstate"} and "hatch" not in spec:
        if ctx_hatch is not None:
            spec["hatch"] = bool(ctx_hatch)
        elif ctx_accessible:
            spec["hatch"] = True
    return spec


def _run_sequence(mod, spec, base_dir):
    import matplotlib.pyplot as plt

    raw_data = spec.get("data") or spec.get("csv")
    if not raw_data:
        raise ValueError("sequence spec requires 'data' (or 'csv') path")
    data_path = Path(raw_data)
    if not data_path.is_absolute():
        data_path = (base_dir / data_path).resolve()
    kind = spec.get("kind", "transitions")
    preset = spec.get("preset") or spec.get("style") or "brain-paper"
    out_raw = spec.get("out_dir") or spec.get("out") or "brain_plot_sequence"
    out_dir = Path(out_raw)
    if not out_dir.is_absolute():
        out_dir = (base_dir / out_dir).resolve()
    dataset = mod.load(data_path, spec.get("state_order"))
    fig, meta = mod.render(
        dataset,
        kind,
        preset=preset,
        title=spec.get("title"),
        note=spec.get("note"),
        window_ms=spec.get("window_ms"),
        max_gap_ms=spec.get("max_gap_ms", 0.0),
        bin_ms=spec.get("bin_ms", 100.0),
        accessible=bool(spec.get("accessible", False)),
        hatch=spec.get("hatch"),
    )
    try:
        mod.export(fig, meta, out_dir, dpi=spec.get("dpi"))
    finally:
        plt.close(fig)


def _load(spec, reader=None):
    if isinstance(spec, dict):
        return spec, Path.cwd()
    path = Path(spec)
    # Check the object root before invoking old readers, which expect a mapping.
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"spec must contain a JSON object: {path}")
    return (reader(path) if reader else value), path.parent


def _reader(name):
    if name == "microstate":
        return importlib.import_module("brainplot._spec.microstate").read_microstate_spec
    if name == "erp":
        return importlib.import_module("brainplot._spec.erp").read_spec
    return None


def _format_single_qa_failure(qa: Any) -> str | None:
    if not isinstance(qa, dict):
        return None
    overall = str(qa.get("overall", "")).upper()
    fail_count = int(qa.get("fail_count", 0) or 0)
    if overall != "FAIL" and fail_count <= 0:
        return None
    failed = [
        f"{c.get('check_id', 'unknown')}: {c.get('observed', 'failed')}"
        for c in qa.get("checks", [])
        if isinstance(c, dict) and str(c.get("severity", "")).upper() == "FAIL"
    ]
    return "; ".join(failed) if failed else f"fail_count={fail_count}"


def _extract_qa_failure(ret: Any, written: list[Path]) -> str | None:
    """Return a concise failure summary if any figure QA report indicates FAIL, else None."""
    ret_qa = ret.get("qa") if isinstance(ret, dict) and isinstance(ret.get("qa"), dict) else None
    if ret_qa is not None:
        detail = _format_single_qa_failure(ret_qa)
        if detail is not None:
            return f"QA FAIL: {detail}"

    failures: list[str] = []
    seen_run_jsons: set[Path] = set()
    for png_path in written:
        run_json = png_path.with_name(f"{png_path.stem}_run.json")
        if run_json in seen_run_jsons or not run_json.is_file():
            continue
        seen_run_jsons.add(run_json)
        try:
            rec = json.loads(run_json.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(rec, dict) and isinstance(rec.get("qa"), dict):
            detail = _format_single_qa_failure(rec["qa"])
            if detail is not None:
                failures.append(f"{png_path.stem}: {detail}" if len(written) > 1 else detail)

    if not failures:
        return None
    return f"QA FAIL: {' | '.join(failures)}"


def _build_worker_style_context(style_ctx: Any):
    from brainplot._style import ppt_context, theme

    if not isinstance(style_ctx, dict) or not style_ctx:
        return theme("brain-paper")
    overrides = style_ctx.get("overrides") if isinstance(style_ctx.get("overrides"), dict) else {}
    common_kw: dict[str, Any] = {
        "palette": style_ctx.get("palette"),
        "tone": style_ctx.get("tone"),
        "panel_label_case": style_ctx.get("panel_label_case"),
        "polarity": style_ctx.get("polarity"),
        "cmap": style_ctx.get("cmap"),
        "accessible": style_ctx.get("accessible"),
        "topomap_sensors": style_ctx.get("topomap_sensors"),
        "mode": style_ctx.get("mode"),
        "facecolor": overrides.get("facecolor"),
        "axes_facecolor": overrides.get("axes_facecolor"),
        "text_color": overrides.get("text_color"),
        "linewidth": overrides.get("linewidth"),
        "grid": overrides.get("grid"),
        "spines": overrides.get("spines"),
    }
    ppt_info = style_ctx.get("ppt")
    if isinstance(ppt_info, dict) and (ppt_info.get("theme") in ("light", "dark") or "dark" in ppt_info):
        is_dark = bool(ppt_info["dark"]) if "dark" in ppt_info else (ppt_info.get("theme") == "dark")
        return ppt_context(
            dark=is_dark,
            transparent=bool(ppt_info.get("transparent", False)),
            style=style_ctx.get("style") or "brain-paper",
            **common_kw,
        )
    return theme(style_ctx.get("style") or "brain-paper", **common_kw)


def _do(request):
    name = request["operation"]
    value = request.get("spec")
    if name == "check_env":
        if importlib.import_module("brainplot._check_env").main():
            raise RuntimeError("environment check failed; see the messages above")
        return None
    if name in {"inspect", "erp_windows"}:
        mod = importlib.import_module("brainplot._spec.erp")
        printed = io.StringIO()
        with redirect_stdout(printed):
            if name == "inspect":
                mod.inspect(value)
            else:
                spec, _ = _load(value, mod.read_spec)
                mod.windows(spec)
        raw = printed.getvalue()
        if name == "inspect":
            return json.loads(raw)
        print(raw, end="")
        return next(
            (json.loads(line[len("WINDOWS_JSON ") :]) for line in raw.splitlines() if line.startswith("WINDOWS_JSON ")),
            [],
        )

    module, function, reader = _PLOTS[name]
    style_ctx = request.get("style_context")
    style_cm = _build_worker_style_context(style_ctx)

    with style_cm:
        spec, base = _load(value, _reader(reader))
        spec = _apply_style_context(name, spec, style_ctx)
        mod = importlib.import_module(module)
        options = dict(request.get("options", {}))
        if name in _BASE_DIR_OPS:
            options["base_dir"] = base
        if name == "compose":
            errors = mod.validate_contract(spec, base_dir=base)
            if errors:
                raise ValueError("invalid spec:\n  " + "\n  ".join(errors))
        if name == "source":
            import mne

            readers = {"src": mne.read_source_spaces, "bem": mne.read_bem_solution, "fwd": mne.read_forward_solution}
            for key, path in request.get("source_files", {}).items():
                options[key] = readers[key](path, verbose="error")
            if isinstance(options.get("fwd"), str):
                options["fwd"] = mne.read_forward_solution(options["fwd"], verbose="error")

        # Record output names only inside this disposable process.
        from matplotlib.figure import Figure

        original = Figure.savefig
        written = []

        def recording_savefig(figure, dest, *args, **kwargs):
            result = original(figure, dest, *args, **kwargs)
            if isinstance(dest, (str, Path)) and str(dest).lower().endswith(".png"):
                written.append(Path(dest).resolve())
            return result

        Figure.savefig = recording_savefig
        ret = None
        try:
            if name == "sequence":
                _run_sequence(mod, spec, base)
            else:
                ret = getattr(mod, function)(spec, **options)
        finally:
            Figure.savefig = original
        if request.get("fail_on_qa"):
            qa_err = _extract_qa_failure(ret, written)
            if qa_err is not None:
                raise RuntimeError(qa_err)
        return list(dict.fromkeys(str(path) for path in written if path.is_file()))


_OPTIONAL_EXTRAS = {
    "pyvista": "source",
    "pymatreader": "eeglab",
    "nilearn": "neuro",
    "nibabel": "neuro",
    "openpyxl": "excel",
}


def format_worker_exception(exc: BaseException) -> str:
    """Format worker exceptions identically for subprocess and in-process execution."""
    if isinstance(exc, SystemExit):
        return str(exc.code).removeprefix("ERROR: ")
    if isinstance(exc, ModuleNotFoundError):
        extra = _OPTIONAL_EXTRAS.get(exc.name)
        hint = f" (install brainplot[{extra}])" if extra else ""
        return f"{exc}{hint}"
    return f"{type(exc).__name__}: {exc}"


def run_in_process(
    operation: str,
    spec: Any = None,
    *,
    style_context: dict[str, Any] | None = None,
    fail_on_qa: bool = False,
    **options: Any,
) -> Any:
    """Execute a declarative spec operation directly in-process with worker-equivalent error handling."""
    from brainplot import BrainPlotError, active_style_context

    if spec is not None and not isinstance(spec, (dict, str, os.PathLike)):
        raise BrainPlotError("spec must be a JSON path or a dict")
    request: dict[str, Any] = {
        "operation": operation,
        "spec": os.fsdecode(spec) if isinstance(spec, os.PathLike) else spec,
        "options": {k: (os.fsdecode(v) if isinstance(v, os.PathLike) else v) for k, v in options.items()},
        "style_context": active_style_context() if style_context is None else style_context,
    }
    if fail_on_qa:
        request["fail_on_qa"] = True
    try:
        return _do(request)
    except BrainPlotError:
        raise
    except (SystemExit, Exception) as exc:
        raise BrainPlotError(format_worker_exception(exc)) from exc


def main():
    response = Path(sys.argv[1])
    package_root = Path(__file__).resolve().parent.parent
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    try:
        result = {"result": _do(json.loads(sys.stdin.read()))}
    except (SystemExit, Exception) as exc:
        result = {"error": format_worker_exception(exc)}
    response.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()


class _CallableWorkerModule(types.ModuleType):
    def __call__(self, operation: str, spec: Any = None, *, fail_on_qa: bool = False, **options: Any) -> Any:
        from brainplot import _run_worker

        return _run_worker(operation, spec, fail_on_qa=fail_on_qa, **options)


if __name__ == "brainplot._worker":
    sys.modules[__name__].__class__ = _CallableWorkerModule
