"""Unified ``brainplot`` CLI entry point (``brainplot <subcommand> ...``)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from . import BrainPlotError, __version__
from ._tokens import STYLE_ALIASES, TOKEN_PRESETS, VISUAL_TONES

_CLI_STYLE_CHOICES = sorted(set(TOKEN_PRESETS) | set(STYLE_ALIASES))

_SPEC_OPERATIONS: dict[str, str] = {
    "plot": "compose",
    "compose": "compose",
    "tfr": "tfr",
    "microstate": "microstate",
    "cluster": "cluster",
    "source": "source",
    "behavior": "behavior",
    "erp-image": "erp_image",
    "conn": "conn",
    "distribution": "distribution",
    "grammar": "grammar",
    "neuro-map": "neuro_map",
    "sequence": "sequence",
    "stats": "stats",
    "psd": "psd",
    "mvpa": "mvpa",
}


def _print_missing_dep(exc: ModuleNotFoundError) -> int:
    pkg = exc.name or str(exc)
    print(
        f"ERROR: Missing required dependency {pkg!r} ({exc}). "
        "Run 'brainplot check-env' to inspect your Python environment.",
        file=sys.stderr,
    )
    return 1


def _handle_cli_error(exc: Exception) -> int:
    if isinstance(exc, ModuleNotFoundError):
        return _print_missing_dep(exc)
    if isinstance(exc, BrainPlotError) and isinstance(exc.__cause__, ModuleNotFoundError):
        return _print_missing_dep(exc.__cause__)
    print(f"ERROR: {exc}", file=sys.stderr)
    return 1


def _run_inspect(target: Path, *, isolated: bool = False) -> int:
    import json

    try:
        if (
            not isolated
            and target.is_dir()
            and any(next(target.rglob(pat), None) is not None for pat in ("*-epo.fif", "*-ave.fif", "*.set"))
        ):
            report = _run_spec_operation("inspect", target, isolated=False)
        else:
            from . import inspect as bp_inspect

            report = bp_inspect(target)
    except (ModuleNotFoundError, FileNotFoundError, OSError, ValueError, BrainPlotError) as exc:
        return _handle_cli_error(exc)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _env_isolated() -> bool:
    return os.environ.get("BRAINPLOT_CLI_ISOLATED", "").strip().lower() in {"1", "true", "yes"}


def _add_style_arguments(parser: argparse.ArgumentParser, *, suppress_default: bool = False) -> None:
    default = argparse.SUPPRESS if suppress_default else None
    parser.add_argument(
        "--style",
        choices=_CLI_STYLE_CHOICES,
        default=default,
        help="Publication style preset (brain-paper/default, seaborn-paper/seaborn, fieldtrip/fieldtrip-classic, ...).",
    )
    parser.add_argument(
        "--tone",
        choices=sorted(VISUAL_TONES),
        default=default,
        help="Visual tone / ink-spine hierarchy: cool (default), warm, or black.",
    )
    parser.add_argument(
        "--panel-label-case",
        choices=("lower", "upper"),
        default=default,
        help="Multi-panel label case: lower (a, b, c; default) or upper (A, B, C).",
    )
    parser.add_argument(
        "--polarity",
        choices=("positive_up", "negative_up"),
        default=default,
        help="ERP y-axis polarity: positive_up (default) or negative_up.",
    )
    parser.add_argument(
        "--accessible",
        action="store_true",
        default=argparse.SUPPRESS if suppress_default else False,
        help="Enable accessibility mode (microstate bar hatching and redundant curve encoding).",
    )
    parser.add_argument(
        "--isolated",
        action="store_true",
        default=argparse.SUPPRESS if suppress_default else False,
        help="Run declarative spec commands in an isolated worker subprocess instead of in-process.",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brainplot",
        description="Unified CLI for publication-ready neuroscience & EEG figures.",
    )
    parser.add_argument("--version", action="version", version=f"brainplot {__version__}")
    _add_style_arguments(parser, suppress_default=False)
    style_parent = argparse.ArgumentParser(add_help=False)
    _add_style_arguments(style_parent, suppress_default=True)
    sub = parser.add_subparsers(dest="command", metavar="<subcommand>")

    sub.add_parser("version", help="Print installed brainplot version.")
    sub.add_parser("check-env", parents=[style_parent], help="Verify Python packages, optional extras, and fonts.")
    sub.add_parser("list-types", help="List supported presets, panel types, and standalone modes.")

    p_inspect = sub.add_parser("inspect", help="Inspect a data file or folder.")
    p_inspect.add_argument("path", help="Path to data file or directory.")

    p_validate = sub.add_parser("validate", help="Validate a Figure Contract v2.0 JSON spec.")
    p_validate.add_argument("spec", help="Path to figure spec JSON.")

    p_erp = sub.add_parser(
        "erp",
        parents=[style_parent],
        help="ERP figures (plot, explore, windows, or inspect).",
    )
    p_erp.add_argument(
        "args",
        nargs="+",
        help="Either '<spec.json>' (runs plot) or '<plot|explore|windows|inspect> <path>'.",
    )

    for cmd_name in _SPEC_OPERATIONS:
        p_cmd = sub.add_parser(
            cmd_name,
            parents=[style_parent],
            help=f"Run the '{cmd_name}' figure generator from a JSON spec.",
        )
        p_cmd.add_argument("spec", help="Path to JSON spec file.")
    return parser


_PANEL_LABEL_COMMANDS = {"erp", "plot", "compose", "tfr", "cluster", "topo-uncertainty"}
_POLARITY_COMMANDS = {"erp", "plot", "compose", "cluster", "erp-image"}
_PLOTTING_COMMANDS = {"erp"} | set(_SPEC_OPERATIONS)


def _warn_inapplicable_style_flags(cmd: str, args: argparse.Namespace) -> None:
    """Emit concise plain-text warnings to stderr for genuinely inapplicable CLI style flags."""
    if cmd not in _PLOTTING_COMMANDS:
        return
    erp_subcmd = None
    if cmd == "erp":
        raw = getattr(args, "args", None) or []
        if bool(raw) and raw[0] in ("plot", "explore", "windows", "inspect"):
            erp_subcmd = raw[0]
        else:
            erp_subcmd = "plot"

    if getattr(args, "panel_label_case", None) is not None:
        applicable = cmd in _PANEL_LABEL_COMMANDS and (cmd != "erp" or erp_subcmd == "plot")
        if not applicable:
            target = f"erp {erp_subcmd}" if cmd == "erp" and erp_subcmd != "plot" else cmd
            print(
                f"WARNING: --panel-label-case applies only to multi-panel figures; ignoring for '{target}'.",
                file=sys.stderr,
            )

    if getattr(args, "polarity", None) is not None:
        applicable = cmd in _POLARITY_COMMANDS and (cmd != "erp" or erp_subcmd in ("plot", "explore"))
        if not applicable:
            target = f"erp {erp_subcmd}" if cmd == "erp" and erp_subcmd != "plot" else cmd
            print(
                f"WARNING: --polarity applies only to ERP waveform figures; ignoring for '{target}'.",
                file=sys.stderr,
            )


def _run_brain_plot_script(argv: list[str]) -> int:
    try:
        from ._spec import compose as compose_mod
    except ModuleNotFoundError as exc:
        return _print_missing_dep(exc)

    return int(compose_mod.main(argv))


def _load_worker_module():
    module_name = "_brainplot_worker_runtime"
    mod = sys.modules.get(module_name)
    if mod is not None:
        return mod
    import importlib.util

    worker_path = Path(__file__).resolve().with_name("_worker.py")
    spec = importlib.util.spec_from_file_location(module_name, worker_path)
    if spec is None or spec.loader is None:
        raise BrainPlotError(f"Unable to load worker module from {worker_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_spec_operation(operation: str, spec: Any = None, *, isolated: bool = False, fail_on_qa: bool = False) -> Any:
    if isolated:
        from . import _worker as run_worker

        return run_worker(operation, spec, fail_on_qa=fail_on_qa)
    if operation not in {"check_env", "inspect"}:
        import importlib

        importlib.import_module("matplotlib")
    return _load_worker_module().run_in_process(operation, spec, fail_on_qa=fail_on_qa)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    cmd = args.command
    if not cmd:
        parser.print_help()
        return 2
    if cmd == "version":
        print(f"brainplot {__version__}")
        return 0
    if cmd == "check-env":
        from ._check_env import main as run_check_env

        return int(run_check_env())
    isolated = bool(getattr(args, "isolated", False)) or _env_isolated()
    has_style_flag = any(
        getattr(args, attr, None) is not None for attr in ("style", "tone", "panel_label_case", "polarity")
    ) or bool(getattr(args, "accessible", False))
    if has_style_flag:
        try:
            from . import set_style

            set_style(
                getattr(args, "style", None) or "brain-paper",
                tone=getattr(args, "tone", None),
                panel_label_case=getattr(args, "panel_label_case", None),
                polarity=getattr(args, "polarity", None),
                accessible=True if getattr(args, "accessible", False) else None,
            )
            _warn_inapplicable_style_flags(cmd, args)
        except (ModuleNotFoundError, ValueError, BrainPlotError) as exc:
            return _handle_cli_error(exc)
    if cmd == "list-types":
        return _run_brain_plot_script(["list-types"])
    if cmd == "validate":
        return _run_brain_plot_script(["validate", args.spec])
    if cmd == "inspect":
        return _run_inspect(Path(args.path), isolated=isolated)
    if cmd == "erp":
        raw = args.args
        if len(raw) == 2 and raw[0] == "inspect":
            return _run_inspect(Path(raw[1]), isolated=isolated)
        try:
            if len(raw) == 1:
                _run_spec_operation("erp", Path(raw[0]), isolated=isolated, fail_on_qa=True)
            elif len(raw) == 2 and raw[0] in ("plot", "explore", "windows"):
                subcmd, target = raw[0], Path(raw[1])
                if subcmd == "plot":
                    _run_spec_operation("erp", target, isolated=isolated, fail_on_qa=True)
                elif subcmd == "explore":
                    _run_spec_operation("erp_explore", target, isolated=isolated, fail_on_qa=True)
                elif subcmd == "windows":
                    _run_spec_operation("erp_windows", target, isolated=isolated)
            else:
                print("ERROR: usage: brainplot erp [plot|explore|windows|inspect] <path>", file=sys.stderr)
                return 2
            return 0
        except (ModuleNotFoundError, FileNotFoundError, OSError, ValueError, BrainPlotError) as exc:
            return _handle_cli_error(exc)

    operation = _SPEC_OPERATIONS.get(cmd)
    if operation is None:
        print(f"ERROR: unknown subcommand {cmd!r}", file=sys.stderr)
        return 2
    try:
        _run_spec_operation(operation, Path(args.spec), isolated=isolated, fail_on_qa=True)
        return 0
    except (ModuleNotFoundError, FileNotFoundError, OSError, ValueError, BrainPlotError) as exc:
        return _handle_cli_error(exc)


if __name__ == "__main__":
    raise SystemExit(main())
