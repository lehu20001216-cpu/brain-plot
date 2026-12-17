"""Unified ``brainplot`` CLI entry point (``brainplot <subcommand> ...``)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import BrainPlotError, __version__
from ._tokens import STYLE_ALIASES, TOKEN_PRESETS, VISUAL_TONES

_CLI_STYLE_CHOICES = sorted(set(TOKEN_PRESETS) | set(STYLE_ALIASES))

_SPEC_COMMAND_NAMES: tuple[str, ...] = (
    "plot",
    "compose",
    "tfr",
    "microstate",
    "cluster",
    "source",
    "behavior",
    "erp-image",
    "conn",
    "distribution",
    "grammar",
    "neuro-map",
    "sequence",
    "stats",
    "psd",
    "mvpa",
)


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


def _run_inspect(target: Path) -> int:
    import json

    try:
        from . import inspect as bp_inspect

        report = bp_inspect(target)
    except (ModuleNotFoundError, FileNotFoundError, OSError, ValueError, BrainPlotError) as exc:
        return _handle_cli_error(exc)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _run_spec_command(cmd: str, spec_path: Path) -> None:
    if cmd in ("plot", "compose"):
        from . import compose

        compose(spec_path, show=False)
    elif cmd == "tfr":
        from . import tfr

        tfr.plot(spec_path, show=False)
    elif cmd == "microstate":
        from . import microstate

        microstate.plot(spec_path, show=False)
    elif cmd == "cluster":
        from . import stats

        stats.cluster(spec_path, show=False)
    elif cmd == "source":
        from . import source

        source.plot(spec_path, show=False)
    elif cmd == "behavior":
        from . import behavior

        behavior.plot(spec_path, show=False)
    elif cmd == "erp-image":
        from . import erp

        erp.image(spec_path, show=False)
    elif cmd == "conn":
        from . import stats

        stats.plot(spec_path, kind="conn", show=False)
    elif cmd == "distribution":
        from . import behavior

        behavior.plot(spec_path, kind="distribution", show=False)
    elif cmd == "grammar":
        from . import behavior

        behavior.plot(spec_path, kind="grammar", show=False)
    elif cmd == "neuro-map":
        from . import source

        source.plot(spec_path, kind="neuro_map", show=False)
    elif cmd == "sequence":
        from . import microstate

        microstate.plot(spec_path, kind="sequence", show=False)
    elif cmd == "stats":
        from . import stats

        stats.plot(spec_path, show=False)
    elif cmd == "psd":
        from . import tfr

        tfr.psd(spec_path, show=False)
    elif cmd == "mvpa":
        from . import decoding

        decoding.plot(spec_path, show=False)
    else:
        raise ValueError(f"unknown subcommand {cmd!r}")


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
    sub.add_parser("check-env", help="Verify Python packages, optional extras, and fonts.")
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

    for cmd_name in _SPEC_COMMAND_NAMES:
        p_cmd = sub.add_parser(
            cmd_name,
            parents=[style_parent],
            help=f"Run the '{cmd_name}' figure generator from a JSON spec.",
        )
        p_cmd.add_argument("spec", help="Path to JSON spec file.")
    return parser


def _run_brain_plot_script(argv: list[str]) -> int:
    try:
        from ._spec import compose as compose_mod
    except ModuleNotFoundError as exc:
        return _print_missing_dep(exc)

    return int(compose_mod.main(argv))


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
        except (ModuleNotFoundError, ValueError, BrainPlotError) as exc:
            return _handle_cli_error(exc)
    if cmd == "list-types":
        return _run_brain_plot_script(["list-types"])
    if cmd == "validate":
        return _run_brain_plot_script(["validate", args.spec])
    if cmd == "inspect":
        return _run_inspect(Path(args.path))
    if cmd == "erp":
        raw = args.args
        if len(raw) == 2 and raw[0] == "inspect":
            return _run_inspect(Path(raw[1]))
        try:
            from . import erp

            if len(raw) == 1:
                erp.plot(Path(raw[0]), show=False)
            elif len(raw) == 2 and raw[0] in ("plot", "explore", "windows"):
                subcmd, target = raw[0], Path(raw[1])
                if subcmd == "plot":
                    erp.plot(target, show=False)
                elif subcmd == "explore":
                    erp.explore(target, show=False)
                elif subcmd == "windows":
                    erp.find_windows(target)
            else:
                print("ERROR: usage: brainplot erp [plot|explore|windows|inspect] <path>", file=sys.stderr)
                return 2
            return 0
        except (ModuleNotFoundError, FileNotFoundError, OSError, ValueError, BrainPlotError) as exc:
            return _handle_cli_error(exc)

    if cmd not in _SPEC_COMMAND_NAMES:
        print(f"ERROR: unknown subcommand {cmd!r}", file=sys.stderr)
        return 2
    try:
        _run_spec_command(cmd, Path(args.spec))
        return 0
    except (ModuleNotFoundError, FileNotFoundError, OSError, ValueError, BrainPlotError) as exc:
        return _handle_cli_error(exc)


if __name__ == "__main__":
    raise SystemExit(main())
