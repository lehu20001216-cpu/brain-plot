"""Unified ``brainplot`` CLI entry point (``brainplot <subcommand> ...``)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import (
    BrainPlotError,
    __version__,
    behavior,
    check_env,
    compose,
    decoding,
    erp,
    inspect as bp_inspect,
    microstate,
    set_style,
    source,
    stats,
    tfr,
)
from ._tokens import STYLE_ALIASES, TOKEN_PRESETS, VISUAL_TONES

_CLI_STYLE_CHOICES = sorted(set(TOKEN_PRESETS) | set(STYLE_ALIASES))

_SPEC_COMMANDS = {
    "plot": compose,
    "compose": compose,
    "tfr": tfr.plot,
    "microstate": microstate.plot,
    "cluster": stats.cluster,
    "source": source.plot,
    "behavior": behavior.plot,
    "erp-image": erp.image,
    "conn": lambda spec, show=True: stats.plot(spec, kind="conn", show=show),
    "distribution": lambda spec, show=True: behavior.plot(spec, kind="distribution", show=show),
    "grammar": lambda spec, show=True: behavior.plot(spec, kind="grammar", show=show),
    "neuro-map": lambda spec, show=True: source.plot(spec, kind="neuro_map", show=show),
    "sequence": lambda spec, show=True: microstate.plot(spec, kind="sequence", show=show),
    "stats": stats.plot,
    "psd": tfr.psd,
    "mvpa": decoding.plot,
}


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

    for cmd_name in (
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
    ):
        p_cmd = sub.add_parser(
            cmd_name,
            parents=[style_parent],
            help=f"Run the '{cmd_name}' figure generator from a JSON spec.",
        )
        p_cmd.add_argument("spec", help="Path to JSON spec file.")
    return parser


_PANEL_LABEL_COMMANDS = {"erp", "plot", "compose", "tfr", "cluster", "topo-uncertainty"}
_POLARITY_COMMANDS = {"erp", "plot", "compose", "cluster", "erp-image"}
_PLOTTING_COMMANDS = {"erp"} | set(_SPEC_COMMANDS)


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
    from ._spec import compose as compose_mod

    return int(compose_mod.main(argv))


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    cmd = args.command
    if not cmd:
        parser.print_help()
        return 2
    has_style_flag = any(
        getattr(args, attr, None) is not None for attr in ("style", "tone", "panel_label_case", "polarity")
    ) or bool(getattr(args, "accessible", False))
    if has_style_flag:
        set_style(
            getattr(args, "style", None) or "brain-paper",
            tone=getattr(args, "tone", None),
            panel_label_case=getattr(args, "panel_label_case", None),
            polarity=getattr(args, "polarity", None),
            accessible=True if getattr(args, "accessible", False) else None,
        )
        _warn_inapplicable_style_flags(cmd, args)
    if cmd == "version":
        print(f"brainplot {__version__}")
        return 0
    if cmd == "check-env":
        try:
            check_env()
            return 0
        except BrainPlotError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
    if cmd == "list-types":
        return _run_brain_plot_script(["list-types"])
    if cmd == "validate":
        return _run_brain_plot_script(["validate", args.spec])
    if cmd == "inspect":
        return _run_brain_plot_script(["inspect", args.path])
    if cmd == "erp":
        raw = args.args
        try:
            if len(raw) == 1:
                erp.plot(Path(raw[0]), show=False)
            elif len(raw) == 2 and raw[0] in ("plot", "explore", "windows", "inspect"):
                subcmd, target = raw[0], Path(raw[1])
                if subcmd == "plot":
                    erp.plot(target, show=False)
                elif subcmd == "explore":
                    erp.explore(target, show=False)
                elif subcmd == "windows":
                    erp.find_windows(target)
                elif subcmd == "inspect":
                    import json

                    print(json.dumps(bp_inspect(target), indent=2, ensure_ascii=False))
            else:
                print("ERROR: usage: brainplot erp [plot|explore|windows|inspect] <path>", file=sys.stderr)
                return 2
            return 0
        except BrainPlotError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    fn = _SPEC_COMMANDS.get(cmd)
    if fn is None:
        print(f"ERROR: unknown subcommand {cmd!r}", file=sys.stderr)
        return 2
    try:
        fn(Path(args.spec), show=False)
        return 0
    except BrainPlotError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
