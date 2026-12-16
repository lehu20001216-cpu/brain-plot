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
    scripts_dir,
    source,
    stats,
    tfr,
)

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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brainplot",
        description="Unified CLI for publication-ready neuroscience & EEG figures.",
    )
    parser.add_argument("--version", action="version", version=f"brainplot {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<subcommand>")

    sub.add_parser("version", help="Print installed brainplot version.")
    sub.add_parser("check-env", help="Verify Python packages, optional extras, and fonts.")
    sub.add_parser("list-types", help="List supported presets, panel types, and standalone modes.")

    p_inspect = sub.add_parser("inspect", help="Inspect a data file or folder.")
    p_inspect.add_argument("path", help="Path to data file or directory.")

    p_validate = sub.add_parser("validate", help="Validate a Figure Contract v2.0 JSON spec.")
    p_validate.add_argument("spec", help="Path to figure spec JSON.")

    p_erp = sub.add_parser("erp", help="ERP figures (plot, explore, windows, or inspect).")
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
        p_cmd = sub.add_parser(cmd_name, help=f"Run the '{cmd_name}' figure generator from a JSON spec.")
        p_cmd.add_argument("spec", help="Path to JSON spec file.")
    return parser


def _run_brain_plot_script(argv: list[str]) -> int:
    sdir = str(scripts_dir())
    if sdir not in sys.path:
        sys.path.insert(0, sdir)
    import brain_plot

    return int(brain_plot.main(argv))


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
