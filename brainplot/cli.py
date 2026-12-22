"""Minimal 4-command CLI for ``brainplot`` (``version``, ``check-env``, ``list-types``, ``inspect``)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import BrainPlotError, __version__
from ._tokens import SELECTABLE_STYLE_PRESETS, VISUAL_TONES

_DOMAIN_KINDS: dict[str, tuple[str, ...]] = {
    "erp": ("waveform", "image", "topo_grid", "joint", "combo"),
    "topo": ("single", "row", "psd", "uncertainty", "template"),
    "tfr": ("power", "itc", "psd"),
    "microstate": ("gfp", "butterfly", "sequence", "ribbon", "raster", "share", "occupancy", "transitions"),
    "decoding": ("timecourse", "generalization"),
    "stats": (
        "paired",
        "scatter",
        "curve",
        "heatmap",
        "forest",
        "cluster",
        "cluster_topomap",
        "conn",
        "matrix",
        "circle",
        "distribution",
        "ecdf",
        "hist",
        "qq",
    ),
    "source": ("envelope", "traces", "neuro_map", "slice", "ortho", "glass_brain", "3d", "cortical"),
    "ica": ("components", "properties"),
    "behavior": ("raincloud", "box", "violin", "bar", "distribution", "ecdf", "hist", "qq", "grammar"),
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


def _run_inspect(target: Path) -> int:
    try:
        from . import inspect as bp_inspect

        report = bp_inspect(target)
    except (ModuleNotFoundError, FileNotFoundError, OSError, ValueError, BrainPlotError) as exc:
        return _handle_cli_error(exc)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _run_list_types() -> int:
    print(f"brainplot {__version__} — Single-Track Domain API")
    print("Style presets:", ", ".join(SELECTABLE_STYLE_PRESETS))
    print("Visual tones:", ", ".join(sorted(VISUAL_TONES)))
    print("Domains & kinds:")
    for domain, kinds in _DOMAIN_KINDS.items():
        print(f"  bp.{domain}.plot(..., kind=...): {', '.join(kinds)}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brainplot",
        description="Minimal CLI for brainplot (version, check-env, list-types, inspect).",
    )
    parser.add_argument("--version", action="version", version=f"brainplot {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<subcommand>")

    sub.add_parser("version", help="Print installed brainplot version.")
    sub.add_parser("check-env", help="Verify Python packages, optional extras, and bundled fonts.")
    sub.add_parser("list-types", help="List supported style presets, domains, and plot kinds.")

    p_inspect = sub.add_parser(
        "inspect", help="Inspect a data file or directory (MNE, BIDS-EEG, EEGLAB, Cartool, FieldTrip, BESA, tabular)."
    )
    p_inspect.add_argument("path", help="Path to data file or directory.")
    return parser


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
    if cmd == "list-types":
        return _run_list_types()
    if cmd == "inspect":
        return _run_inspect(Path(args.path))
    print(f"ERROR: unknown subcommand {cmd!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
