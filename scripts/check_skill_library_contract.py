#!/usr/bin/env python3
"""Static Skill-Library contract guard for brain-plot.

Verifies three architectural invariants without importing heavy scientific dependencies:
1. One-way dependency (Skill -> Library): ``brainplot/`` never imports or references
   ``SKILL.md`` or ``tests/`` fixtures.
2. Dual-track sync: root ``SKILL.md`` and ``brain-plot/SKILL.md`` are byte-identical,
   and all referenced ``references/*.md`` guides exist under ``brain-plot/references/``.
3. CLI / Worker / SKILL consistency: documented ``brainplot <subcommand>`` entries in
   ``SKILL.md`` match ``brainplot/cli.py`` and ``brainplot/_worker.py``.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
import re
import sys

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent

# Narrow legacy allowlist for pre-existing advisory strings in brainplot/_spec/erp.py
# (outside the disjoint scope of this guard). If removed upstream, this check still passes.
_LEGACY_ADVISORY_ALLOWLIST: frozenset[tuple[str, str]] = frozenset(
    {
        ("brainplot/_spec/erp.py", "SKILL.md Canvas"),
        ("brainplot/_spec/erp.py", "SKILL.md step 5"),
    }
)

_FORBIDDEN_IMPORT_PREFIXES = (
    "brain-plot",
    "brain_plot",
    "tests",
    "test",
    "evals",
)

_FORBIDDEN_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("SKILL.md reference", re.compile(r"\bSKILL\.md\b")),
    ("tests/ fixture reference", re.compile(r"(?:^|[\"'/\s\\])tests[/\\](?:data|baseline_legacy)(?:[/\\]|$|\b)")),
    ("legacy test fixture reference", re.compile(r"brain-plot[/\\]test(?:[/\\]|$|\b)")),
    ("baseline_legacy fixture reference", re.compile(r"\bbaseline_legacy\b")),
    ("evals reference", re.compile(r"brain-plot[/\\]evals(?:[/\\]|$|\b)")),
)

_CLI_CMD_RE = re.compile(r"`brainplot\s+([a-z][a-z0-9_-]*)(?![a-zA-Z0-9_-])")
_REF_DOC_RE = re.compile(r"`(?:brain-plot/)?(references/[a-zA-Z0-9_.-]+\.md)`")


def _is_allowlisted_legacy_line(rel_path: str, line: str) -> bool:
    """Return True only if every SKILL.md mention on ``line`` is an allowlisted legacy advisory."""
    if "SKILL.md" not in line:
        return False
    cleaned = line
    matched_any = False
    for allow_path, phrase in _LEGACY_ADVISORY_ALLOWLIST:
        if rel_path == allow_path and phrase in cleaned:
            cleaned = cleaned.replace(phrase, "")
            matched_any = True
    return matched_any and "SKILL.md" not in cleaned


def check_library_reverse_references(repo_root: Path = DEFAULT_REPO_ROOT) -> list[str]:
    """Inspect all Python files under ``brainplot/`` for forbidden Skill/test references."""
    root = Path(repo_root).resolve()
    pkg_dir = root / "brainplot"
    if not pkg_dir.is_dir():
        return [f"Missing package directory: {pkg_dir}"]

    errors: list[str] = []
    for py_path in sorted(pkg_dir.rglob("*.py")):
        rel = py_path.relative_to(root).as_posix()
        try:
            source = py_path.read_text(encoding="utf-8")
        except OSError as exc:
            errors.append(f"{rel}: failed to read file ({exc})")
            continue

        # 1. AST import inspection
        try:
            tree = ast.parse(source, filename=rel)
        except SyntaxError as exc:
            errors.append(f"{rel}:{exc.lineno}: syntax error during AST parse ({exc.msg})")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in _FORBIDDEN_IMPORT_PREFIXES:
                        errors.append(
                            f"{rel}:{node.lineno}: forbidden import {alias.name!r} (library must not depend on Skill/tests)"
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    if top in _FORBIDDEN_IMPORT_PREFIXES:
                        errors.append(
                            f"{rel}:{node.lineno}: forbidden import from {node.module!r} "
                            "(library must not depend on Skill/tests)"
                        )

        # 2. Line-level text/string/comment inspection
        for lineno, line in enumerate(source.splitlines(), start=1):
            for label, pattern in _FORBIDDEN_TEXT_PATTERNS:
                if pattern.search(line):
                    if label == "SKILL.md reference" and _is_allowlisted_legacy_line(rel, line):
                        continue
                    errors.append(f"{rel}:{lineno}: forbidden {label}: {line.strip()!r}")

    return errors


def check_skill_mirror_and_references(repo_root: Path = DEFAULT_REPO_ROOT) -> list[str]:
    """Verify root ``SKILL.md`` <-> ``brain-plot/SKILL.md`` sync and referenced docs."""
    root = Path(repo_root).resolve()
    root_skill = root / "SKILL.md"
    mirror_skill = root / "brain-plot" / "SKILL.md"
    errors: list[str] = []

    if not root_skill.is_file():
        errors.append(f"Missing root skill file: {root_skill}")
    if not mirror_skill.is_file():
        errors.append(f"Missing mirror skill file: {mirror_skill}")
    if errors:
        return errors

    root_bytes = root_skill.read_bytes()
    mirror_bytes = mirror_skill.read_bytes()
    if root_bytes != mirror_bytes:
        errors.append("Root SKILL.md and brain-plot/SKILL.md are out of sync. Run 'python scripts/sync_skill_docs.py'.")

    text = root_bytes.decode("utf-8")
    for ref_rel in sorted(set(_REF_DOC_RE.findall(text))):
        ref_path = root / "brain-plot" / ref_rel
        if not ref_path.is_file():
            errors.append(f"SKILL.md references missing guide: brain-plot/{ref_rel}")

    return errors


def _extract_dict_string_items(tree: ast.AST, target_name: str) -> dict[str, str]:
    """Extract top-level string-keyed dict literal assigned to ``target_name``."""
    for node in getattr(tree, "body", []):
        value = None
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == target_name for t in node.targets):
                value = node.value
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == target_name:
                value = node.value
        if isinstance(value, ast.Dict):
            out: dict[str, str] = {}
            for k, v in zip(value.keys, value.values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    if isinstance(v, ast.Constant) and isinstance(v.value, str):
                        out[k.value] = v.value
                    else:
                        out[k.value] = ""
            return out
    return {}


def _extract_cli_subcommands(cli_path: Path) -> tuple[set[str], dict[str, str]]:
    """Read ``brainplot/cli.py`` via AST to return ``(all_subcommands, spec_operations)``."""
    tree = ast.parse(cli_path.read_text(encoding="utf-8"), filename=str(cli_path))
    spec_ops = _extract_dict_string_items(tree, "_SPEC_OPERATIONS")
    subcommands = set(spec_ops.keys())

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_parser":
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                subcommands.add(node.args[0].value)

    return subcommands, spec_ops


def _extract_worker_plots(worker_path: Path) -> set[str]:
    """Read ``brainplot/_worker.py`` via AST to return keys of ``_PLOTS``."""
    tree = ast.parse(worker_path.read_text(encoding="utf-8"), filename=str(worker_path))
    return set(_extract_dict_string_items(tree, "_PLOTS").keys())


def check_cli_worker_skill_consistency(repo_root: Path = DEFAULT_REPO_ROOT) -> list[str]:
    """Verify CLI subcommands, worker plot operations, and SKILL.md commands match."""
    root = Path(repo_root).resolve()
    cli_path = root / "brainplot" / "cli.py"
    worker_path = root / "brainplot" / "_worker.py"
    skill_path = root / "SKILL.md"
    errors: list[str] = []

    for required in (cli_path, worker_path, skill_path):
        if not required.is_file():
            errors.append(f"Missing required file for consistency check: {required}")
    if errors:
        return errors

    cli_subcommands, spec_ops = _extract_cli_subcommands(cli_path)
    worker_plots = _extract_worker_plots(worker_path)

    for cmd_name, op_name in sorted(spec_ops.items()):
        if op_name not in worker_plots:
            errors.append(
                f"CLI subcommand {cmd_name!r} maps to worker operation {op_name!r}, "
                "which is missing from brainplot/_worker.py::_PLOTS"
            )

    skill_text = skill_path.read_text(encoding="utf-8")
    documented_cmds = set(_CLI_CMD_RE.findall(skill_text))

    unknown_in_skill = sorted(documented_cmds - cli_subcommands)
    if unknown_in_skill:
        errors.append(
            f"SKILL.md documents unknown CLI subcommand(s) not in brainplot/cli.py: {', '.join(unknown_in_skill)}"
        )

    missing_in_skill = sorted(cli_subcommands - documented_cmds)
    if missing_in_skill:
        errors.append(f"brainplot/cli.py defines subcommand(s) missing from SKILL.md: {', '.join(missing_in_skill)}")

    return errors


def check_contract(repo_root: Path = DEFAULT_REPO_ROOT) -> list[str]:
    """Run all Skill-Library static contract checks and return a list of violations."""
    errors: list[str] = []
    errors.extend(check_library_reverse_references(repo_root))
    errors.extend(check_skill_mirror_and_references(repo_root))
    errors.extend(check_cli_worker_skill_consistency(repo_root))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Static Skill-Library contract guard for brain-plot.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Repository root directory (defaults to parent of scripts/).",
    )
    args = parser.parse_args(argv)

    errors = check_contract(args.repo_root)
    if errors:
        print(f"FAIL: {len(errors)} Skill-Library contract violation(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("OK: Skill-Library static contract passed (0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
