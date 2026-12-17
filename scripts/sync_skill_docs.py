#!/usr/bin/env python3
"""Synchronize root ``SKILL.md`` and its mirror ``brain-plot/SKILL.md``.

Usage:
    python scripts/sync_skill_docs.py           # Sync root SKILL.md -> brain-plot/SKILL.md
    python scripts/sync_skill_docs.py --reverse # Sync brain-plot/SKILL.md -> SKILL.md
    python scripts/sync_skill_docs.py --check   # Verify both files are byte-identical (CI mode)
"""

from __future__ import annotations

import argparse
import difflib
from pathlib import Path
import sys

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent


def skill_paths(repo_root: Path = DEFAULT_REPO_ROOT) -> tuple[Path, Path]:
    """Return ``(root_skill, mirror_skill)`` paths for ``repo_root``."""
    root = Path(repo_root).resolve()
    return root / "SKILL.md", root / "brain-plot" / "SKILL.md"


def check_skill_docs_synced(repo_root: Path = DEFAULT_REPO_ROOT) -> tuple[bool, str]:
    """Check whether root ``SKILL.md`` and ``brain-plot/SKILL.md`` are byte-identical."""
    root_skill, mirror_skill = skill_paths(repo_root)
    missing = [str(p) for p in (root_skill, mirror_skill) if not p.is_file()]
    if missing:
        return False, f"Missing SKILL.md file(s): {', '.join(missing)}"

    root_bytes = root_skill.read_bytes()
    mirror_bytes = mirror_skill.read_bytes()
    if root_bytes == mirror_bytes:
        return True, "OK: SKILL.md and brain-plot/SKILL.md are byte-identical."

    diff = "".join(
        difflib.unified_diff(
            root_bytes.decode("utf-8", errors="replace").splitlines(keepends=True),
            mirror_bytes.decode("utf-8", errors="replace").splitlines(keepends=True),
            fromfile="SKILL.md",
            tofile="brain-plot/SKILL.md",
            n=2,
        )
    )
    msg = (
        "DRIFT: SKILL.md and brain-plot/SKILL.md differ. "
        "Run 'python scripts/sync_skill_docs.py' to synchronize.\n" + diff
    )
    return False, msg


def sync_skill_docs(repo_root: Path = DEFAULT_REPO_ROOT, *, reverse: bool = False) -> Path:
    """Copy the canonical SKILL.md to its mirror and return the written path."""
    root_skill, mirror_skill = skill_paths(repo_root)
    src, dst = (mirror_skill, root_skill) if reverse else (root_skill, mirror_skill)
    if not src.is_file():
        raise FileNotFoundError(f"Source skill document does not exist: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    data = src.read_bytes()
    dst.write_bytes(data)
    return dst


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Synchronize root SKILL.md with its brain-plot/SKILL.md mirror.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify root SKILL.md and brain-plot/SKILL.md are byte-identical without modifying files.",
    )
    parser.add_argument(
        "--reverse",
        action="store_true",
        help="Sync from brain-plot/SKILL.md back to root SKILL.md instead of root -> mirror.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Repository root directory (defaults to parent of scripts/).",
    )
    args = parser.parse_args(argv)

    if args.check:
        ok, message = check_skill_docs_synced(args.repo_root)
        stream = sys.stdout if ok else sys.stderr
        print(message, file=stream)
        return 0 if ok else 1

    try:
        written = sync_skill_docs(args.repo_root, reverse=args.reverse)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Synced -> {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
