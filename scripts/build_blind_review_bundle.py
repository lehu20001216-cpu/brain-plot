#!/usr/bin/env python3
"""Build a deterministic, non-blocking blind review bundle for a pull request.

Generates three files in the output directory:
  1. ``diff.patch``    - full ``git diff base...head`` without author/committer headers
  2. ``packet.md``     - change summary, safety-net/infrastructure touches, and neutral PR context
  3. ``manifest.json`` - deterministic metadata and SHA-256 checksums

Sanitization applies only to PR prose in ``packet.md`` and non-hunk commit preambles;
source code inside ``diff.patch`` is preserved verbatim. This script never fails on
bot branch prefixes, automated PR footers, or contributor identity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

IDENTIFYING_BRANCH_PREFIXES: tuple[str, ...] = (
    "stitch/",
    "claude/",
    "antigravity/",
    "cloud/",
)

BRANCH_PREFIX_TOKEN_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(p) for p in IDENTIFYING_BRANCH_PREFIXES) + r")[A-Za-z0-9._/-]*",
    re.IGNORECASE,
)

BOT_FOOTER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\*?\s*Automated PR from\s+\[?Stitch Loop\]?(?:\([^)]+\))?\.?\s*\*?", re.IGNORECASE),
    re.compile(
        r"Generated\s+(?:with|by)\s+\[?(?:Claude(?:\s+Code)?|Stitch|Copilot|Codex)\]?(?:\([^)]+\))?\.?",
        re.IGNORECASE,
    ),
    re.compile(r"🤖\s*Generated\s+with\b.*$", re.IGNORECASE),
)

CO_AUTHORED_BY_RE = re.compile(r"^\s*Co-Authored-By\s*:", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
GITHUB_HANDLE_RE = re.compile(
    r"(?:^|(?<=[\s(\[,:;*_\"'>]))@([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)(?![A-Za-z0-9-]|_[A-Za-z0-9])"
)
INLINE_CODE_SPLIT_RE = re.compile(r"(`[^`\n]+`)")

IGNORED_AT_TOKENS: frozenset[str] = frozenset(
    {
        "abstractmethod",
        "cached_property",
        "classmethod",
        "contextmanager",
        "dataclass",
        "deprecated",
        "fixture",
        "lru_cache",
        "overload",
        "override",
        "param",
        "parametrize",
        "property",
        "pytest",
        "staticmethod",
        "typing",
    }
)

LINT_BUILD_CONFIG_NAMES: frozenset[str] = frozenset(
    {
        ".flake8",
        ".pre-commit-config.yaml",
        ".ruff.toml",
        "Makefile",
        "mypy.ini",
        "pyproject.toml",
        "pytest.ini",
        "ruff.toml",
        "setup.cfg",
        "setup.py",
        "tox.ini",
    }
)


def _run_git(repo_dir: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return proc.stdout


def resolve_commit_sha(repo_dir: Path, ref: str) -> str:
    """Resolve a Git ref to its full 40-character SHA."""
    return _run_git(repo_dir, "rev-parse", ref).strip()


def compute_unified_diff(repo_dir: Path, base_ref: str, head_ref: str) -> str:
    """Compute a deterministic unified diff for ``base...head`` without modifying Git history."""
    try:
        return _run_git(repo_dir, "diff", "--no-color", "--no-ext-diff", f"{base_ref}...{head_ref}")
    except subprocess.CalledProcessError:
        return _run_git(repo_dir, "diff", "--no-color", "--no-ext-diff", f"{base_ref}..{head_ref}")


def compute_numstat(repo_dir: Path, base_ref: str, head_ref: str) -> list[dict[str, Any]]:
    """Compute per-file line addition/deletion statistics for ``base...head``."""
    try:
        raw = _run_git(repo_dir, "diff", "--numstat", f"{base_ref}...{head_ref}")
    except subprocess.CalledProcessError:
        raw = _run_git(repo_dir, "diff", "--numstat", f"{base_ref}..{head_ref}")
    stats: list[dict[str, Any]] = []
    for line in raw.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        added, deleted, path = parts[0], parts[1], parts[2]
        stats.append(
            {
                "path": path,
                "added": int(added) if added.isdigit() else added,
                "deleted": int(deleted) if deleted.isdigit() else deleted,
            }
        )
    return stats


def sanitize_diff_text(raw_diff: str) -> str:
    """Strip non-hunk commit/author preambles while leaving all code diff lines verbatim."""
    output_lines: list[str] = []
    in_file_diff = False

    for line in raw_diff.splitlines(keepends=True):
        if line.startswith("diff --git "):
            in_file_diff = True
            output_lines.append(line)
            continue
        if not in_file_diff:
            continue
        output_lines.append(line)

    return "".join(output_lines)


def _replace_handle(match: re.Match[str]) -> str:
    token = match.group(1)
    if token.lower() in IGNORED_AT_TOKENS:
        return match.group(0)
    return "[redacted-handle]"


def _sanitize_non_code_segment(segment: str) -> str:
    cleaned = segment
    for pattern in BOT_FOOTER_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    cleaned = BRANCH_PREFIX_TOKEN_RE.sub("[redacted-branch]", cleaned)
    cleaned = EMAIL_RE.sub("[redacted-email]", cleaned)
    cleaned = GITHUB_HANDLE_RE.sub(_replace_handle, cleaned)
    return cleaned


def sanitize_prose(text: str) -> str:
    """Silently strip bot footers, handles, emails, and identifying branch tokens from PR prose."""
    if not text:
        return ""

    out_lines: list[str] = []
    in_fence = False
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            out_lines.append(raw_line)
            continue
        if in_fence:
            out_lines.append(raw_line)
            continue
        if CO_AUTHORED_BY_RE.match(raw_line):
            continue

        parts = INLINE_CODE_SPLIT_RE.split(raw_line)
        rebuilt: list[str] = []
        for idx, part in enumerate(parts):
            if idx % 2 == 1:
                rebuilt.append(part)
            else:
                rebuilt.append(_sanitize_non_code_segment(part))
        cleaned_line = re.sub(r"[ \t]{2,}", " ", "".join(rebuilt)).rstrip()

        # Drop lines that became empty because a bot footer was stripped.
        if stripped and not cleaned_line.strip():
            continue
        out_lines.append(cleaned_line)

    # Trim leading/trailing blank lines and dangling trailing horizontal rules left after footer removal.
    while out_lines and not out_lines[0].strip():
        out_lines.pop(0)
    while out_lines and (not out_lines[-1].strip() or out_lines[-1].strip() in {"---", "***", "___"}):
        out_lines.pop()

    # Collapse runs of 3+ blank lines to at most 1 blank line.
    compact: list[str] = []
    prev_blank = False
    for line in out_lines:
        is_blank = not line.strip()
        if is_blank and prev_blank:
            continue
        compact.append(line)
        prev_blank = is_blank

    return "\n".join(compact).strip()


def classify_safety_net_files(changed_files: list[str]) -> dict[str, list[str]]:
    """Flag changes touching tests, CI workflows, git hooks, or lint/build configuration."""
    groups: dict[str, list[str]] = {
        "tests": [],
        "ci_workflows": [],
        "git_hooks": [],
        "lint_build_config": [],
    }
    for path in sorted(set(changed_files)):
        posix = path.replace("\\", "/")
        parts = posix.split("/")
        name = parts[-1]
        lower_name = name.lower()

        is_test = (
            any(seg.lower() in {"test", "tests"} for seg in parts[:-1])
            or lower_name.startswith("test_")
            or lower_name.endswith("_test.py")
        )
        if is_test:
            groups["tests"].append(posix)
        if posix.startswith(".github/workflows/"):
            groups["ci_workflows"].append(posix)
        if posix.startswith(".githooks/"):
            groups["git_hooks"].append(posix)
        if name in LINT_BUILD_CONFIG_NAMES:
            groups["lint_build_config"].append(posix)
    return groups


def render_packet_markdown(
    *,
    base_sha: str,
    head_sha: str,
    file_stats: list[dict[str, Any]],
    insertions: int,
    deletions: int,
    safety_net_groups: dict[str, list[str]],
    pr_title: str = "",
    pr_body: str = "",
) -> str:
    """Render concise, neutral ``packet.md`` for independent quality inspection."""
    sanitized_title = sanitize_prose(pr_title)
    sanitized_body = sanitize_prose(pr_body)

    lines: list[str] = [
        "# Blind Review Packet",
        "",
        f"- **Base SHA**: `{base_sha}`",
        f"- **Head SHA**: `{head_sha}`",
        f"- **Files Changed**: {len(file_stats)} (`+{insertions}` / `-{deletions}`)",
        "",
        "## 1. Change Summary",
        "",
    ]

    if file_stats:
        lines.extend(["| File | + | - |", "| --- | ---: | ---: |"])
        for entry in file_stats:
            escaped_path = str(entry["path"]).replace("|", r"\|")
            lines.append(f"| `{escaped_path}` | {entry['added']} | {entry['deleted']} |")
        lines.append(f"| **Total ({len(file_stats)} files)** | **+{insertions}** | **-{deletions}** |")
    else:
        lines.append("*(no file changes)*")

    lines.extend(["", "## 2. Safety-Net & Infrastructure Touches", ""])
    group_labels = (
        ("tests", "Tests"),
        ("ci_workflows", "CI Workflows"),
        ("git_hooks", "Git Hooks"),
        ("lint_build_config", "Lint / Build Configs"),
    )
    has_safety_net = any(safety_net_groups[key] for key, _ in group_labels)
    if has_safety_net:
        for key, label in group_labels:
            files = safety_net_groups[key]
            if files:
                joined = ", ".join(f"`{f}`" for f in files)
                lines.append(f"- **{label} ({len(files)})**: {joined}")
    else:
        lines.append("None detected.")

    lines.extend(["", "## 3. Neutral PR Context", ""])
    if sanitized_title:
        lines.append(f"**Title**: {sanitized_title}")
        if sanitized_body:
            lines.append("")
    if sanitized_body:
        lines.append(sanitized_body)
    if not sanitized_title and not sanitized_body:
        lines.append("*(no additional PR context)*")

    lines.append("")
    return "\n".join(lines)


def build_bundle(
    *,
    repo_dir: Path,
    base_ref: str,
    head_ref: str,
    output_dir: Path,
    pr_title: str = "",
    pr_body: str = "",
) -> dict[str, Any]:
    """Build deterministic ``diff.patch``, ``packet.md``, and ``manifest.json`` in ``output_dir``."""
    base_sha = resolve_commit_sha(repo_dir, base_ref)
    head_sha = resolve_commit_sha(repo_dir, head_ref)
    raw_diff = compute_unified_diff(repo_dir, base_sha, head_sha)
    diff_patch = sanitize_diff_text(raw_diff)
    file_stats = compute_numstat(repo_dir, base_sha, head_sha)

    insertions = sum(entry["added"] for entry in file_stats if isinstance(entry["added"], int))
    deletions = sum(entry["deleted"] for entry in file_stats if isinstance(entry["deleted"], int))
    changed_files = [str(entry["path"]) for entry in file_stats]
    safety_net_groups = classify_safety_net_files(changed_files)
    safety_net_files = sorted({f for files in safety_net_groups.values() for f in files})

    packet_md = render_packet_markdown(
        base_sha=base_sha,
        head_sha=head_sha,
        file_stats=file_stats,
        insertions=insertions,
        deletions=deletions,
        safety_net_groups=safety_net_groups,
        pr_title=pr_title,
        pr_body=pr_body,
    )

    diff_bytes = diff_patch.encode("utf-8")
    packet_bytes = packet_md.encode("utf-8")
    manifest: dict[str, Any] = {
        "base_sha": base_sha,
        "changed_files": changed_files,
        "deletions": deletions,
        "diff_sha256": hashlib.sha256(diff_bytes).hexdigest(),
        "files_changed": len(file_stats),
        "head_sha": head_sha,
        "insertions": insertions,
        "packet_sha256": hashlib.sha256(packet_bytes).hexdigest(),
        "safety_net_files": safety_net_files,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "diff.patch").write_bytes(diff_bytes)
    (output_dir / "packet.md").write_bytes(packet_bytes)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def _load_github_event(event_path: str | Path | None = None) -> dict[str, Any]:
    path_str = str(event_path) if event_path is not None else os.environ.get("GITHUB_EVENT_PATH", "")
    if not path_str:
        return {}
    path = Path(path_str)
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_step_summary(markdown: str) -> None:
    target = os.environ.get("GITHUB_STEP_SUMMARY", "")
    if not target:
        return
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(markdown.rstrip() + "\n")


SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def validate_bundle(output_dir: Path, manifest: dict[str, Any]) -> list[str]:
    """Verify bundle integrity on disk: valid SHAs, required files, non-empty outputs, matching checksums."""
    errors: list[str] = []
    for key in ("base_sha", "head_sha"):
        sha = str(manifest.get(key, ""))
        if not SHA_RE.match(sha):
            errors.append(f"invalid {key}: {sha!r}")

    diff_path = output_dir / "diff.patch"
    packet_path = output_dir / "packet.md"
    manifest_path = output_dir / "manifest.json"
    for p in (diff_path, packet_path, manifest_path):
        if not p.is_file():
            errors.append(f"missing required bundle artifact: {p.name}")
    if errors:
        return errors

    diff_bytes = diff_path.read_bytes()
    packet_bytes = packet_path.read_bytes()
    manifest_bytes = manifest_path.read_bytes()

    if not packet_bytes.strip():
        errors.append("packet.md is empty")
    if not manifest_bytes.strip():
        errors.append("manifest.json is empty")
    if int(manifest.get("files_changed", 0)) > 0 and not diff_bytes.strip():
        errors.append("diff.patch is empty despite non-zero files_changed")

    actual_diff_sha = hashlib.sha256(diff_bytes).hexdigest()
    actual_packet_sha = hashlib.sha256(packet_bytes).hexdigest()
    if actual_diff_sha != manifest.get("diff_sha256"):
        errors.append("diff.patch SHA-256 mismatch against manifest.json")
    if actual_packet_sha != manifest.get("packet_sha256"):
        errors.append("packet.md SHA-256 mismatch against manifest.json")

    try:
        parsed = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        errors.append(f"manifest.json is not valid JSON: {exc}")
    else:
        if parsed != manifest:
            errors.append("manifest.json content does not match in-memory manifest")
    return errors


def main(argv: list[str] | None = None) -> int:
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", default=".", help="Path to git repository root.")
    parser.add_argument("--base", default="", help="Base commit SHA or ref.")
    parser.add_argument("--head", default="", help="Head commit SHA or ref.")
    parser.add_argument("--output-dir", default="blind-review-bundle", help="Directory to write bundle files.")
    parser.add_argument("--event-path", default=None, help="Optional path to GitHub Actions event JSON.")
    parser.add_argument("--title", default="", help="Optional PR title (sanitized before inclusion).")
    parser.add_argument("--body", default="", help="Optional PR body (sanitized before inclusion).")
    args = parser.parse_args(argv)

    repo_dir = Path(args.repo_dir).resolve()
    if not repo_dir.is_dir():
        print(f"ERROR: repo directory does not exist: {repo_dir}", file=sys.stderr)
        return 1

    try:
        event = _load_github_event(args.event_path)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: failed to read GitHub event JSON: {exc}", file=sys.stderr)
        return 1
    pr = event.get("pull_request") if isinstance(event, dict) else None
    pr = pr if isinstance(pr, dict) else {}

    pr_title = args.title if args.title else (pr.get("title") or "")
    pr_body = args.body if args.body else (pr.get("body") or "")
    base_ref = args.base or ((pr.get("base") or {}).get("sha") or "origin/main")
    head_ref = args.head or ((pr.get("head") or {}).get("sha") or "HEAD")
    output_dir = Path(args.output_dir)

    try:
        manifest = build_bundle(
            repo_dir=repo_dir,
            base_ref=base_ref,
            head_ref=head_ref,
            output_dir=output_dir,
            pr_title=pr_title,
            pr_body=pr_body,
        )
    except (subprocess.CalledProcessError, OSError, ValueError) as exc:
        print(f"ERROR: failed to build blind review bundle ({base_ref}..{head_ref}): {exc}", file=sys.stderr)
        return 1

    errors = validate_bundle(output_dir, manifest)
    if errors:
        for err in errors:
            print(f"ERROR: bundle validation failed: {err}", file=sys.stderr)
        return 1

    summary = (
        "## Blind Review Bundle\n\n"
        f"- **Base SHA**: `{manifest['base_sha']}`\n"
        f"- **Head SHA**: `{manifest['head_sha']}`\n"
        f"- **Files Changed**: {manifest['files_changed']} (`+{manifest['insertions']}` / `-{manifest['deletions']}`)\n"
        f"- **Safety-Net Files**: {len(manifest['safety_net_files'])}\n"
        f"- **Diff SHA-256**: `{manifest['diff_sha256']}`\n"
        f"- **Packet SHA-256**: `{manifest['packet_sha256']}`\n"
    )
    print(summary)
    _write_step_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
