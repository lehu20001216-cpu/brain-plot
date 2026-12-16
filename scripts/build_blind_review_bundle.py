#!/usr/bin/env python3
"""Build a deterministic, anonymized pre-merge review bundle for blind PR review.

Generates three files in the output directory:
  1. ``diff.patch``    - byte-identical stripped unified diff for ``base...head``
  2. ``packet.md``     - neutral change summary, changed files, test scope, and reviewer checklist
  3. ``manifest.json`` - base SHA, head SHA, file count, and leak-check status

Stripping is strictly confined to commit metadata, branch names, and PR descriptions;
source code identifiers, license headers, and copyright notices inside code diff lines
are never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _blind_review_common import (  # noqa: E402
    BOT_FOOTER_PATTERNS,
    CO_AUTHORED_BY_RE,
    EMAIL_RE,
    GITHUB_HANDLE_RE,
    IDENTIFYING_BRANCH_PREFIXES,
    extract_override_reason,
    find_identifying_handles,
    find_override_labels,
    find_personal_emails,
    load_github_event,
    utc_now_iso,
    write_github_output,
    write_step_summary,
)

METADATA_HEADER_PREFIXES: tuple[str, ...] = (
    "From ",
    "From:",
    "Author:",
    "AuthorDate:",
    "Commit:",
    "Committer:",
    "CommitDate:",
    "Date:",
    "Subject:",
    "Signed-off-by:",
    "Co-Authored-By:",
    "Co-authored-by:",
)

BRANCH_PREFIX_TOKEN_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(p) for p in IDENTIFYING_BRANCH_PREFIXES) + r")[A-Za-z0-9._/-]*",
    re.IGNORECASE,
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
    """Strip non-hunk commit/email/trailer headers while leaving all code diff lines verbatim."""
    output_lines: list[str] = []
    in_file_diff = False

    for line in raw_diff.splitlines(keepends=True):
        if line.startswith("diff --git "):
            in_file_diff = True
            output_lines.append(line)
            continue

        if not in_file_diff:
            # Drop any commit preamble, author/committer headers, or Co-Authored-By trailers
            # that might appear if format-patch style input is passed in.
            continue

        # Inside a file diff: keep diff headers and all hunk lines verbatim so source code
        # identifiers, license headers, and copyright notices are never altered.
        output_lines.append(line)

    return "".join(output_lines)


def sanitize_prose(text: str) -> str:
    """Strip identifying metadata from neutral PR metadata strings (title/description)."""
    if not text:
        return ""
    lines: list[str] = []
    for line in text.splitlines():
        if CO_AUTHORED_BY_RE.match(line):
            continue
        cleaned = line
        for pattern in BOT_FOOTER_PATTERNS:
            cleaned = pattern.sub("", cleaned)
        cleaned = BRANCH_PREFIX_TOKEN_RE.sub("[redacted-branch]", cleaned)
        cleaned = EMAIL_RE.sub("[redacted-email]", cleaned)
        cleaned = GITHUB_HANDLE_RE.sub("[redacted-handle]", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
        if not cleaned:
            continue
        lines.append(cleaned)
    return "\n".join(lines).strip()


def infer_test_scope(changed_files: list[str]) -> list[str]:
    """Infer relevant test commands/scopes from the list of changed files."""
    scopes: list[str] = []
    has_python = any(path.endswith(".py") for path in changed_files)
    has_hooks = any(path.startswith(".githooks/") for path in changed_files)
    has_governance = any(
        path.startswith(("scripts/", ".github/")) or path == "brain-plot/test/test_blind_review_governance.py"
        for path in changed_files
    )
    has_package = any(path.startswith(("brainplot/", "brain-plot/")) for path in changed_files)
    explicit_tests = [
        path for path in changed_files if path.startswith("brain-plot/test/test_") and path.endswith(".py")
    ]

    if has_python:
        scopes.append("ruff check . && ruff format --check .")
    if has_hooks:
        scopes.append("Verify .githooks/* executable mode (100755) and LF line endings")
    if has_governance:
        scopes.append("pytest -q brain-plot/test/test_blind_review_governance.py")
    if explicit_tests:
        for test_file in sorted(explicit_tests):
            cmd = f"pytest -q {test_file}"
            if cmd not in scopes:
                scopes.append(cmd)
    if has_package:
        scopes.append("python brain-plot/test/check_suite.py --exclude test_source")
    if not scopes:
        scopes.append("Documentation / configuration review (no executable source files changed)")
    return scopes


def render_packet_markdown(
    *,
    base_sha: str,
    head_sha: str,
    file_stats: list[dict[str, Any]],
    pr_title: str = "",
) -> str:
    """Render a neutral, clean-room ``packet.md`` excluding self-assessment prose and author identity."""
    changed_files = [entry["path"] for entry in file_stats]
    test_scope = infer_test_scope(changed_files)
    sanitized_title = sanitize_prose(pr_title)

    lines: list[str] = [
        "# Blind Review Packet",
        "",
        "## Revision Metadata",
        f"- **Base SHA**: `{base_sha}`",
        f"- **Head SHA**: `{head_sha}`",
        f"- **Changed Files**: {len(changed_files)}",
    ]
    if sanitized_title:
        lines.append(f"- **Neutral Title**: {sanitized_title}")

    lines.extend(["", "## Changed Files"])
    if file_stats:
        for entry in file_stats:
            lines.append(f"- `{entry['path']}` (+{entry['added']} / -{entry['deleted']})")
    else:
        lines.append("- *(no file changes)*")

    lines.extend(["", "## Test Scope"])
    for item in test_scope:
        lines.append(f"- `{item}`")

    lines.extend(
        [
            "",
            "## Reviewer Checklist",
            "- [ ] Evaluate technical correctness, edge cases, and failure handling solely from `diff.patch`.",
            "- [ ] Verify test coverage matches the changed files and test scope above.",
            "- [ ] Check for unintended regressions, security issues, or workflow permission creep.",
            "- [ ] Confirm no author identity, handle, email, or agent attribution influenced the review decision.",
            "",
        ]
    )
    return "\n".join(lines)


def _scan_text_for_leaks(text: str, source_label: str) -> list[str]:
    findings: list[str] = []
    for pattern in BOT_FOOTER_PATTERNS:
        if pattern.search(text):
            findings.append(f"{source_label}: bot attribution footer detected ({pattern.pattern})")
    if CO_AUTHORED_BY_RE.search(text):
        findings.append(f"{source_label}: Co-Authored-By trailer detected")
    for email in find_personal_emails(text, allow_noreply=False):
        findings.append(f"{source_label}: email address detected ({email})")
    for handle in find_identifying_handles(text):
        findings.append(f"{source_label}: GitHub handle detected ({handle})")
    for match in BRANCH_PREFIX_TOKEN_RE.finditer(text):
        findings.append(f"{source_label}: identifying branch prefix detected ({match.group(0)})")
    return findings


def scan_bundle_for_leaks(
    diff_patch: str,
    packet_md: str,
    *,
    forbidden_identities: list[str] | None = None,
) -> list[str]:
    """Scan ``diff.patch`` non-hunk metadata and ``packet.md`` for any remaining identity leaks."""
    findings: list[str] = []

    # 1. Scan packet.md completely (it is generated review metadata, never source code).
    findings.extend(_scan_text_for_leaks(packet_md, "packet.md"))

    # 2. Scan diff.patch lines outside code hunks (preamble / commit headers / non-diff lines)
    #    so source code identifiers and license/copyright headers inside hunks are preserved.
    #    Split on '\n' only so embedded '\r' characters inside PDF/binary hunks stay within the hunk.
    non_hunk_lines: list[str] = []
    in_hunk = False
    in_binary_patch = False
    for line in diff_patch.split("\n"):
        if line.startswith("diff --git "):
            in_hunk = False
            in_binary_patch = False
            continue
        if line.startswith("@@ "):
            in_hunk = True
            continue
        if line.startswith("GIT binary patch"):
            in_binary_patch = True
            continue
        if in_hunk or in_binary_patch:
            continue
        if not line or line.startswith(
            (
                "--- ",
                "+++ ",
                "index ",
                "new file mode",
                "deleted file mode",
                "old mode",
                "new mode",
                "similarity index",
                "rename from",
                "rename to",
                "Binary files",
            )
        ):
            continue
        non_hunk_lines.append(line)

    if non_hunk_lines:
        non_hunk_text = "\n".join(non_hunk_lines)
        for line in non_hunk_lines:
            if line.startswith(METADATA_HEADER_PREFIXES):
                findings.append(f"diff.patch: commit metadata header leaked ({line.split(':', 1)[0]})")
        findings.extend(_scan_text_for_leaks(non_hunk_text, "diff.patch"))

    # 3. Check explicit forbidden identity strings in packet.md and non-hunk diff metadata.
    for identity in forbidden_identities or []:
        ident = identity.strip()
        if not ident:
            continue
        if ident.lower() in packet_md.lower():
            findings.append(f"packet.md: forbidden identity token detected ({ident})")
        if non_hunk_lines and ident.lower() in "\n".join(non_hunk_lines).lower():
            findings.append(f"diff.patch: forbidden identity token detected ({ident})")

    return findings


def build_bundle(
    *,
    repo_dir: Path,
    base_ref: str,
    head_ref: str,
    output_dir: Path,
    pr_title: str = "",
    forbidden_identities: list[str] | None = None,
) -> dict[str, Any]:
    """Build ``diff.patch``, ``packet.md``, and ``manifest.json`` in ``output_dir``."""
    base_sha = resolve_commit_sha(repo_dir, base_ref)
    head_sha = resolve_commit_sha(repo_dir, head_ref)
    raw_diff = compute_unified_diff(repo_dir, base_sha, head_sha)
    diff_patch = sanitize_diff_text(raw_diff)
    file_stats = compute_numstat(repo_dir, base_sha, head_sha)
    packet_md = render_packet_markdown(
        base_sha=base_sha,
        head_sha=head_sha,
        file_stats=file_stats,
        pr_title=pr_title,
    )

    leak_findings = scan_bundle_for_leaks(
        diff_patch,
        packet_md,
        forbidden_identities=forbidden_identities,
    )
    leak_status = "failed" if leak_findings else "passed"

    diff_bytes = diff_patch.encode("utf-8")
    manifest: dict[str, Any] = {
        "base_sha": base_sha,
        "head_sha": head_sha,
        "file_count": len(file_stats),
        "changed_files": [entry["path"] for entry in file_stats],
        "leak_check_status": leak_status,
        "leak_findings": leak_findings,
        "diff_sha256": hashlib.sha256(diff_bytes).hexdigest(),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "diff.patch").write_bytes(diff_bytes)
    (output_dir / "packet.md").write_text(packet_md, encoding="utf-8")
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def evaluate_bypass(labels: list[Any], pr_body: str | None) -> tuple[bool, str | None, str | None, str | None]:
    """Check if an emergency hotfix bypass is active.

    Returns ``(is_bypassed, label, reason, error_message)``.
    """
    override_labels = find_override_labels(labels)
    if not override_labels:
        return False, None, None, None
    reason = extract_override_reason(pr_body)
    if not reason:
        return (
            False,
            override_labels[0],
            None,
            f"Emergency override label '{override_labels[0]}' is set, but PR body is missing a non-empty 'Override-Reason:' line.",
        )
    return True, override_labels[0], reason, None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", default=".", help="Path to git repository root.")
    parser.add_argument("--base", default="", help="Base commit SHA or ref.")
    parser.add_argument("--head", default="", help="Head commit SHA or ref.")
    parser.add_argument("--output-dir", default="blind-review-bundle", help="Directory to write bundle files.")
    parser.add_argument("--event-path", default=None, help="Path to GitHub Actions event JSON.")
    parser.add_argument("--title", default="", help="Optional PR title (sanitized before inclusion).")
    parser.add_argument("--body", default="", help="Optional PR body (checked for Override-Reason:).")
    parser.add_argument("--label", action="append", default=[], help="PR label name (repeatable).")
    args = parser.parse_args(argv)

    event = load_github_event(args.event_path)
    pr = event.get("pull_request") if isinstance(event, dict) else None
    pr = pr if isinstance(pr, dict) else {}

    labels = list(args.label) if args.label else pr.get("labels", [])
    pr_body = args.body if args.body else (pr.get("body") or "")
    pr_title = args.title if args.title else (pr.get("title") or "")
    base_ref = args.base or ((pr.get("base") or {}).get("sha") or "origin/main")
    head_ref = args.head or ((pr.get("head") or {}).get("sha") or "HEAD")

    bypassed, override_label, override_reason, bypass_error = evaluate_bypass(labels, pr_body)
    if bypass_error:
        print(f"ERROR: {bypass_error}", file=sys.stderr)
        write_step_summary(f"## Blind Review Bundle\n\n- **Status**: Failed\n- **Reason**: {bypass_error}\n")
        write_github_output({"bypassed": "false"})
        return 1

    if bypassed:
        timestamp = utc_now_iso()
        summary = (
            "## Blind Review Bundle — Emergency Override Bypass\n\n"
            f"- **Label**: `{override_label}`\n"
            f"- **Override-Reason**: {override_reason}\n"
            f"- **Timestamp (UTC)**: `{timestamp}`\n"
            "- **Action**: Skipped blind-review bundle generation per emergency hotfix policy; standard CI checks remain required.\n"
        )
        print(summary)
        write_step_summary(summary)
        write_github_output({"bypassed": "true"})
        return 0

    pr_author = str((pr.get("user") or {}).get("login") or "").strip()
    forbidden_identities = [pr_author] if pr_author else None

    write_github_output({"bypassed": "false"})
    manifest = build_bundle(
        repo_dir=Path(args.repo_dir).resolve(),
        base_ref=base_ref,
        head_ref=head_ref,
        output_dir=Path(args.output_dir),
        pr_title=pr_title,
        forbidden_identities=forbidden_identities,
    )

    if manifest["leak_check_status"] != "passed":
        print("ERROR: Metadata leak check failed:", file=sys.stderr)
        for finding in manifest["leak_findings"]:
            print(f"  - {finding}", file=sys.stderr)
        write_step_summary(
            "## Blind Review Bundle — Leak Check Failed\n\n"
            + "\n".join(f"- {item}" for item in manifest["leak_findings"])
            + "\n"
        )
        return 1

    summary = (
        "## Blind Review Bundle\n\n"
        f"- **Base SHA**: `{manifest['base_sha']}`\n"
        f"- **Head SHA**: `{manifest['head_sha']}`\n"
        f"- **Files Changed**: {manifest['file_count']}\n"
        f"- **Leak Check**: `{manifest['leak_check_status']}`\n"
        f"- **Diff SHA-256**: `{manifest['diff_sha256']}`\n"
    )
    print(summary)
    write_step_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
