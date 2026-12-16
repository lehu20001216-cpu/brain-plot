#!/usr/bin/env python3
"""Pre-merge metadata leak lint for pull request branches, titles, descriptions, and commit messages.

Validates:
  - Head branch name uses an allowed neutral prefix and does not use identifying prefixes.
  - PR title and body do not contain bot attribution footers, self-identifying signatures,
    GitHub ``@handle`` attributions, or raw personal email addresses.
  - Commit messages in ``base...head`` do not contain ``Co-Authored-By:`` trailers or
    non-noreply personal email patterns (without modifying Git commit author headers).
  - Supports emergency override labels with a non-empty ``Override-Reason:`` line.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _blind_review_common import (  # noqa: E402
    ALLOWED_BRANCH_PREFIXES,
    BOT_FOOTER_PATTERNS,
    CO_AUTHORED_BY_RE,
    IDENTIFYING_BRANCH_PREFIXES,
    extract_override_reason,
    find_identifying_handles,
    find_override_labels,
    find_personal_emails,
    load_github_event,
    strip_markdown_code,
    utc_now_iso,
    write_step_summary,
)

SELF_ID_SIGNATURE_RE = re.compile(
    r"^\s*(?:[-*+>]\s+)?(?:\*\*|__|\*|_)?(?:Signed-off-by|Author|Authored\s+by|Submitted\s+by|Written\s+by)(?:\*\*|__|\*|_)?\s*[:\-]\s*(?:\*\*|__|\*|_)?\s*\S+",
    re.IGNORECASE | re.MULTILINE,
)


def read_commit_messages(repo_dir: Path, base_ref: str, head_ref: str) -> list[str]:
    """Read raw commit messages in ``base...head`` without modifying Git history.

    Fails closed by raising ``RuntimeError`` if ``git log`` exits non-zero when
    both ``base_ref`` and ``head_ref`` are provided.
    """
    if not base_ref or not head_ref:
        return []
    proc = subprocess.run(
        ["git", "log", "--format=%B%x1e", f"{base_ref}..{head_ref}"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        raise RuntimeError(
            f"Failed to read commit messages for '{base_ref}..{head_ref}' (git log exited {proc.returncode}): {stderr}"
        )
    return [msg.strip() for msg in proc.stdout.split("\x1e") if msg.strip()]


def check_branch_name(branch_name: str) -> list[str]:
    """Validate head branch name against neutral prefix rules."""
    branch = (branch_name or "").strip()
    if not branch:
        return ["Branch name is empty; expected a neutral prefix such as 'feat/' or 'fix/'."]

    branch_lower = branch.lower()
    for prefix in IDENTIFYING_BRANCH_PREFIXES:
        if branch_lower.startswith(prefix):
            return [
                f"Branch '{branch}' uses disallowed identifying prefix '{prefix}'. "
                f"Rename to a neutral prefix ({', '.join(ALLOWED_BRANCH_PREFIXES)})."
            ]

    if not any(branch_lower.startswith(prefix) for prefix in ALLOWED_BRANCH_PREFIXES):
        return [
            f"Branch '{branch}' does not start with an allowed neutral prefix ({', '.join(ALLOWED_BRANCH_PREFIXES)})."
        ]

    return []


def check_text_surface(text: str, surface_name: str) -> list[str]:
    """Scan a PR title or body for bot footers, author signatures, @handles, and personal emails."""
    violations: list[str] = []
    if not text:
        return violations

    cleaned = strip_markdown_code(text)

    for pattern in BOT_FOOTER_PATTERNS:
        if pattern.search(cleaned):
            violations.append(f"{surface_name}: contains bot attribution footer matching '{pattern.pattern}'.")

    if CO_AUTHORED_BY_RE.search(cleaned):
        violations.append(f"{surface_name}: contains 'Co-Authored-By:' trailer.")

    for match in SELF_ID_SIGNATURE_RE.finditer(cleaned):
        violations.append(f"{surface_name}: contains self-identifying author signature ('{match.group(0).strip()}').")

    for handle in find_identifying_handles(text):
        violations.append(f"{surface_name}: contains GitHub handle attribution ('{handle}').")

    for email in find_personal_emails(text, allow_noreply=False):
        violations.append(f"{surface_name}: contains raw email address ('{email}').")

    return violations


def check_commit_messages(commit_messages: list[str]) -> list[str]:
    """Scan commit messages for Co-Authored-By trailers and non-noreply personal emails."""
    violations: list[str] = []
    for idx, message in enumerate(commit_messages, 1):
        if CO_AUTHORED_BY_RE.search(message):
            violations.append(f"Commit #{idx} message: contains 'Co-Authored-By:' trailer.")
        for email in find_personal_emails(message, allow_noreply=True):
            violations.append(f"Commit #{idx} message: contains non-noreply personal email ('{email}').")
    return violations


def evaluate_pr_metadata(
    *,
    branch_name: str,
    pr_title: str,
    pr_body: str | None,
    commit_messages: list[str],
    labels: list[Any],
) -> dict[str, Any]:
    """Evaluate all pre-merge metadata leak rules for a pull request."""
    override_labels = find_override_labels(labels)
    if override_labels:
        reason = extract_override_reason(pr_body)
        if reason:
            return {
                "passed": True,
                "bypassed": True,
                "override_label": override_labels[0],
                "override_reason": reason,
                "violations": [],
            }
        return {
            "passed": False,
            "bypassed": False,
            "override_label": override_labels[0],
            "override_reason": None,
            "violations": [
                f"Emergency override label '{override_labels[0]}' is set, but PR body is missing a non-empty "
                "'Override-Reason:' line."
            ],
        }

    violations: list[str] = []
    violations.extend(check_branch_name(branch_name))
    violations.extend(check_text_surface(pr_title, "PR title"))
    violations.extend(check_text_surface(pr_body or "", "PR body"))
    violations.extend(check_commit_messages(commit_messages))

    return {
        "passed": len(violations) == 0,
        "bypassed": False,
        "override_label": None,
        "override_reason": None,
        "violations": violations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", default=".", help="Path to git repository root.")
    parser.add_argument("--event-path", default=None, help="Path to GitHub Actions event JSON.")
    parser.add_argument("--branch", default="", help="PR head branch name.")
    parser.add_argument("--title", default="", help="PR title.")
    parser.add_argument("--body", default="", help="PR body.")
    parser.add_argument("--base", default="", help="Base commit SHA or ref.")
    parser.add_argument("--head", default="", help="Head commit SHA or ref.")
    parser.add_argument("--label", action="append", default=[], help="PR label name (repeatable).")
    args = parser.parse_args(argv)

    event = load_github_event(args.event_path)
    pr = event.get("pull_request") if isinstance(event, dict) else None
    pr = pr if isinstance(pr, dict) else {}

    branch_name = args.branch or str((pr.get("head") or {}).get("ref") or "")
    pr_title = args.title or str(pr.get("title") or "")
    pr_body = args.body if args.body else str(pr.get("body") or "")
    base_ref = args.base or str((pr.get("base") or {}).get("sha") or "")
    head_ref = args.head or str((pr.get("head") or {}).get("sha") or "")
    labels = list(args.label) if args.label else (pr.get("labels") or [])

    try:
        commit_messages = read_commit_messages(Path(args.repo_dir).resolve(), base_ref, head_ref)
    except RuntimeError as exc:
        print(f"PR metadata leak lint FAILED:\n  - {exc}", file=sys.stderr)
        write_step_summary(f"## PR Metadata Leak Lint — Failed\n\n- {exc}\n")
        return 1
    result = evaluate_pr_metadata(
        branch_name=branch_name,
        pr_title=pr_title,
        pr_body=pr_body,
        commit_messages=commit_messages,
        labels=labels,
    )

    if result["bypassed"]:
        timestamp = utc_now_iso()
        summary = (
            "## PR Metadata Leak Lint — Emergency Override Active\n\n"
            f"- **Label**: `{result['override_label']}`\n"
            f"- **Override-Reason**: {result['override_reason']}\n"
            f"- **Timestamp (UTC)**: `{timestamp}`\n"
            "- **Action**: Bypassed metadata lint failure per emergency hotfix policy; standard CI checks remain required.\n"
        )
        print(summary)
        write_step_summary(summary)
        return 0

    if not result["passed"]:
        print("PR metadata leak lint FAILED:", file=sys.stderr)
        for violation in result["violations"]:
            print(f"  - {violation}", file=sys.stderr)
        summary = (
            "## PR Metadata Leak Lint — Failed\n\n" + "\n".join(f"- {item}" for item in result["violations"]) + "\n"
        )
        write_step_summary(summary)
        return 1

    summary = (
        "## PR Metadata Leak Lint — Passed\n\n"
        f"- **Branch**: `{branch_name}`\n"
        f"- **Commits Scanned**: {len(commit_messages)}\n"
        "- **Violations**: 0\n"
    )
    print("PR metadata leak lint passed with 0 violations.")
    write_step_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
