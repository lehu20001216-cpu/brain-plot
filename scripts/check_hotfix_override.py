#!/usr/bin/env python3
"""Validate emergency hotfix overrides and post append-only PR audit comments.

Behavior:
  - Passes cleanly (exit 0) when no override label is present.
  - When ``hotfix``, ``emergency-override``, ``emergency-hotfix``, or ``hotfix-override``
    is present, validates a non-empty ``Override-Reason:`` line in the PR body and fails
    with a clear remediation message if missing/empty.
  - Posts an append-only audit comment on the PR recording label name, actor login,
    UTC timestamp, head commit SHA, and override reason, deduplicated on the exact
    ``(head_sha, label, reason)`` tuple.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _blind_review_common import (  # noqa: E402
    extract_override_reason,
    find_override_labels,
    github_api_request,
    load_github_event,
    utc_now_iso,
    write_step_summary,
)


def build_dedupe_marker(*, head_sha: str, label: str, reason: str) -> str:
    """Build a deterministic HTML comment marker for ``(head_sha, label, reason)`` deduplication."""
    reason_digest = hashlib.sha256(reason.strip().encode("utf-8")).hexdigest()[:16]
    return f"<!-- blind-review-override-audit: sha={head_sha} label={label} reason={reason_digest} -->"


def evaluate_hotfix_override(*, labels: list[Any], pr_body: str | None) -> dict[str, Any]:
    """Validate whether a pull request's hotfix override state is valid."""
    override_labels = find_override_labels(labels)
    if not override_labels:
        return {
            "passed": True,
            "override_active": False,
            "label": None,
            "reason": None,
            "message": "No emergency override label present; standard blind-review workflow applies.",
        }

    label = override_labels[0]
    reason = extract_override_reason(pr_body)
    if not reason:
        return {
            "passed": False,
            "override_active": True,
            "label": label,
            "reason": None,
            "message": (
                f"Override label '{label}' is present, but no valid 'Override-Reason:' line was found in the PR body.\n"
                "Remediation: Add a non-empty line such as:\n"
                "  Override-Reason: Urgent production fix for incident #1234"
            ),
        }

    return {
        "passed": True,
        "override_active": True,
        "label": label,
        "reason": reason,
        "message": f"Emergency override '{label}' validated with documented Override-Reason.",
    }


def format_audit_comment(
    *,
    label: str,
    actor: str,
    timestamp_utc: str,
    head_sha: str,
    reason: str,
) -> tuple[str, str]:
    """Format an append-only PR audit comment and return ``(comment_body, dedupe_marker)``."""
    marker = build_dedupe_marker(head_sha=head_sha, label=label, reason=reason)
    body = "\n".join(
        [
            marker,
            "### Blind Review Emergency Override Audit Record",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| **Label** | `{label}` |",
            f"| **Actor** | `{actor}` |",
            f"| **Timestamp (UTC)** | `{timestamp_utc}` |",
            f"| **Head Commit SHA** | `{head_sha}` |",
            f"| **Override-Reason** | {reason} |",
            "",
            "_Append-only audit record. Standard CI checks (`brainplot-package.yml`) remain required and `main` Git history is never rewritten._",
        ]
    )
    return body, marker


def should_post_audit_comment(existing_comments: list[dict[str, Any]], dedupe_marker: str) -> bool:
    """Return True if no existing PR comment already contains ``dedupe_marker``."""
    for comment in existing_comments:
        if dedupe_marker in str(comment.get("body") or ""):
            return False
    return True


def fetch_pr_comments(
    repo: str, pr_number: int, token: str, api_base: str = "https://api.github.com"
) -> list[dict[str, Any]]:
    """Fetch existing issue/PR comments with pagination."""
    comments: list[dict[str, Any]] = []
    page = 1
    while True:
        url = f"{api_base}/repos/{repo}/issues/{pr_number}/comments?per_page=100&page={page}"
        batch = github_api_request("GET", url, token)
        if not isinstance(batch, list) or not batch:
            break
        comments.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return comments


def post_audit_comment(
    *,
    repo: str,
    pr_number: int,
    token: str,
    body: str,
    dedupe_marker: str,
    api_base: str = "https://api.github.com",
) -> bool:
    """Post an append-only audit comment unless an identical dedupe marker already exists."""
    existing = fetch_pr_comments(repo, pr_number, token, api_base=api_base)
    if not should_post_audit_comment(existing, dedupe_marker):
        return False
    url = f"{api_base}/repos/{repo}/issues/{pr_number}/comments"
    github_api_request("POST", url, token, {"body": body})
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-path", default=None, help="Path to GitHub Actions event JSON.")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""), help="owner/repo")
    parser.add_argument("--pr-number", type=int, default=0, help="Pull request number.")
    parser.add_argument("--actor", default=os.environ.get("GITHUB_ACTOR", ""), help="Actor login.")
    parser.add_argument("--api-base", default=os.environ.get("GITHUB_API_URL", "https://api.github.com"))
    args = parser.parse_args(argv)

    event = load_github_event(args.event_path)
    pr = event.get("pull_request") if isinstance(event, dict) else None
    pr = pr if isinstance(pr, dict) else {}

    labels = pr.get("labels") or []
    pr_body = pr.get("body") or ""
    pr_number = args.pr_number or int(pr.get("number") or 0)
    head_sha = str((pr.get("head") or {}).get("sha") or "")
    actor = args.actor or str((event.get("sender") or {}).get("login") or "unknown")
    token = os.environ.get("GITHUB_TOKEN", "")

    result = evaluate_hotfix_override(labels=labels, pr_body=pr_body)
    print(result["message"])

    if not result["passed"]:
        write_step_summary(f"## Blind Review Override Check — Failed\n\n{result['message']}\n")
        return 1

    if not result["override_active"]:
        write_step_summary("## Blind Review Override Check\n\n- **Status**: No override label present (passed).\n")
        return 0

    timestamp_utc = utc_now_iso()
    comment_body, dedupe_marker = format_audit_comment(
        label=result["label"],
        actor=actor,
        timestamp_utc=timestamp_utc,
        head_sha=head_sha or "unknown",
        reason=result["reason"],
    )

    posted = False
    if token and args.repo and pr_number:
        posted = post_audit_comment(
            repo=args.repo,
            pr_number=pr_number,
            token=token,
            body=comment_body,
            dedupe_marker=dedupe_marker,
            api_base=args.api_base,
        )

    summary = (
        "## Blind Review Override Check — Override Recorded\n\n"
        f"- **Label**: `{result['label']}`\n"
        f"- **Actor**: `{actor}`\n"
        f"- **Head Commit SHA**: `{head_sha or 'unknown'}`\n"
        f"- **Timestamp (UTC)**: `{timestamp_utc}`\n"
        f"- **Override-Reason**: {result['reason']}\n"
        f"- **Audit Comment Posted**: `{posted}`\n"
    )
    write_step_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
