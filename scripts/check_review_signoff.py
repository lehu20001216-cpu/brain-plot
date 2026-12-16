#!/usr/bin/env python3
"""Portable CI review sign-off gate for blind PR review governance.

Requires at least one ``APPROVED`` review from a non-author reviewer on the current
PR head commit SHA (with no unresolved ``CHANGES_REQUESTED`` reviews), unless an
explicit emergency override label is present with a non-empty ``Override-Reason:``
line in the PR body.
"""

from __future__ import annotations

import argparse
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

SIGN_OFF_OVERRIDE_MARKER = "<!-- blind-review-signoff-override -->"
DECISIVE_STATES: frozenset[str] = frozenset({"APPROVED", "CHANGES_REQUESTED", "DISMISSED"})


def evaluate_review_signoff(
    *,
    reviews: list[dict[str, Any]],
    head_sha: str,
    pr_author: str,
    labels: list[Any],
    pr_body: str | None,
) -> dict[str, Any]:
    """Evaluate whether a pull request satisfies the blind review sign-off gate.

    Status messages intentionally omit contributor handles to preserve blind review.
    """
    override_labels = find_override_labels(labels)
    if override_labels:
        reason = extract_override_reason(pr_body)
        if not reason:
            return {
                "passed": False,
                "status": "override_missing_reason",
                "override_label": override_labels[0],
                "override_reason": None,
                "message": (
                    f"Emergency override label '{override_labels[0]}' requires a non-empty "
                    "'Override-Reason:' line in the pull request description."
                ),
            }
        return {
            "passed": True,
            "status": "override",
            "override_label": override_labels[0],
            "override_reason": reason,
            "message": f"Review sign-off bypassed via '{override_labels[0]}' override with documented reason.",
        }

    author_lower = (pr_author or "").strip().lower()
    latest_by_reviewer: dict[str, dict[str, Any]] = {}
    self_approval_count = 0

    for review in reviews:
        state = str(review.get("state") or "").upper()
        if state not in DECISIVE_STATES:
            continue
        user = review.get("user") or {}
        reviewer = str(user.get("login") or "").strip().lower()
        if not reviewer:
            continue
        if author_lower and reviewer == author_lower:
            if state == "APPROVED":
                self_approval_count += 1
            continue
        latest_by_reviewer[reviewer] = {
            "state": state,
            "commit_id": str(review.get("commit_id") or "").strip(),
        }

    changes_requested_count = sum(1 for entry in latest_by_reviewer.values() if entry["state"] == "CHANGES_REQUESTED")
    current_approvals = sum(
        1 for entry in latest_by_reviewer.values() if entry["state"] == "APPROVED" and entry["commit_id"] == head_sha
    )
    stale_approvals = sum(
        1 for entry in latest_by_reviewer.values() if entry["state"] == "APPROVED" and entry["commit_id"] != head_sha
    )

    if changes_requested_count > 0:
        return {
            "passed": False,
            "status": "changes_requested",
            "current_approvals": current_approvals,
            "stale_approvals": stale_approvals,
            "changes_requested": changes_requested_count,
            "message": (
                f"Review sign-off blocked: {changes_requested_count} unresolved CHANGES_REQUESTED review(s) present."
            ),
        }

    if current_approvals >= 1:
        return {
            "passed": True,
            "status": "approved",
            "current_approvals": current_approvals,
            "stale_approvals": stale_approvals,
            "changes_requested": 0,
            "message": f"Review sign-off passed: {current_approvals} non-author approval(s) on current head commit.",
        }

    if stale_approvals > 0:
        detail = (
            f"Review sign-off failed: {stale_approvals} prior approval(s) are stale for head commit "
            f"{head_sha[:12]}; fresh non-author approval on the latest commit is required."
        )
    elif self_approval_count > 0:
        detail = "Review sign-off failed: self-approval by the PR author does not satisfy sign-off."
    else:
        detail = "Review sign-off failed: at least one APPROVED review from a non-author reviewer on the current head commit is required."

    return {
        "passed": False,
        "status": "missing_approval",
        "current_approvals": 0,
        "stale_approvals": stale_approvals,
        "changes_requested": 0,
        "message": detail,
    }


def format_override_status_comment(*, label: str, head_sha: str, reason: str, timestamp_utc: str) -> str:
    """Format a single neutral override status comment without leaking PR author identity."""
    return "\n".join(
        [
            SIGN_OFF_OVERRIDE_MARKER,
            "### Blind Review Sign-Off Override Active",
            "",
            f"- **Label**: `{label}`",
            f"- **Head Commit**: `{head_sha}`",
            f"- **Timestamp (UTC)**: `{timestamp_utc}`",
            f"- **Override-Reason**: {reason}",
            "",
            "_Standard CI checks remain required. Post-merge Git history preserves authentic commit attribution._",
        ]
    )


def fetch_pr_reviews(
    repo: str, pr_number: int, token: str, api_base: str = "https://api.github.com"
) -> list[dict[str, Any]]:
    """Fetch all reviews for a pull request via paginated GitHub REST API calls."""
    reviews: list[dict[str, Any]] = []
    page = 1
    while True:
        url = f"{api_base}/repos/{repo}/pulls/{pr_number}/reviews?per_page=100&page={page}"
        batch = github_api_request("GET", url, token)
        if not isinstance(batch, list) or not batch:
            break
        reviews.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return reviews


def upsert_override_status_comment(
    *,
    repo: str,
    pr_number: int,
    token: str,
    body: str,
    api_base: str = "https://api.github.com",
) -> None:
    """Create or update the single neutral override status comment on a pull request."""
    comments_url = f"{api_base}/repos/{repo}/issues/{pr_number}/comments?per_page=100"
    comments = github_api_request("GET", comments_url, token) or []
    existing_id: int | None = None
    for comment in comments:
        if isinstance(comment, dict) and SIGN_OFF_OVERRIDE_MARKER in str(comment.get("body") or ""):
            existing_id = int(comment["id"])
            break

    if existing_id is not None:
        update_url = f"{api_base}/repos/{repo}/issues/comments/{existing_id}"
        github_api_request("PATCH", update_url, token, {"body": body})
    else:
        create_url = f"{api_base}/repos/{repo}/issues/{pr_number}/comments"
        github_api_request("POST", create_url, token, {"body": body})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-path", default=None, help="Path to GitHub Actions event JSON.")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""), help="owner/repo")
    parser.add_argument("--pr-number", type=int, default=0, help="Pull request number.")
    parser.add_argument("--api-base", default=os.environ.get("GITHUB_API_URL", "https://api.github.com"))
    args = parser.parse_args(argv)

    event = load_github_event(args.event_path)
    pr = event.get("pull_request") if isinstance(event, dict) else None
    pr = pr if isinstance(pr, dict) else {}

    repo = args.repo
    pr_number = args.pr_number or int(pr.get("number") or 0)
    head_sha = str((pr.get("head") or {}).get("sha") or "")
    pr_author = str((pr.get("user") or {}).get("login") or "")
    labels = pr.get("labels") or []
    pr_body = pr.get("body") or ""
    token = os.environ.get("GITHUB_TOKEN", "")

    if not repo or not pr_number or not head_sha:
        print("ERROR: Missing repository, pull request number, or head commit SHA.", file=sys.stderr)
        return 1

    reviews: list[dict[str, Any]] = []
    if not find_override_labels(labels):
        if not token:
            print("ERROR: GITHUB_TOKEN is required to query pull request reviews.", file=sys.stderr)
            return 1
        reviews = fetch_pr_reviews(repo, pr_number, token, api_base=args.api_base)

    result = evaluate_review_signoff(
        reviews=reviews,
        head_sha=head_sha,
        pr_author=pr_author,
        labels=labels,
        pr_body=pr_body,
    )

    summary = f"## Review Sign-Off Gate\n\n- **Status**: `{result['status']}`\n- **Message**: {result['message']}\n"
    print(result["message"])
    write_step_summary(summary)

    if result["passed"] and result["status"] == "override" and token:
        comment_body = format_override_status_comment(
            label=result["override_label"],
            head_sha=head_sha,
            reason=result["override_reason"],
            timestamp_utc=utc_now_iso(),
        )
        upsert_override_status_comment(
            repo=repo,
            pr_number=pr_number,
            token=token,
            body=comment_body,
            api_base=args.api_base,
        )

    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
