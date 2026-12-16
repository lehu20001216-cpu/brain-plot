"""Shared constants and helpers for blind PR review governance scripts."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

OVERRIDE_LABELS: frozenset[str] = frozenset(
    {
        "hotfix",
        "emergency-override",
        "emergency-hotfix",
        "hotfix-override",
    }
)

ALLOWED_BRANCH_PREFIXES: tuple[str, ...] = (
    "feat/",
    "fix/",
    "chore/",
    "refactor/",
    "docs/",
    "perf/",
    "test/",
)

IDENTIFYING_BRANCH_PREFIXES: tuple[str, ...] = (
    "stitch/",
    "claude/",
    "antigravity/",
    "cloud/",
)

BOT_FOOTER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\*?\s*Automated PR from\s+\[?Stitch Loop\]?(?:\([^)]+\))?\.?\s*\*?", re.IGNORECASE),
    re.compile(
        r"Generated\s+(?:with|by)\s+\[?(?:Claude(?:\s+Code)?|Stitch|Copilot|Codex)\]?(?:\([^)]+\))?",
        re.IGNORECASE,
    ),
    re.compile(r"🤖\s*Generated\s+with\b", re.IGNORECASE),
)

CO_AUTHORED_BY_RE = re.compile(r"^\s*Co-Authored-By\s*:", re.IGNORECASE | re.MULTILINE)

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

NOREPLY_EMAIL_RE = re.compile(
    r"^(?:(?:\d+\+)?[A-Za-z0-9._%+-]+@users\.noreply\.github\.com|noreply@[A-Za-z0-9.-]+\.[A-Za-z]{2,})$",
    re.IGNORECASE,
)

GITHUB_HANDLE_RE = re.compile(
    r"(?:^|(?<=[\s(\[,:;*_\"'>]))@([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)(?![A-Za-z0-9-]|_[A-Za-z0-9])"
)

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

OVERRIDE_REASON_RE = re.compile(r"^\s*(?:[-*]\s*)?Override-Reason\s*:\s*(.*)$", re.IGNORECASE | re.MULTILINE)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
FENCED_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def strip_markdown_code(text: str) -> str:
    """Remove fenced code blocks and inline code spans to avoid false positives on code snippets."""
    cleaned = FENCED_CODE_BLOCK_RE.sub("", text or "")
    cleaned = INLINE_CODE_RE.sub("", cleaned)
    return cleaned


def normalize_labels(labels: list[Any] | None) -> list[str]:
    """Normalize GitHub label objects or label strings to a list of label names."""
    if not labels:
        return []
    result: list[str] = []
    for item in labels:
        if isinstance(item, str):
            name = item.strip()
        elif isinstance(item, dict):
            name = str(item.get("name", "")).strip()
        else:
            name = ""
        if name:
            result.append(name)
    return result


def find_override_labels(labels: list[Any] | None) -> list[str]:
    """Return matching emergency override label names in canonical order of appearance."""
    matches: list[str] = []
    for name in normalize_labels(labels):
        if name.lower() in OVERRIDE_LABELS:
            matches.append(name)
    return matches


ANGLE_PLACEHOLDER_RE = re.compile(r"^<.*>$")


def extract_override_reason(pr_body: str | None) -> str | None:
    """Extract a non-empty ``Override-Reason:`` value from a PR body, or return ``None``."""
    if not pr_body:
        return None
    cleaned_body = HTML_COMMENT_RE.sub("", pr_body)
    for match in OVERRIDE_REASON_RE.finditer(cleaned_body):
        candidate = match.group(1).strip()
        if (
            candidate
            and not ANGLE_PLACEHOLDER_RE.match(candidate)
            and candidate.lower() not in {"<reason>", "tbd", "n/a", "none"}
        ):
            return candidate
    return None


def is_noreply_email(email: str) -> bool:
    """Return True if an email address is a GitHub noreply or generic noreply address."""
    return bool(NOREPLY_EMAIL_RE.match(email.strip()))


def find_identifying_handles(text: str) -> list[str]:
    """Find GitHub @handle mentions outside code blocks, ignoring common code decorators."""
    cleaned = strip_markdown_code(text)
    handles: list[str] = []
    for match in GITHUB_HANDLE_RE.finditer(cleaned):
        token = match.group(1)
        if token.lower() in IGNORED_AT_TOKENS:
            continue
        handles.append(f"@{token}")
    return handles


def find_personal_emails(text: str, *, allow_noreply: bool = False) -> list[str]:
    """Find email addresses outside code blocks, optionally allowing noreply addresses."""
    cleaned = strip_markdown_code(text)
    emails: list[str] = []
    for match in EMAIL_RE.finditer(cleaned):
        email = match.group(0)
        if allow_noreply and is_noreply_email(email):
            continue
        emails.append(email)
    return emails


def load_github_event(event_path: str | Path | None = None) -> dict[str, Any]:
    """Load the GitHub Actions event JSON payload if available."""
    path_str = str(event_path) if event_path is not None else os.environ.get("GITHUB_EVENT_PATH", "")
    if not path_str:
        return {}
    path = Path(path_str)
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_step_summary(markdown: str, summary_path: str | Path | None = None) -> None:
    """Append Markdown content to ``GITHUB_STEP_SUMMARY`` if configured."""
    target = str(summary_path) if summary_path is not None else os.environ.get("GITHUB_STEP_SUMMARY", "")
    if not target:
        return
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(markdown.rstrip() + "\n")


def write_github_output(values: dict[str, str], output_path: str | Path | None = None) -> None:
    """Append key=value pairs to ``GITHUB_OUTPUT`` if configured."""
    target = str(output_path) if output_path is not None else os.environ.get("GITHUB_OUTPUT", "")
    if not target:
        return
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for key, value in values.items():
            handle.write(f"{key}={value}\n")


def github_api_request(
    method: str,
    url: str,
    token: str,
    payload: dict[str, Any] | None = None,
) -> Any:
    """Perform an authenticated GitHub REST API request using stdlib ``urllib``."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "User-Agent": "brain-plot-blind-review-governance",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"GitHub API {method} {url} failed ({exc.code}): {detail}") from exc


def fetch_pr_comments(
    repo: str,
    pr_number: int,
    token: str,
    api_base: str = "https://api.github.com",
) -> list[dict[str, Any]]:
    """Fetch all issue/PR comments via paginated GitHub REST API calls."""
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
