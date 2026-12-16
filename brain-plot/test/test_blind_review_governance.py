"""Unit tests for blind PR review governance scripts.

Covers:
  1. scripts/build_blind_review_bundle.py
  2. scripts/check_review_signoff.py
  3. scripts/check_pr_metadata.py
  4. scripts/check_hotfix_override.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_blind_review_bundle as bundle_mod  # noqa: E402
import check_hotfix_override as override_mod  # noqa: E402
import check_pr_metadata as metadata_mod  # noqa: E402
import check_review_signoff as signoff_mod  # noqa: E402


def _git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        env=merged_env,
    )
    return proc.stdout.strip()


def _init_sample_repo(tmp_path: Path) -> tuple[Path, str, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Alice Example")
    _git(repo, "config", "user.email", "alice@personal.example.com")

    src = repo / "module.py"
    src.write_text(
        "# Copyright (c) 2026 BrainPlot Contributors\n"
        "# SPDX-License-Identifier: MIT\n"
        "def compute_erp(values):\n"
        "    return sum(values)\n",
        encoding="utf-8",
    )
    _git(repo, "add", "module.py")
    _git(repo, "commit", "-m", "Initial commit")
    base_sha = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "-b", "stitch/feat/secret-agent-branch")
    src.write_text(
        "# Copyright (c) 2026 BrainPlot Contributors\n"
        "# SPDX-License-Identifier: MIT\n"
        "def compute_erp(values):\n"
        "    if not values:\n"
        "        return 0.0\n"
        "    return sum(values) / len(values)\n",
        encoding="utf-8",
    )
    _git(repo, "add", "module.py")
    _git(
        repo,
        "commit",
        "-m",
        "feat: compute mean ERP\n\nCo-Authored-By: Bob Helper <bob@personal.example.com>",
        env={
            "GIT_AUTHOR_NAME": "Alice Example",
            "GIT_AUTHOR_EMAIL": "alice@personal.example.com",
            "GIT_COMMITTER_NAME": "Stitch Bot",
            "GIT_COMMITTER_EMAIL": "bot@stitch.example.com",
        },
    )
    head_sha = _git(repo, "rev-parse", "HEAD")
    return repo, base_sha, head_sha


# ---------------------------------------------------------------------------
# 1. Anonymized Pre-Merge Review Bundle
# ---------------------------------------------------------------------------


def test_bundle_generation_determinism_and_source_preservation(tmp_path: Path) -> None:
    repo, base_sha, head_sha = _init_sample_repo(tmp_path)
    out1 = tmp_path / "bundle1"
    out2 = tmp_path / "bundle2"

    title = (
        "feat: compute mean ERP from stitch/feat/demo and claude/work "
        "by @alicedev (alice@personal.example.com) *Automated PR from Stitch Loop*"
    )
    m1 = bundle_mod.build_bundle(
        repo_dir=repo,
        base_ref=base_sha,
        head_ref=head_sha,
        output_dir=out1,
        pr_title=title,
    )
    m2 = bundle_mod.build_bundle(
        repo_dir=repo,
        base_ref=base_sha,
        head_ref=head_sha,
        output_dir=out2,
        pr_title=title,
    )

    assert m1["leak_check_status"] == "passed"
    assert m1["file_count"] == 1
    assert m1["base_sha"] == base_sha
    assert m1["head_sha"] == head_sha

    diff1 = (out1 / "diff.patch").read_bytes()
    diff2 = (out2 / "diff.patch").read_bytes()
    assert diff1 == diff2
    assert m1["diff_sha256"] == m2["diff_sha256"]

    diff_text = diff1.decode("utf-8")
    packet_text = (out1 / "packet.md").read_text(encoding="utf-8")
    combined = diff_text + "\n" + packet_text

    # Identifying metadata must not appear in generated bundle files.
    for forbidden in (
        "Alice Example",
        "Stitch Bot",
        "alice@personal.example.com",
        "bob@personal.example.com",
        "@alicedev",
        "Co-Authored-By:",
        "stitch/",
        "claude/",
        "Automated PR from Stitch Loop",
    ):
        assert forbidden not in combined

    # Source code identifiers and copyright/license headers inside diff lines stay intact.
    assert "Copyright (c) 2026 BrainPlot Contributors" in diff_text
    assert "SPDX-License-Identifier: MIT" in diff_text
    assert "def compute_erp(values):" in diff_text


def test_sanitize_diff_strips_commit_headers_only() -> None:
    raw_patch = (
        "From 1234567890abcdef Mon Sep 17 00:00:00 2001\n"
        "From: Alice Example <alice@personal.example.com>\n"
        "Date: Tue, 16 Dec 2026 00:00:00 +0000\n"
        "Subject: [PATCH] update helper\n"
        "Co-Authored-By: Bob <bob@personal.example.com>\n"
        "\n"
        "diff --git a/foo.py b/foo.py\n"
        "--- a/foo.py\n"
        "+++ b/foo.py\n"
        "@@ -1,2 +1,3 @@\n"
        " # Copyright (c) 2026 BrainPlot Contributors\n"
        "+def helper_identifier():\n"
        "+    return 42\n"
    )
    sanitized = bundle_mod.sanitize_diff_text(raw_patch)
    assert "Alice Example" not in sanitized
    assert "alice@personal.example.com" not in sanitized
    assert "Co-Authored-By:" not in sanitized
    assert "# Copyright (c) 2026 BrainPlot Contributors" in sanitized
    assert "+def helper_identifier():" in sanitized


def test_leak_scanner_fails_on_leaked_artifacts() -> None:
    leaked_diff = (
        "From: Alice <alice@personal.example.com>\n"
        "Co-Authored-By: Bob <bob@personal.example.com>\n"
        "diff --git a/a.py b/a.py\n"
        "@@ -1 +1 @@\n"
        "+x = 1\n"
    )
    leaked_packet = (
        "# Blind Review Packet\n- Authored by @alicedev on stitch/feat/demo\n*Automated PR from Stitch Loop*\n"
    )
    findings = bundle_mod.scan_bundle_for_leaks(leaked_diff, leaked_packet)
    assert any("email" in f.lower() for f in findings)
    assert any("co-authored-by" in f.lower() for f in findings)
    assert any("handle" in f.lower() for f in findings)
    assert any("stitch/" in f.lower() for f in findings)
    assert any("bot attribution footer" in f.lower() for f in findings)


def test_bundle_hotfix_bypass_requires_override_reason(tmp_path: Path, monkeypatch) -> None:
    summary_file = tmp_path / "summary.md"
    output_file = tmp_path / "github_output.txt"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output_file))

    # Missing Override-Reason fails.
    rc_fail = bundle_mod.main(
        [
            "--repo-dir",
            str(tmp_path),
            "--label",
            "emergency-hotfix",
            "--body",
            "Urgent fix without reason line",
        ]
    )
    assert rc_fail == 1

    # Valid Override-Reason bypasses and exits 0.
    rc_ok = bundle_mod.main(
        [
            "--repo-dir",
            str(tmp_path),
            "--label",
            "hotfix",
            "--body",
            "Override-Reason: Production crash in ERP loader",
        ]
    )
    assert rc_ok == 0
    assert "Production crash in ERP loader" in summary_file.read_text(encoding="utf-8")
    assert "bypassed=true" in output_file.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. Portable CI Review Sign-Off Gate
# ---------------------------------------------------------------------------


def test_review_signoff_zero_approvals_fails() -> None:
    res = signoff_mod.evaluate_review_signoff(
        reviews=[],
        head_sha="aaa111",
        pr_author="author_user",
        labels=[],
        pr_body="",
    )
    assert res["passed"] is False
    assert res["status"] == "missing_approval"


def test_review_signoff_self_approval_fails() -> None:
    res = signoff_mod.evaluate_review_signoff(
        reviews=[{"user": {"login": "author_user"}, "state": "APPROVED", "commit_id": "aaa111"}],
        head_sha="aaa111",
        pr_author="author_user",
        labels=[],
        pr_body="",
    )
    assert res["passed"] is False
    assert "self-approval" in res["message"].lower()


def test_review_signoff_stale_approval_fails() -> None:
    res = signoff_mod.evaluate_review_signoff(
        reviews=[{"user": {"login": "reviewer_a"}, "state": "APPROVED", "commit_id": "old000"}],
        head_sha="new111",
        pr_author="author_user",
        labels=[],
        pr_body="",
    )
    assert res["passed"] is False
    assert res["stale_approvals"] == 1
    assert "stale" in res["message"].lower()


def test_review_signoff_non_author_current_approval_passes() -> None:
    res = signoff_mod.evaluate_review_signoff(
        reviews=[{"user": {"login": "reviewer_a"}, "state": "APPROVED", "commit_id": "head222"}],
        head_sha="head222",
        pr_author="author_user",
        labels=[],
        pr_body="",
    )
    assert res["passed"] is True
    assert res["status"] == "approved"
    assert "reviewer_a" not in res["message"]
    assert "author_user" not in res["message"]


def test_review_signoff_changes_requested_and_dismissed_handling() -> None:
    # Approved then CHANGES_REQUESTED by same reviewer -> fails.
    res_cr = signoff_mod.evaluate_review_signoff(
        reviews=[
            {"user": {"login": "reviewer_a"}, "state": "APPROVED", "commit_id": "head222"},
            {"user": {"login": "reviewer_a"}, "state": "CHANGES_REQUESTED", "commit_id": "head222"},
        ],
        head_sha="head222",
        pr_author="author_user",
        labels=[],
        pr_body="",
    )
    assert res_cr["passed"] is False
    assert res_cr["status"] == "changes_requested"

    # Approved then DISMISSED -> fails.
    res_dismissed = signoff_mod.evaluate_review_signoff(
        reviews=[
            {"user": {"login": "reviewer_a"}, "state": "APPROVED", "commit_id": "head222"},
            {"user": {"login": "reviewer_a"}, "state": "DISMISSED", "commit_id": "head222"},
        ],
        head_sha="head222",
        pr_author="author_user",
        labels=[],
        pr_body="",
    )
    assert res_dismissed["passed"] is False

    # CHANGES_REQUESTED later superseded by APPROVED on head SHA -> passes.
    res_resolved = signoff_mod.evaluate_review_signoff(
        reviews=[
            {"user": {"login": "reviewer_a"}, "state": "CHANGES_REQUESTED", "commit_id": "old111"},
            {"user": {"login": "reviewer_a"}, "state": "APPROVED", "commit_id": "head222"},
        ],
        head_sha="head222",
        pr_author="author_user",
        labels=[],
        pr_body="",
    )
    assert res_resolved["passed"] is True


def test_review_signoff_emergency_override() -> None:
    res_missing = signoff_mod.evaluate_review_signoff(
        reviews=[],
        head_sha="head222",
        pr_author="author_user",
        labels=[{"name": "emergency-override"}],
        pr_body="No reason provided",
    )
    assert res_missing["passed"] is False
    assert res_missing["status"] == "override_missing_reason"

    res_ok = signoff_mod.evaluate_review_signoff(
        reviews=[],
        head_sha="head222",
        pr_author="author_user",
        labels=[{"name": "emergency-override"}],
        pr_body="Override-Reason: Critical security patch",
    )
    assert res_ok["passed"] is True
    assert res_ok["status"] == "override"

    comment = signoff_mod.format_override_status_comment(
        label=res_ok["override_label"],
        head_sha="head222",
        reason=res_ok["override_reason"],
        timestamp_utc="2026-12-16T00:00:00Z",
    )
    assert signoff_mod.SIGN_OFF_OVERRIDE_MARKER in comment
    assert "Critical security patch" in comment
    assert "author_user" not in comment


# ---------------------------------------------------------------------------
# 3. Neutral PR Template & Pre-Merge Metadata Leak Lint
# ---------------------------------------------------------------------------


def test_pr_metadata_neutral_prefixes_pass() -> None:
    for prefix in ("feat/", "fix/", "chore/", "refactor/", "docs/", "perf/", "test/"):
        res = metadata_mod.evaluate_pr_metadata(
            branch_name=f"{prefix}clean-change",
            pr_title="Add neutral test helper",
            pr_body="## Change Scope\nUses `@dataclass` and `foo@bar.com` inside code spans.\n",
            commit_messages=["feat: add neutral test helper"],
            labels=[],
        )
        assert res["passed"] is True, f"Expected {prefix} to pass, got {res['violations']}"


def test_pr_metadata_identifying_prefixes_fail() -> None:
    for prefix in ("stitch/", "claude/", "antigravity/", "cloud/"):
        res = metadata_mod.evaluate_pr_metadata(
            branch_name=f"{prefix}some-task",
            pr_title="Neutral title",
            pr_body="Neutral body",
            commit_messages=["feat: clean commit"],
            labels=[],
        )
        assert res["passed"] is False
        assert any(prefix in v for v in res["violations"])


def test_pr_metadata_detects_footer_handle_email_and_co_authored_by() -> None:
    res = metadata_mod.evaluate_pr_metadata(
        branch_name="feat/clean-branch",
        pr_title="Update pipeline by @alicedev",
        pr_body=("Contact alice@personal.example.com for details.\n\n*Automated PR from Stitch Loop*\n"),
        commit_messages=[
            "fix: patch parser\n\nCo-Authored-By: Bob <bob@personal.example.com>",
        ],
        labels=[],
    )
    assert res["passed"] is False
    joined = "\n".join(res["violations"])
    assert "bot attribution footer" in joined
    assert "@alicedev" in joined
    assert "alice@personal.example.com" in joined
    assert "Co-Authored-By:" in joined
    assert "bob@personal.example.com" in joined


def test_pr_metadata_override_label_with_reason_passes() -> None:
    res = metadata_mod.evaluate_pr_metadata(
        branch_name="stitch/hotfix-urgent",
        pr_title="Urgent fix *Automated PR from Stitch Loop*",
        pr_body="Override-Reason: Emergency outage mitigation\n",
        commit_messages=["fix: urgent\n\nCo-Authored-By: Dev <dev@example.com>"],
        labels=["hotfix-override"],
    )
    assert res["passed"] is True
    assert res["bypassed"] is True


# ---------------------------------------------------------------------------
# 4. Repo-Local Hotfix Override Workflow & Audit Boundary Policy
# ---------------------------------------------------------------------------


def test_hotfix_override_no_label_passes() -> None:
    res = override_mod.evaluate_hotfix_override(labels=[], pr_body="Normal PR body")
    assert res["passed"] is True
    assert res["override_active"] is False


def test_hotfix_override_missing_reason_fails() -> None:
    res = override_mod.evaluate_hotfix_override(
        labels=[{"name": "hotfix"}],
        pr_body="## Change Scope\nFix bug\n<!-- Override-Reason: placeholder -->",
    )
    assert res["passed"] is False
    assert res["override_active"] is True
    assert "Override-Reason:" in res["message"]


def test_hotfix_override_valid_reason_passes_and_deduplicates_audit_comment() -> None:
    res = override_mod.evaluate_hotfix_override(
        labels=[{"name": "emergency-override"}],
        pr_body="## Emergency Override\nOverride-Reason: Restore broken release build\n",
    )
    assert res["passed"] is True
    assert res["override_active"] is True
    assert res["reason"] == "Restore broken release build"

    comment_body, marker = override_mod.format_audit_comment(
        label=res["label"],
        actor="oncall-maintainer",
        timestamp_utc="2026-12-16T01:00:00Z",
        head_sha="deadbeef1234",
        reason=res["reason"],
    )
    assert marker in comment_body
    assert "emergency-override" in comment_body
    assert "oncall-maintainer" in comment_body
    assert "2026-12-16T01:00:00Z" in comment_body
    assert "deadbeef1234" in comment_body
    assert "Restore broken release build" in comment_body

    # First post should proceed; identical (head_sha, label, reason) should be skipped.
    assert override_mod.should_post_audit_comment([], marker) is True
    assert override_mod.should_post_audit_comment([{"body": comment_body}], marker) is False

    # Different head_sha produces a distinct marker so append-only comment is posted.
    _, new_marker = override_mod.format_audit_comment(
        label=res["label"],
        actor="oncall-maintainer",
        timestamp_utc="2026-12-16T01:05:00Z",
        head_sha="cafebabe5678",
        reason=res["reason"],
    )
    assert override_mod.should_post_audit_comment([{"body": comment_body}], new_marker) is True


def test_ruleset_json_and_template_exist() -> None:
    ruleset_path = REPO_ROOT / ".github" / "rulesets" / "main-blind-review.json"
    ruleset = json.loads(ruleset_path.read_text(encoding="utf-8"))
    assert ruleset["conditions"]["ref_name"]["include"] == ["refs/heads/main"]
    status_rule = next(r for r in ruleset["rules"] if r["type"] == "required_status_checks")
    contexts = {c["context"] for c in status_rule["parameters"]["required_status_checks"]}
    assert {
        "review-signoff",
        "pr-metadata-lint",
        "blind-review-bundle",
        "blind-review-override",
        "lint",
        "synthetic-regressions",
        "windows-conda",
    }.issubset(contexts)

    template = (REPO_ROOT / ".github" / "pull_request_template.md").read_text(encoding="utf-8")
    assert "Override-Reason:" in template
    assert "Blind-Review Checklist" in template

    policy = (REPO_ROOT / "docs" / "BLIND_REVIEW_POLICY.md").read_text(encoding="utf-8")
    assert "brainplot-package.yml" in policy
    assert "setup_github_blind_review.sh" in policy
