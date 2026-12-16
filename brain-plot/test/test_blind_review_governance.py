"""Unit tests for blind PR review governance scripts.

Covers:
  1. scripts/build_blind_review_bundle.py
  2. scripts/check_hotfix_override.py
  3. .github/rulesets/main-blind-review.json, workflows, template, and policy docs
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

import _blind_review_common as common_mod  # noqa: E402
import build_blind_review_bundle as bundle_mod  # noqa: E402
import check_hotfix_override as override_mod  # noqa: E402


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
        "by @alicedev (alice@personal.example.com) "
        "*Automated PR from [Stitch Loop](https://example.com/loop/123).*"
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

    # Neutralized title text must be preserved in packet.md while identifying metadata is stripped.
    assert "feat: compute mean ERP" in packet_text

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
        "Automated PR from",
        "Stitch Loop",
        "https://example.com/loop/123",
    ):
        assert forbidden not in combined

    # Source code identifiers and copyright/license headers inside diff lines stay intact.
    assert "Copyright (c) 2026 BrainPlot Contributors" in diff_text
    assert "SPDX-License-Identifier: MIT" in diff_text
    assert "def compute_erp(values):" in diff_text


def test_bundle_strips_and_detects_markdown_linked_bot_footers() -> None:
    stitch_footer = "*Automated PR from [Stitch Loop](https://example.com/loop/123).*"
    claude_footer = "Generated with [Claude Code](https://example.com)"

    sanitized_inline = bundle_mod.sanitize_prose(f"feat: clean title {stitch_footer}")
    assert "feat: clean title" in sanitized_inline
    assert "Stitch Loop" not in sanitized_inline
    assert "example.com" not in sanitized_inline

    sanitized_claude = bundle_mod.sanitize_prose(f"fix: adjust plot {claude_footer}")
    assert "fix: adjust plot" in sanitized_claude
    assert "Claude Code" not in sanitized_claude
    assert "example.com" not in sanitized_claude

    # Footer-only lines are dropped completely.
    assert bundle_mod.sanitize_prose(stitch_footer) == ""
    assert bundle_mod.sanitize_prose(claude_footer) == ""

    # Leak scanner flags both Markdown-linked footers if they appear in packet.md.
    findings_stitch = bundle_mod.scan_bundle_for_leaks("", f"# Blind Review Packet\n{stitch_footer}\n")
    assert any("bot attribution footer" in f.lower() for f in findings_stitch)

    findings_claude = bundle_mod.scan_bundle_for_leaks("", f"# Blind Review Packet\n{claude_footer}\n")
    assert any("bot attribution footer" in f.lower() for f in findings_claude)


def test_bundle_main_wires_pr_author_forbidden_identity(tmp_path: Path, monkeypatch) -> None:
    repo, base_sha, head_sha = _init_sample_repo(tmp_path)
    event_file = tmp_path / "event.json"
    event_file.write_text(
        json.dumps(
            {
                "pull_request": {
                    "title": "feat: compute mean ERP for secretauthor99",
                    "body": "",
                    "labels": [],
                    "user": {"login": "secretauthor99"},
                    "base": {"sha": base_sha},
                    "head": {"sha": head_sha},
                }
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "bundle_out"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output.txt"))

    rc = bundle_mod.main(
        [
            "--repo-dir",
            str(repo),
            "--event-path",
            str(event_file),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 1
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["leak_check_status"] == "failed"
    assert any("secretauthor99" in finding for finding in manifest["leak_findings"])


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
# 2. Repo-Local Hotfix Override Workflow & Audit Boundary Policy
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


def test_extract_override_reason_rejects_angle_bracket_placeholders() -> None:
    assert common_mod.extract_override_reason("Override-Reason: <concise incident justification>") is None
    assert common_mod.extract_override_reason("Override-Reason: <reason>") is None
    assert common_mod.extract_override_reason("Override-Reason: <anything here>") is None
    assert (
        common_mod.extract_override_reason("Override-Reason: Urgent production fix for incident #42")
        == "Urgent production fix for incident #42"
    )


def test_hotfix_override_audit_comment_escapes_pipes_in_reason() -> None:
    comment_body, _ = override_mod.format_audit_comment(
        label="hotfix",
        actor="oncall-maintainer",
        timestamp_utc="2026-12-16T01:00:00Z",
        head_sha="deadbeef1234",
        reason="Fix A | B regression in pipeline",
    )
    assert r"| **Override-Reason** | Fix A \| B regression in pipeline |" in comment_body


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


def test_post_audit_comment_paginates_past_100_comments(monkeypatch) -> None:
    comment_body, marker = override_mod.format_audit_comment(
        label="hotfix",
        actor="oncall-maintainer",
        timestamp_utc="2026-12-16T01:00:00Z",
        head_sha="deadbeef1234",
        reason="Restore release",
    )
    page1 = [{"id": idx, "body": f"Regular comment {idx}"} for idx in range(1, 101)]
    page2 = [{"id": 101, "body": comment_body}]
    calls: list[tuple[str, str, dict | None]] = []

    def fake_api(method: str, url: str, token: str, payload: dict | None = None):
        calls.append((method, url, payload))
        if method == "GET" and url.endswith("&page=1"):
            return page1
        if method == "GET" and url.endswith("&page=2"):
            return page2
        return {"id": 102}

    monkeypatch.setattr(common_mod, "github_api_request", fake_api)
    monkeypatch.setattr(override_mod, "github_api_request", fake_api)

    posted = override_mod.post_audit_comment(
        repo="owner/repo",
        pr_number=6,
        token="tok",
        body=comment_body,
        dedupe_marker=marker,
    )
    assert posted is False
    assert any(method == "GET" and "page=2" in url for method, url, _ in calls)
    assert not any(method == "POST" for method, _, _ in calls)


def test_ruleset_workflows_template_and_policy_consistency() -> None:
    ruleset_path = REPO_ROOT / ".github" / "rulesets" / "main-blind-review.json"
    ruleset = json.loads(ruleset_path.read_text(encoding="utf-8"))
    assert ruleset["conditions"]["ref_name"]["include"] == ["refs/heads/main"]
    pr_rule = next(r for r in ruleset["rules"] if r["type"] == "pull_request")
    assert pr_rule["parameters"]["required_approving_review_count"] == 0
    status_rule = next(r for r in ruleset["rules"] if r["type"] == "required_status_checks")
    contexts = {c["context"] for c in status_rule["parameters"]["required_status_checks"]}
    assert contexts == {
        "blind-review-bundle",
        "blind-review-override",
        "lint",
        "linux (3.10, true)",
        "linux (3.12, false)",
        "synthetic-regressions",
        "windows-conda",
    }
    assert "review-signoff" not in contexts
    assert "pr-metadata-lint" not in contexts

    # Blocking gates must be absent while non-blocking bundle & override audit remain.
    assert not (REPO_ROOT / ".github" / "workflows" / "pr-metadata-lint.yml").exists()
    assert not (REPO_ROOT / ".github" / "workflows" / "review-signoff.yml").exists()
    assert not (REPO_ROOT / "scripts" / "check_pr_metadata.py").exists()
    assert not (REPO_ROOT / "scripts" / "check_review_signoff.py").exists()
    assert (REPO_ROOT / ".github" / "workflows" / "blind-review-bundle.yml").is_file()
    assert (REPO_ROOT / ".github" / "workflows" / "blind-review-override.yml").is_file()

    template = (REPO_ROOT / ".github" / "pull_request_template.md").read_text(encoding="utf-8")
    assert "Override-Reason:" in template
    assert "Blind-Review Checklist" in template
    assert "pr-metadata-lint" not in template

    policy = (REPO_ROOT / "docs" / "BLIND_REVIEW_POLICY.md").read_text(encoding="utf-8")
    assert "brainplot-package.yml" in policy
    assert "setup_github_blind_review.sh" in policy
    assert "required_approving_review_count: 0" in policy
    assert "pr-metadata-lint" not in policy
    assert "review-signoff" not in policy
