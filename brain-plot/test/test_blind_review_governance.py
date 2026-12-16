"""Unit tests for the non-blocking blind review bundle workflow and script."""

from __future__ import annotations

import hashlib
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


def _init_sample_repo(tmp_path: Path, *, include_safety_net: bool = False) -> tuple[Path, str, str]:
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
    files_to_add = ["module.py"]

    if include_safety_net:
        (repo / "test").mkdir()
        (repo / "test" / "test_module.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
        (repo / ".github" / "workflows").mkdir(parents=True)
        (repo / ".github" / "workflows" / "ci.yml").write_text("name: ci\n", encoding="utf-8")
        (repo / ".githooks").mkdir()
        (repo / ".githooks" / "pre-commit").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        (repo / "pyproject.toml").write_text("[tool.ruff]\nline-length = 120\n", encoding="utf-8")
        files_to_add.extend(
            [
                "test/test_module.py",
                ".github/workflows/ci.yml",
                ".githooks/pre-commit",
                "pyproject.toml",
            ]
        )

    _git(repo, "add", *files_to_add)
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


def test_bundle_generation_determinism_and_source_preservation(tmp_path: Path) -> None:
    repo, base_sha, head_sha = _init_sample_repo(tmp_path)
    out1 = tmp_path / "bundle1"
    out2 = tmp_path / "bundle2"

    title = (
        "feat: compute mean ERP from stitch/feat/demo "
        "by @alicedev (alice@personal.example.com) "
        "*Automated PR from [Stitch Loop](https://example.com/loop/123).*"
    )
    body = (
        "## Change Scope\n"
        "- Updated `compute_erp` with `@dataclass` support.\n"
        "- Reviewed with @reviewer and claude/work-branch (bob@personal.example.com).\n"
        "Co-Authored-By: Bob Helper <bob@personal.example.com>\n"
        "\n"
        "---\n"
        "*Automated PR from [Stitch Loop](https://example.com/loop/123).*\n"
    )
    m1 = bundle_mod.build_bundle(
        repo_dir=repo,
        base_ref=base_sha,
        head_ref=head_sha,
        output_dir=out1,
        pr_title=title,
        pr_body=body,
    )
    m2 = bundle_mod.build_bundle(
        repo_dir=repo,
        base_ref=base_sha,
        head_ref=head_sha,
        output_dir=out2,
        pr_title=title,
        pr_body=body,
    )

    assert m1 == m2
    assert m1["base_sha"] == base_sha
    assert m1["head_sha"] == head_sha
    assert m1["files_changed"] == 1
    assert m1["insertions"] == 3
    assert m1["deletions"] == 1
    assert m1["safety_net_files"] == []

    diff_bytes = (out1 / "diff.patch").read_bytes()
    packet_bytes = (out1 / "packet.md").read_bytes()
    assert diff_bytes == (out2 / "diff.patch").read_bytes()
    assert packet_bytes == (out2 / "packet.md").read_bytes()
    assert m1["diff_sha256"] == hashlib.sha256(diff_bytes).hexdigest()
    assert m1["packet_sha256"] == hashlib.sha256(packet_bytes).hexdigest()

    diff_text = diff_bytes.decode("utf-8")
    packet_text = packet_bytes.decode("utf-8")
    combined = diff_text + "\n" + packet_text

    assert "feat: compute mean ERP" in packet_text
    assert "`@dataclass`" in packet_text
    assert "None detected." in packet_text

    for forbidden in (
        "Alice Example",
        "Stitch Bot",
        "alice@personal.example.com",
        "bob@personal.example.com",
        "@alicedev",
        "@reviewer",
        "Co-Authored-By:",
        "stitch/",
        "claude/",
        "Automated PR from",
        "Stitch Loop",
        "https://example.com/loop/123",
    ):
        assert forbidden not in combined

    # Source code identifiers and copyright/license headers inside diff hunks stay intact.
    assert "Copyright (c) 2026 BrainPlot Contributors" in diff_text
    assert "SPDX-License-Identifier: MIT" in diff_text
    assert "def compute_erp(values):" in diff_text


def test_safety_net_and_infrastructure_file_detection(tmp_path: Path) -> None:
    repo, base_sha, head_sha = _init_sample_repo(tmp_path, include_safety_net=True)
    out_dir = tmp_path / "bundle"

    manifest = bundle_mod.build_bundle(
        repo_dir=repo,
        base_ref=base_sha,
        head_ref=head_sha,
        output_dir=out_dir,
        pr_title="chore: update tests and ci",
    )

    expected_safety_net = [
        ".githooks/pre-commit",
        ".github/workflows/ci.yml",
        "pyproject.toml",
        "test/test_module.py",
    ]
    assert manifest["safety_net_files"] == expected_safety_net
    assert manifest["files_changed"] == 5

    packet_text = (out_dir / "packet.md").read_text(encoding="utf-8")
    assert "## 2. Safety-Net & Infrastructure Touches" in packet_text
    assert "**Tests (1)**: `test/test_module.py`" in packet_text
    assert "**CI Workflows (1)**: `.github/workflows/ci.yml`" in packet_text
    assert "**Git Hooks (1)**: `.githooks/pre-commit`" in packet_text
    assert "**Lint / Build Configs (1)**: `pyproject.toml`" in packet_text


def test_main_exits_zero_on_stitch_branch_bot_footer_and_author_identity(tmp_path: Path, monkeypatch) -> None:
    repo, base_sha, head_sha = _init_sample_repo(tmp_path)
    event_file = tmp_path / "event.json"
    event_file.write_text(
        json.dumps(
            {
                "pull_request": {
                    "title": "feat: compute mean ERP for stitch/feat/demo",
                    "body": (
                        "Summary by @google-labs-stitch (bot@example.com).\n\n"
                        "---\n"
                        "*Automated PR from [Stitch Loop](https://example.com/loop/42).*\n"
                    ),
                    "user": {"login": "google-labs-stitch[bot]"},
                    "base": {"sha": base_sha},
                    "head": {"sha": head_sha, "ref": "stitch/feat/secret-agent-branch"},
                }
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    summary_file = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))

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
    assert rc == 0
    packet_text = (out_dir / "packet.md").read_text(encoding="utf-8")
    assert "Stitch Loop" not in packet_text
    assert "bot@example.com" not in packet_text
    assert "@google-labs-stitch" not in packet_text
    assert "stitch/feat/demo" not in packet_text
    assert (out_dir / "manifest.json").is_file()
    assert "Diff SHA-256" in summary_file.read_text(encoding="utf-8")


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


def test_workflow_template_and_cleanup_sanity() -> None:
    # Deleted bureaucracy files must not exist.
    for removed in (
        ".github/workflows/pr-metadata-lint.yml",
        ".github/workflows/review-signoff.yml",
        ".github/workflows/blind-review-override.yml",
        ".github/rulesets/main-blind-review.json",
        "scripts/check_pr_metadata.py",
        "scripts/check_review_signoff.py",
        "scripts/check_hotfix_override.py",
        "scripts/setup_github_blind_review.sh",
        "scripts/_blind_review_common.py",
    ):
        assert not (REPO_ROOT / removed).exists(), f"{removed} should be removed"

    workflow_text = (REPO_ROOT / ".github" / "workflows" / "blind-review-bundle.yml").read_text(encoding="utf-8")
    assert "contents: read" in workflow_text
    assert "branches: [main]" in workflow_text
    assert "scripts/build_blind_review_bundle.py" in workflow_text
    assert "blind-review-bundle" in workflow_text
    assert "bypassed" not in workflow_text

    template_text = (REPO_ROOT / ".github" / "pull_request_template.md").read_text(encoding="utf-8")
    assert "## Change Scope" in template_text
    assert "## Verification" in template_text
    assert "## Risk Notes" in template_text
    assert "Override-Reason" not in template_text
    assert "Blind-Review Checklist" not in template_text


def test_main_returns_nonzero_on_invalid_refs_and_validate_bundle_catches_tampering(tmp_path: Path) -> None:
    repo, base_sha, head_sha = _init_sample_repo(tmp_path)
    out_dir = tmp_path / "out_bad"

    # Invalid base/head ref must return non-zero
    rc_bad_ref = bundle_mod.main(
        [
            "--repo-dir",
            str(repo),
            "--base",
            "refs/does/not/exist",
            "--head",
            head_sha,
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc_bad_ref != 0

    # Non-existent repo directory must return non-zero
    rc_bad_dir = bundle_mod.main(
        [
            "--repo-dir",
            str(tmp_path / "no_such_repo"),
            "--base",
            base_sha,
            "--head",
            head_sha,
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc_bad_dir != 0

    # Valid bundle passes validate_bundle(); tampered diff fails validate_bundle()
    good_dir = tmp_path / "out_good"
    manifest = bundle_mod.build_bundle(
        repo_dir=repo,
        base_ref=base_sha,
        head_ref=head_sha,
        output_dir=good_dir,
        pr_title="test",
    )
    assert bundle_mod.validate_bundle(good_dir, manifest) == []

    (good_dir / "diff.patch").write_text("tampered\n", encoding="utf-8")
    errs = bundle_mod.validate_bundle(good_dir, manifest)
    assert any("SHA-256 mismatch" in e for e in errs), errs
