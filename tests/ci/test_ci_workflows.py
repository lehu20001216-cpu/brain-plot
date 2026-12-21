"""Regression tests for GitHub Actions workflow Node 24 pins and windows-conda alignment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
PACKAGE_WORKFLOW = WORKFLOWS_DIR / "brainplot-package.yml"
BLIND_REVIEW_WORKFLOW = WORKFLOWS_DIR / "blind-review-bundle.yml"

EXPECTED_ACTION_VERSIONS: dict[str, str] = {
    "actions/checkout": "v7",
    "actions/setup-python": "v7",
    "actions/cache": "v6",
    "actions/upload-artifact": "v7",
    "conda-incubator/setup-miniconda": "v4",
}

DEPRECATED_NODE20_PINS: frozenset[str] = frozenset(
    {
        "actions/checkout@v4",
        "actions/setup-python@v5",
        "actions/cache@v4",
        "actions/upload-artifact@v4",
        "conda-incubator/setup-miniconda@v3",
    }
)


def _strip_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _split_key_value(text: str) -> tuple[str, str] | None:
    """Split a YAML ``key: value`` line, ignoring colons inside quotes or ``${{ ... }}``."""
    in_single = False
    in_double = False
    expr_depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if text[i : i + 3] == "${{":
                expr_depth += 1
                i += 3
                continue
            if expr_depth > 0 and text[i : i + 2] == "}}":
                expr_depth -= 1
                i += 2
                continue
            if expr_depth == 0 and ch == ":" and (i + 1 == len(text) or text[i + 1] == " "):
                return text[:i].strip(), text[i + 1 :].strip()
        i += 1
    return None


def _parse_workflow_jobs(yaml_text: str) -> dict[str, dict[str, Any]]:
    """Parse ``jobs.<job>.steps`` from a GitHub Actions workflow YAML without third-party deps."""
    lines = yaml_text.splitlines()
    n = len(lines)
    jobs: dict[str, dict[str, Any]] = {}

    # Locate top-level ``jobs:`` section.
    idx = 0
    while idx < n:
        raw = lines[idx]
        if raw.strip() == "jobs:" and len(raw) - len(raw.lstrip(" ")) == 0:
            idx += 1
            break
        idx += 1

    def _next_meaningful(pos: int) -> int:
        while pos < n:
            stripped = lines[pos].strip()
            if stripped and not stripped.startswith("#"):
                return pos
            pos += 1
        return n

    def _collect_block_scalar(pos: int, parent_indent: int) -> tuple[str, int]:
        block_lines: list[str] = []
        block_indent: int | None = None
        while pos < n:
            raw_line = lines[pos]
            if not raw_line.strip():
                block_lines.append("")
                pos += 1
                continue
            indent = len(raw_line) - len(raw_line.lstrip(" "))
            if indent <= parent_indent:
                break
            if block_indent is None:
                block_indent = indent
            block_lines.append(raw_line[block_indent:])
            pos += 1
        return "\n".join(block_lines).strip(), pos

    def _parse_mapping(pos: int, min_indent: int) -> tuple[dict[str, Any], int]:
        mapping: dict[str, Any] = {}
        while True:
            pos = _next_meaningful(pos)
            if pos >= n:
                break
            raw_line = lines[pos]
            indent = len(raw_line) - len(raw_line.lstrip(" "))
            if indent < min_indent:
                break
            stripped = raw_line.strip()
            if stripped.startswith("- "):
                break
            kv = _split_key_value(stripped)
            if kv is None:
                pos += 1
                continue
            key, val = kv
            pos += 1
            if val in {"|", "|-", ">", ">-"}:
                mapping[key], pos = _collect_block_scalar(pos, indent)
            elif val == "":
                next_pos = _next_meaningful(pos)
                if next_pos < n:
                    next_indent = len(lines[next_pos]) - len(lines[next_pos].lstrip(" "))
                    if next_indent > indent and not lines[next_pos].strip().startswith("- "):
                        mapping[key], pos = _parse_mapping(next_pos, next_indent)
                        continue
                mapping[key] = ""
            else:
                mapping[key] = _strip_quotes(val)
        return mapping, pos

    def _parse_steps(pos: int, steps_indent: int) -> tuple[list[dict[str, Any]], int]:
        steps: list[dict[str, Any]] = []
        while True:
            pos = _next_meaningful(pos)
            if pos >= n:
                break
            raw_line = lines[pos]
            indent = len(raw_line) - len(raw_line.lstrip(" "))
            if indent <= steps_indent:
                break
            stripped = raw_line.strip()
            if not stripped.startswith("- "):
                pos += 1
                continue
            step: dict[str, Any] = {}
            item_indent = indent
            first_kv = _split_key_value(stripped[2:])
            pos += 1
            if first_kv is not None:
                k, v = first_kv
                if v in {"|", "|-", ">", ">-"}:
                    step[k], pos = _collect_block_scalar(pos, item_indent)
                elif v == "":
                    next_pos = _next_meaningful(pos)
                    if next_pos < n:
                        next_indent = len(lines[next_pos]) - len(lines[next_pos].lstrip(" "))
                        if next_indent > item_indent:
                            step[k], pos = _parse_mapping(next_pos, next_indent)
                else:
                    step[k] = _strip_quotes(v)

            while True:
                pos = _next_meaningful(pos)
                if pos >= n:
                    break
                cur_line = lines[pos]
                cur_indent = len(cur_line) - len(cur_line.lstrip(" "))
                if cur_indent <= item_indent:
                    break
                cur_stripped = cur_line.strip()
                kv = _split_key_value(cur_stripped)
                if kv is None:
                    pos += 1
                    continue
                k, v = kv
                pos += 1
                if v in {"|", "|-", ">", ">-"}:
                    step[k], pos = _collect_block_scalar(pos, cur_indent)
                elif v == "":
                    next_pos = _next_meaningful(pos)
                    if next_pos < n:
                        next_indent = len(lines[next_pos]) - len(lines[next_pos].lstrip(" "))
                        if next_indent > cur_indent:
                            step[k], pos = _parse_mapping(next_pos, next_indent)
                            continue
                    step[k] = ""
                else:
                    step[k] = _strip_quotes(v)
            steps.append(step)
        return steps, pos

    # Parse each job under ``jobs:`` (indent 2).
    while True:
        idx = _next_meaningful(idx)
        if idx >= n:
            break
        raw = lines[idx]
        indent = len(raw) - len(raw.lstrip(" "))
        if indent == 0:
            break
        if indent != 2:
            idx += 1
            continue
        kv = _split_key_value(raw.strip())
        if kv is None:
            idx += 1
            continue
        job_name, _ = kv
        job_data: dict[str, Any] = {"steps": []}
        idx += 1
        while True:
            idx = _next_meaningful(idx)
            if idx >= n:
                break
            line = lines[idx]
            cur_indent = len(line) - len(line.lstrip(" "))
            if cur_indent <= 2:
                break
            stripped = line.strip()
            if cur_indent == 4 and stripped == "steps:":
                job_data["steps"], idx = _parse_steps(idx + 1, 4)
            elif cur_indent == 4:
                jkv = _split_key_value(stripped)
                if jkv is not None:
                    job_data[jkv[0]] = _strip_quotes(jkv[1])
                idx += 1
            else:
                idx += 1
        jobs[job_name] = job_data

    return jobs


def _collect_all_uses(workflow_path: Path) -> list[tuple[str, str]]:
    jobs = _parse_workflow_jobs(workflow_path.read_text(encoding="utf-8"))
    found: list[tuple[str, str]] = []
    for job_name, job in jobs.items():
        for step in job["steps"]:
            uses = step.get("uses")
            if isinstance(uses, str):
                found.append((job_name, uses))
    return found


def test_workflows_pin_native_node24_actions_without_deprecated_pins() -> None:
    for workflow_path in (PACKAGE_WORKFLOW, BLIND_REVIEW_WORKFLOW):
        text = workflow_path.read_text(encoding="utf-8")
        for deprecated in DEPRECATED_NODE20_PINS:
            assert deprecated not in text, f"{workflow_path.name} still contains deprecated pin {deprecated}"

        uses_entries = _collect_all_uses(workflow_path)
        assert uses_entries, f"No 'uses:' steps parsed in {workflow_path.name}"
        for job_name, uses in uses_entries:
            assert "@" in uses, f"Action '{uses}' in {workflow_path.name}:{job_name} must be version-pinned"
            action, version = uses.split("@", 1)
            assert action in EXPECTED_ACTION_VERSIONS, (
                f"Unexpected action '{action}' in {workflow_path.name}:{job_name}; update EXPECTED_ACTION_VERSIONS"
            )
            expected_version = EXPECTED_ACTION_VERSIONS[action]
            assert version == expected_version, (
                f"{workflow_path.name}:{job_name} pins {action}@{version}, expected {action}@{expected_version}"
            )


def test_windows_conda_miniconda_configuration_has_no_drift() -> None:
    jobs = _parse_workflow_jobs(PACKAGE_WORKFLOW.read_text(encoding="utf-8"))
    assert "windows-conda" in jobs
    steps = jobs["windows-conda"]["steps"]

    miniconda_steps = [s for s in steps if str(s.get("uses", "")).startswith("conda-incubator/setup-miniconda@")]
    assert len(miniconda_steps) == 1
    miniconda_step = miniconda_steps[0]
    assert miniconda_step["uses"] == "conda-incubator/setup-miniconda@v4"

    with_cfg = miniconda_step.get("with", {})
    assert isinstance(with_cfg, dict)
    assert "auto-activate-base" not in with_cfg, "Deprecated 'auto-activate-base' must be replaced by 'auto-activate'"
    assert with_cfg.get("auto-activate") == "false"
    assert with_cfg.get("channels") == "conda-forge"
    assert with_cfg.get("conda-remove-defaults") == "true"
    assert with_cfg.get("python-version") == "3.12"
    assert with_cfg.get("activate-environment") == "brainplot-check"


def test_windows_conda_cache_keys_aligned_with_linux_jobs() -> None:
    jobs = _parse_workflow_jobs(PACKAGE_WORKFLOW.read_text(encoding="utf-8"))
    expected_hash_expr = "${{ hashFiles('pyproject.toml', '.github/workflows/brainplot-package.yml') }}"

    # Every cache step in Linux and Windows jobs must hash both pyproject.toml and the workflow file.
    for job_name in ("linux", "synthetic-regressions", "source-3d", "windows-conda"):
        cache_steps = [s for s in jobs[job_name]["steps"] if str(s.get("uses", "")).startswith("actions/cache@")]
        assert cache_steps, f"Expected at least one actions/cache step in job '{job_name}'"
        for step in cache_steps:
            assert step["uses"] == "actions/cache@v6"
            with_cfg = step["with"]
            assert expected_hash_expr in with_cfg["key"], (
                f"Job '{job_name}' cache key '{with_cfg['key']}' must include {expected_hash_expr}"
            )

    win_cache_by_name = {
        s.get("name"): s["with"]
        for s in jobs["windows-conda"]["steps"]
        if str(s.get("uses", "")).startswith("actions/cache@")
    }
    assert set(win_cache_by_name) == {"Cache conda packages", "Cache pip packages"}

    conda_cache = win_cache_by_name["Cache conda packages"]
    assert conda_cache["key"] == f"${{{{ runner.os }}}}-conda-pkgs-windows-conda-3.12-{expected_hash_expr}"
    assert conda_cache["restore-keys"] == "${{ runner.os }}-conda-pkgs-windows-conda-3.12-"

    pip_cache = win_cache_by_name["Cache pip packages"]
    assert pip_cache["key"] == f"${{{{ runner.os }}}}-pip-windows-conda-3.12-{expected_hash_expr}"
    assert pip_cache["restore-keys"] == "${{ runner.os }}-pip-windows-conda-3.12-"


def test_blind_review_bundle_upload_artifact_contract_preserved() -> None:
    jobs = _parse_workflow_jobs(BLIND_REVIEW_WORKFLOW.read_text(encoding="utf-8"))
    assert "blind-review-bundle" in jobs
    steps = jobs["blind-review-bundle"]["steps"]

    upload_steps = [s for s in steps if str(s.get("uses", "")).startswith("actions/upload-artifact@")]
    assert len(upload_steps) == 1
    upload_cfg = upload_steps[0]["with"]
    assert upload_steps[0]["uses"] == "actions/upload-artifact@v7"
    assert upload_cfg["name"] == "blind-review-bundle"
    assert upload_cfg["if-no-files-found"] == "error"
    assert upload_cfg["retention-days"] == "14"


def test_parser_detects_synthetic_deprecated_pin_and_auto_activate_base() -> None:
    sample_yaml = """\
name: sample
jobs:
  win:
    runs-on: windows-latest
    steps:
      - uses: actions/checkout@v4
      - uses: conda-incubator/setup-miniconda@v3
        with:
          auto-activate-base: false
"""
    jobs = _parse_workflow_jobs(sample_yaml)
    assert jobs["win"]["steps"][0]["uses"] == "actions/checkout@v4"
    assert jobs["win"]["steps"][1]["uses"] == "conda-incubator/setup-miniconda@v3"
    assert "auto-activate-base" in jobs["win"]["steps"][1]["with"]
