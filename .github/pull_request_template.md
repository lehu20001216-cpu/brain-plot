## Change Scope

- Summarize what changed and why in neutral, technical terms.
- Reference affected modules, scripts, or workflows.

## Test Verification

- List exact commands executed and their outcomes (e.g., `ruff check .`, `ruff format --check .`, `pytest`, `python brain-plot/test/check_suite.py --exclude test_source`).

## Risk Notes

- Note any backwards-compatibility, CI, or rollback considerations.

## Blind-Review Checklist

- [ ] Branch uses a neutral prefix (`feat/`, `fix/`, `chore/`, `refactor/`, `docs/`, `perf/`, `test/`) rather than an identifying prefix (`stitch/`, `claude/`, `antigravity/`, `cloud/`).
- [ ] PR title and description omit contributor names, GitHub `@handles`, email addresses, and bot/agent attribution footers.
- [ ] Commit messages omit `Co-Authored-By:` trailers and personal email addresses (without rewriting Git author headers).

## Emergency Override (Optional)

<!-- Only fill this section when applying the `hotfix` or `emergency-override` label. Standard CI checks remain required. -->
<!-- Override-Reason: <concise incident justification> -->
