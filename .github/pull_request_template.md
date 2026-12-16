## Change Scope

- Summarize what changed and why in neutral, technical terms.
- Reference affected modules, scripts, or workflows.

## Test Verification

- List exact commands executed and their outcomes (e.g., `ruff check .`, `ruff format --check .`, `pytest`, `python brain-plot/test/check_suite.py --exclude test_source`).

## Risk Notes

- Note any backwards-compatibility, CI, or rollback considerations.

## Blind-Review Checklist

- [ ] Describe changes in neutral, technical terms; CI automatically generates an anonymized `blind-review-bundle` artifact (`diff.patch`, `packet.md`, `manifest.json`) for pre-merge review.
- [ ] Verify automated test coverage and lint checks match the changed files.
- [ ] Post-merge Git commit history and author attribution on `main` are preserved without rewriting.

## Emergency Override (Optional)

<!-- Only fill this section when applying the `hotfix` or `emergency-override` label. Standard CI checks remain required. -->
<!-- Override-Reason: <concise incident justification> -->
