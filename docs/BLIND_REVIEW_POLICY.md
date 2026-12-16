# Blind PR Review Governance & Audit Boundary Policy

This policy defines how `lehu20001216-cpu/brain-plot` separates **pre-merge anonymization** (to prevent author and confirmation bias during code review) from **post-merge Git attribution** (to preserve immutable compliance and audit trails on `main`).

## 1. Pre-Merge Anonymization Scope

Before a pull request is approved and merged, contributors and automated workflows keep pre-merge review surfaces neutral:

- **Branch Names**: Use neutral prefixes (`feat/`, `fix/`, `chore/`, `refactor/`, `docs/`, `perf/`, `test/`). Identifying prefixes (`stitch/`, `claude/`, `antigravity/`, `cloud/`) are rejected by `.github/workflows/pr-metadata-lint.yml`.
- **PR Titles & Descriptions**: Follow `.github/pull_request_template.md`. Omit contributor names, GitHub `@handles`, personal email addresses, self-identifying signatures, and bot/agent footers (such as `*Automated PR from Stitch Loop*`).
- **Commit Messages & Trailers**: Omit `Co-Authored-By:` trailers and non-noreply personal email addresses in commit messages.
- **Anonymized Review Bundles**: Every non-override PR runs `.github/workflows/blind-review-bundle.yml` (read-only `contents: read`) and publishes a downloadable `blind-review-bundle` artifact containing:
  1. `diff.patch` — deterministic stripped unified diff (`base...head`)
  2. `packet.md` — neutral change summary, changed files, test scope, and clean-room reviewer checklist
  3. `manifest.json` — base SHA, head SHA, file count, diff hash, and leak-check status
- **Source Code Preservation**: Automated stripping applies **only** to commit metadata, branch names, and PR descriptions. Source code identifiers, license headers, and copyright notices inside code diff lines are never modified.
- **Review Sign-Off Gate**: `.github/workflows/review-signoff.yml` requires at least one `APPROVED` review from a non-author reviewer on the current PR head commit SHA (with no unresolved `CHANGES_REQUESTED` reviews). Pushing a new commit invalidates prior approvals until re-approved.

## 2. Emergency Hotfix Override Rules

When an urgent production fix must land without waiting for standard blind-review gating:

1. Apply one of the override labels to the pull request: `hotfix` or `emergency-override` (aliases `emergency-hotfix` and `hotfix-override` are also recognized).
2. Add a non-empty `Override-Reason:` line in the pull request body, for example:
   ```text
   Override-Reason: Urgent production regression fix for incident #1234
   ```
3. `.github/workflows/blind-review-override.yml` validates the reason and posts an **append-only** audit comment recording the label name, actor login, UTC timestamp, head commit SHA, and override reason (deduplicated per `(head_sha, label, reason)` tuple).
4. With a valid `Override-Reason:`, `blind-review-bundle`, `pr-metadata-lint`, and `review-signoff` record the override in their job summaries (and `review-signoff` maintains a single neutral override status comment) and exit `0`.
5. **Ruleset Delegation (`required_approving_review_count: 0`)**: `.github/rulesets/main-blind-review.json` intentionally sets `required_approving_review_count: 0` with no `bypass_actors`, delegating the "at least one non-author `APPROVED` review on the current head SHA" requirement to the mandatory `review-signoff` status check. This ensures standard PRs still require non-author approval on the latest commit while emergency `hotfix` / `emergency-override` PRs with a documented `Override-Reason:` can merge without deadlocking repository admins.
6. **Standard CI Is Never Skipped**: All jobs in `.github/workflows/brainplot-package.yml` (`lint`, `linux`, `synthetic-regressions`, `windows-conda`) remain mandatory and run in full even when an emergency override is active.

## 3. Strict Post-Merge Audit Boundary

Pre-merge blind review **never** alters post-merge Git provenance:

- Commits on `main`, real Git author/committer headers, committer timestamps, and merge commits are **NEVER** rewritten, squashed to anonymize identity, or stripped.
- Auditors inspecting `git log --merges` on `main` always see authentic contributor and merger identities.
- Any pull request merged under an emergency override retains its append-only audit comment on the GitHub pull request timeline.

## 4. Provisioning Labels and the `main` Ruleset

Repository administrators can provision the override labels and apply `.github/rulesets/main-blind-review.json` idempotently using the GitHub CLI (`gh`):

```bash
# Preview actions without modifying GitHub settings
./scripts/setup_github_blind_review.sh --dry-run

# Create/update override labels and apply the main-blind-review ruleset
./scripts/setup_github_blind_review.sh --repo lehu20001216-cpu/brain-plot
```

Prerequisites:
- GitHub CLI (`gh`) installed and authenticated with repository admin permissions (`gh auth login`).
- Run from the repository root so `.github/rulesets/main-blind-review.json` is resolved automatically.
