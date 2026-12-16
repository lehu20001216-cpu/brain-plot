# Blind PR Review Governance & Audit Boundary Policy

This policy defines how `lehu20001216-cpu/brain-plot` separates **pre-merge anonymization** (to prevent author and confirmation bias during code review) from **post-merge Git attribution** (to preserve immutable compliance and audit trails on `main`).

## 1. Pre-Merge Anonymization Scope

Before a pull request is merged, CI automatically produces a clean, anonymized review packet without blocking automated PR workflows (`stitch/...` branches, `*Automated PR from ...*` footers) or single-maintainer repositories:

- **Anonymized Review Bundles**: Every non-override PR runs `.github/workflows/blind-review-bundle.yml` (read-only `contents: read`) and publishes a downloadable `blind-review-bundle` artifact containing:
  1. `diff.patch` — deterministic stripped unified diff (`base...head`)
  2. `packet.md` — neutral change summary, changed files, test scope, and clean-room reviewer checklist (with author handles, personal emails, identifying branch prefixes, and bot footers stripped automatically)
  3. `manifest.json` — base SHA, head SHA, file count, diff hash, and leak-check status
- **Source Code Preservation**: Automated stripping applies **only** to commit metadata, branch names, and PR descriptions inside the generated review packet. Source code identifiers, license headers, and copyright notices inside code diff lines are never modified.
- **Neutral PR Template**: `.github/pull_request_template.md` provides a concise technical template for Change Scope, Test Verification, Risk Notes, and optional Emergency Override documentation without blocking branch names or automated PR footers.
- **No Mandatory Human Approval Gate**: `.github/rulesets/main-blind-review.json` sets `required_approving_review_count: 0` and does not enforce a separate human `APPROVED` status check, so single-maintainer and automated workflows are never blocked from merging once CI passes.

## 2. Emergency Hotfix Override Rules

When an urgent production fix must bypass pre-merge bundle generation:

1. Apply one of the override labels to the pull request: `hotfix` or `emergency-override` (aliases `emergency-hotfix` and `hotfix-override` are also recognized).
2. Add a non-empty `Override-Reason:` line in the pull request body, for example:
   ```text
   Override-Reason: Urgent production regression fix for incident #1234
   ```
3. `.github/workflows/blind-review-override.yml` validates the reason and posts an **append-only** audit comment recording the label name, actor login, UTC timestamp, head commit SHA, and override reason (deduplicated per `(head_sha, label, reason)` tuple).
4. With a valid `Override-Reason:`, `blind-review-bundle` records the override in its job summary and exits `0` without uploading a review bundle.
5. **Standard CI Is Never Skipped**: All jobs in `.github/workflows/brainplot-package.yml` (`lint`, `linux (3.10, true)`, `linux (3.12, false)`, `synthetic-regressions`, `windows-conda`) remain mandatory and run in full even when an emergency override is active.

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
