# Blind Review Bundle

`brain-plot` publishes a non-blocking `blind-review-bundle` artifact on pull requests targeting `main` to support independent, diff-focused quality inspection without adding merge bureaucracy.

## What CI Produces

`.github/workflows/blind-review-bundle.yml` (`contents: read` only) runs in parallel with `.github/workflows/brainplot-package.yml` and runs `scripts/build_blind_review_bundle.py` to upload three deterministic files:

1. `diff.patch` — full `git diff base...head` without commit author/committer headers (source code inside diff hunks is preserved verbatim).
2. `packet.md` — change summary table (`+`/`-` line counts), explicit list of safety-net and infrastructure touches (tests, CI workflows, git hooks, lint/build configs), and neutral PR context with bot footers, `@handles`, raw emails, and identifying branch prefixes silently stripped.
3. `manifest.json` — `base_sha`, `head_sha`, `files_changed`, `insertions`, `deletions`, `safety_net_files`, and SHA-256 checksums for `diff.patch` and `packet.md`.

## Boundaries

- **Non-blocking**: The bundle job never fails on bot branch prefixes (`stitch/...`), automated PR footers, or contributor identity.
- **Existing CI untouched**: `.github/workflows/brainplot-package.yml` is unchanged and continues to run all lint and test checks in parallel.
- **Git history untouched**: Post-merge commit history and author/committer attribution on `main` are never rewritten.
