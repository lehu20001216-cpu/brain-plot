#!/usr/bin/env bash
set -euo pipefail

# Idempotent helper to provision blind-review override labels and apply the
# main branch GitHub Ruleset for lehu20001216-cpu/brain-plot.
#
# Usage:
#   scripts/setup_github_blind_review.sh [--repo owner/repo] [--dry-run]

REPO="${GITHUB_REPOSITORY:-lehu20001216-cpu/brain-plot}"
DRY_RUN=false
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RULESET_FILE="${REPO_ROOT}/.github/rulesets/main-blind-review.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "Error: --repo requires an owner/repo value." >&2
        exit 2
      fi
      REPO="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--repo owner/repo] [--dry-run]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if ! command -v gh >/dev/null 2>&1; then
  echo "Error: GitHub CLI ('gh') is required. Install from https://cli.github.com/" >&2
  exit 1
fi

if [[ ! -f "${RULESET_FILE}" ]]; then
  echo "Error: Ruleset template not found at ${RULESET_FILE}" >&2
  exit 1
fi

run_cmd() {
  if [[ "${DRY_RUN}" == "true" ]]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

echo "Provisioning emergency override labels on ${REPO}..."
run_cmd gh label create "hotfix" \
  --repo "${REPO}" \
  --color "B60205" \
  --description "Emergency production hotfix; requires Override-Reason: in PR body" \
  --force

run_cmd gh label create "emergency-override" \
  --repo "${REPO}" \
  --color "D93F0B" \
  --description "Audited blind-review bypass for urgent incidents; requires Override-Reason: in PR body" \
  --force

run_cmd gh label create "emergency-hotfix" \
  --repo "${REPO}" \
  --color "B60205" \
  --description "Alias for hotfix emergency override; requires Override-Reason: in PR body" \
  --force

run_cmd gh label create "hotfix-override" \
  --repo "${REPO}" \
  --color "D93F0B" \
  --description "Alias for emergency-override; requires Override-Reason: in PR body" \
  --force

echo "Applying main branch ruleset from ${RULESET_FILE} on ${REPO}..."
RULESET_NAME="$(python3 -c "import json, sys; print(json.load(open(sys.argv[1], encoding='utf-8'))['name'])" "${RULESET_FILE}")"

if [[ "${DRY_RUN}" == "true" ]]; then
  echo "[dry-run] Would inspect existing rulesets on ${REPO} for '${RULESET_NAME}' and POST/PUT ${RULESET_FILE}"
  exit 0
fi

if ! RULESETS_JSON="$(gh api "repos/${REPO}/rulesets")"; then
  echo "Error: Failed to query existing rulesets on ${REPO} via 'gh api'." >&2
  exit 1
fi
EXISTING_ID="$(printf '%s' "${RULESETS_JSON}" | python3 -c "import json, sys; name = sys.argv[1]; items = json.load(sys.stdin); print(next((str(r['id']) for r in items if isinstance(r, dict) and r.get('name') == name), ''))" "${RULESET_NAME}")"

if [[ -n "${EXISTING_ID}" ]]; then
  echo "Updating existing ruleset '${RULESET_NAME}' (id=${EXISTING_ID})..."
  gh api --method PUT "repos/${REPO}/rulesets/${EXISTING_ID}" --input "${RULESET_FILE}" >/dev/null
else
  echo "Creating new ruleset '${RULESET_NAME}'..."
  gh api --method POST "repos/${REPO}/rulesets" --input "${RULESET_FILE}" >/dev/null
fi

echo "Done. Labels and ruleset '${RULESET_NAME}' are active on ${REPO}."
