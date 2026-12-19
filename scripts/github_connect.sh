#!/usr/bin/env bash
set -euo pipefail

# Interactive GitHub connection helper for mahadevanms2007-art.
# Safe: uses official `gh auth login` (no tokens pasted into chat or files).

REPO_OWNER="mahadevanms2007-art"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if ! command -v gh >/dev/null 2>&1; then
  echo "gh (github-cli) is not installed yet. Run: bash scripts/bootstrap_arch.sh" >&2
  exit 1
fi

echo "=== 1. Verifying global Git identity ==="
git config --global user.name "Mahadevan MS"
git config --global user.email "296490256+mahadevanms2007-art@users.noreply.github.com"
git config --global init.defaultBranch main
git config --global core.autocrlf input
git config --global push.autoSetupRemote true
git config --global fetch.prune true
git config --global --list

echo ""
echo "=== 2. Authenticating GitHub CLI (interactive) ==="
if ! gh auth status >/dev/null 2>&1; then
  gh auth login --hostname github.com --git-protocol https --web
fi
gh auth setup-git
gh auth status

echo ""
echo "=== 3. Checking your GitHub repositories ==="
gh repo list "${REPO_OWNER}" --limit 30

echo ""
echo "=== 4. Optional next steps ==="
echo "- To clone an existing repo into /home/teto/.gemini/antigravity/scratch/:"
echo "    gh repo clone ${REPO_OWNER}/<repo-name> /home/teto/.gemini/antigravity/scratch/<repo-name>"
echo "- To create a private repo for this Zed Rush workspace and link origin:"
echo "    cd ${WS_DIR} && gh repo create ${REPO_OWNER}/zed-rush --private --source=. --remote=origin"
echo "    (review files first, then commit & push when ready)"
