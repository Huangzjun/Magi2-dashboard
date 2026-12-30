#!/usr/bin/env bash
# Rebuild docs/data/dashboard_data.json and push updates to GitHub Pages.
# Uses GITHUB_TOKEN env var transiently if provided; never stores tokens in git config.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_DIR}"

MSG="${1:-Update MAGI-2 evaluation dashboard data}"

python3 "${REPO_DIR}/pipeline/build_dashboard_data.py"

# Safety scan: ensure no token or private path leaked into docs/
if grep -rnE "ghp_[A-Za-z0-9_]+|zijun-|/mnt/share/|/data1/" docs/ >/dev/null 2>&1; then
  echo "ERROR: Potential secret or internal path detected inside docs/! Aborting push." >&2
  grep -rnE "ghp_[A-Za-z0-9_]+|zijun-|/mnt/share/|/data1/" docs/ >&2
  exit 1
fi

git add docs/ prompts/ configs/ pipeline/ README.md
if git diff --cached --quiet; then
  echo "[publish] No changes to commit."
  exit 0
fi

git commit -m "${MSG}"

REMOTE_URL="$(git remote get-url origin)"
if [[ -n "${GITHUB_TOKEN:-}" && "${REMOTE_URL}" == https://github.com/* ]]; then
  AUTH_URL="${REMOTE_URL/https:\/\/github.com\//https:\/\/x-access-token:${GITHUB_TOKEN}@github.com\/}"
  git push "${AUTH_URL}" HEAD:main
else
  git push origin HEAD:main
fi

echo "[publish] Pushed to GitHub Pages successfully!"
