#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   scripts/git_commit_and_push.sh "<commit-message>" <path1> [path2 ...]
#
# Stages the given paths, commits if there are staged changes, and pushes to
# origin/main with rebase-and-retry so concurrent scheduled workflows or human
# pushes never cause a non-fast-forward rejection.

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <commit-message> <path1> [path2 ...]" >&2
  exit 2
fi

COMMIT_MSG="$1"
shift

# Stage only paths that actually exist on disk or are tracked by git
STAGE_PATHS=()
for p in "$@"; do
  if [ -e "$p" ] || git ls-files --error-unmatch "$p" >/dev/null 2>&1; then
    STAGE_PATHS+=("$p")
  fi
done

if [ "${#STAGE_PATHS[@]}" -eq 0 ]; then
  echo "No matching files to stage."
  exit 0
fi

git add -- "${STAGE_PATHS[@]}"

if git diff --cached --quiet; then
  echo "No staged changes to commit."
  exit 0
fi

git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git commit -m "$COMMIT_MSG"

BRANCH="${GITHUB_REF_NAME:-main}"
MAX_ATTEMPTS=5
for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
  if git pull --rebase --autostash origin "$BRANCH" && git push origin "HEAD:$BRANCH"; then
    echo "Successfully pushed commit to origin/$BRANCH on attempt $attempt."
    exit 0
  fi
  echo "Push contention detected (attempt $attempt/$MAX_ATTEMPTS); retrying..." >&2
  git rebase --abort 2>/dev/null || true
  sleep $((attempt * 4))
done

echo "Failed to push to origin/$BRANCH after $MAX_ATTEMPTS attempts." >&2
exit 1
