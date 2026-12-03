#!/bin/zsh
# Commits the new prediction records (records/ only, never code) and pushes them to GitHub,
# so the public track record stays current without opening GitHub Desktop.
# run_update.sh calls this after every scheduled update; it can also be run by hand:
#   zsh scheduled/push_records.sh
# Every line it prints starts with "Push:", so status.sh can find the last one in the log.
cd "$(dirname "$0")/.." || exit 1
export GIT_TERMINAL_PROMPT=0        # never wait for a password nobody is there to type

branch="$(git symbolic-ref --short HEAD 2>/dev/null)"
if [ "$branch" != "main" ]; then
  echo "Push: skipped, the project is on branch '${branch:-none}' (records are only pushed from main)."
  exit 0
fi
if [ -e .git/MERGE_HEAD ] || [ -d .git/rebase-merge ] || [ -d .git/rebase-apply ]; then
  echo "Push: skipped, a merge or rebase is in progress. Finish it, and the next run will push."
  exit 0
fi

# Commit only records/: anything else changed or staged by hand is left exactly as it was.
git add -A -- records
if ! git diff --cached --quiet -- records; then
  git commit -q -m "Record predictions and availability ($(date -u '+%Y-%m-%d %H:%M') UTC)" -- records || {
    echo "Push: the commit failed (see above)."; exit 1; }
fi

if ! git fetch -q origin main; then
  echo "Push: couldn't reach GitHub (offline, or Git has no saved login: see the README). Will retry next run."
  exit 1
fi
if [ "$(git rev-list --count HEAD..origin/main)" != "0" ]; then
  # GitHub has commits this Mac doesn't (pushed from elsewhere): put ours on top of them.
  if ! git rebase -q --autostash origin/main; then
    git rebase --abort 2>/dev/null
    echo "Push: GitHub has changes that clash with this Mac's; nothing pushed. Sort it out in GitHub Desktop."
    exit 1
  fi
fi
ahead="$(git rev-list --count origin/main..HEAD)"
if [ "$ahead" = "0" ]; then
  echo "Push: GitHub is up to date."
  exit 0
fi
if git push -q origin main; then
  echo "Push: pushed $ahead commit(s) to GitHub."
else
  echo "Push: the push failed (Git may have no saved login: see the README). Will retry next run."
  exit 1
fi
