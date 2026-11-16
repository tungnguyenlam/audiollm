#!/usr/bin/env bash
# Create a personal checkout of the shared repo that reuses the shared data/ and .venv.
#   scripts/new_worktree.sh <name> [base]      (base defaults to origin/master)
# Result: /home/shared/audiollm-<name> on branch <name>/dev, with data/ and .venv symlinked
# to the main checkout and its own runs/ and results/. Group zalo gets rw access.
set -euo pipefail
name=${1:?usage: $0 <name> [base]}
base=${2:-origin/master}
main=/home/shared/audiollm
wt=/home/shared/audiollm-$name

git -C "$main" fetch --quiet origin || echo "warn: fetch failed, using local refs"
git -C "$main" worktree add -b "$name/dev" "$wt" "$base"
ln -s "$main/data" "$wt/data"
ln -s "$main/.venv" "$wt/.venv"
mkdir -p "$wt/runs" "$wt/results"
setfacl -R -m g:zalo:rwX "$wt"
find "$wt" -type d -exec setfacl -d -m g:zalo:rwX {} +
echo "ready: cd $wt && source .venv/bin/activate   (branch $name/dev)"
