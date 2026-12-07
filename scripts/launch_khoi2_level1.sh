#!/usr/bin/env bash
# Queue Khối 2 Level 1 runs on the shared GPU: waits until no other train.py is running, then launches each config
# in turn inside a detached tmux session in its own systemd scope (AGENTS.md "Long-running jobs").
#   scripts/launch_khoi2_level1.sh configs/level1_info_if_r050_4ep_seed0.json [more configs...]
# Run this launcher itself inside tmux (it blocks while waiting). It only starts a run once the GPU is free of other
# train.py processes, so it never runs two trainings at once.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO="$(pwd)"
for CFG in "$@"; do
  NAME="$(basename "$CFG" .json)"
  while pgrep -f "python.* train.py" >/dev/null; do sleep 300; done
  echo "$(date -Is) launching $NAME"
  env TMPDIR=/tmp TMUX_TMPDIR=/tmp systemd-run --user --scope --unit="quy-${NAME//_/-}" --collect \
    tmux -L "quy_${NAME}" new-session -d -s "$NAME" \
    "bash -c 'export TMPDIR=/tmp TMUX_TMPDIR=/tmp; cd $REPO && /home/shared/audiollm/.venv/bin/python train.py --config $CFG 2>&1 | tail -200 > runs/${NAME}.launch.log'"
  sleep 120  # let train.py start before polling again
done
