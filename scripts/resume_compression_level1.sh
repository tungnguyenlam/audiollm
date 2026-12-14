#!/usr/bin/env bash
# Restart the token-compression Level 1 queue after a reboot or crash.
#   scripts/resume_compression_level1.sh runs/<id_of_interrupted_run> configs/<next>.json [more configs...]
# 1) resumes the interrupted run from runs/<id>/checkpoint/ (train.py --resume: same data order, optimizer, LR, RNG),
# 2) queues the remaining configs behind it (launch_compression_level1.sh waits until no train.py is running),
# 3) restarts the evaluator for the interrupted run + remaining configs (it skips runs already in results/).
# Each job gets its own systemd scope + tmux socket (AGENTS.md "Long-running jobs").
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO="$(pwd)"
RUN_DIR="${1:?usage: $0 runs/<id> [configs/next.json ...]}"; shift
[[ -f "$RUN_DIR/checkpoint/trainer_state.pt" ]] || { echo "no $RUN_DIR/checkpoint/trainer_state.pt" >&2; exit 1; }
NAME=$(basename "$RUN_DIR" | sed 's/^[0-9]*-[0-9]*_//')
CFG="configs/${NAME}.json"
[[ -f "$CFG" ]] || { echo "no $CFG for $RUN_DIR" >&2; exit 1; }
rm -f /home/shared/audiollm/results/compression_queue.STOP
tsess() {  # <unit/socket/session name> <command>
  env TMPDIR=/tmp TMUX_TMPDIR=/tmp systemd-run --user --scope --unit="$1" --collect \
    tmux -L "$1" new-session -d -s "$1" "bash -c 'export TMPDIR=/tmp TMUX_TMPDIR=/tmp; cd $REPO && $2'"
}
tsess "quy_resume_${NAME}" "/home/shared/audiollm/.venv/bin/python train.py --resume $RUN_DIR ${TRAIN_EXTRA_ARGS:-} 2>&1 | tail -200 > runs/${NAME}.resume.log"
sleep 60
if (($#)); then
  tsess quy_l1queue "scripts/launch_compression_level1.sh $* 2>&1 | tee -a /home/shared/audiollm/results/compression_level1_queue.log"
fi
tsess quy_l1eval "scripts/eval_compression_level1.sh $CFG $* 2>&1 | tee -a /home/shared/audiollm/results/khoi2_level1_eval.log"
echo "resumed $RUN_DIR; queued: ${*:-none}"
tmux -L "quy_resume_${NAME}" ls; tmux -L quy_l1eval ls; (($#)) && tmux -L quy_l1queue ls || true
