#!/usr/bin/env bash
# Stop a training once its final epoch checkpoint is saved, skipping its in-trainer test + benchmark pass
# (the official numbers come from eval_and_bootstrap.py on runs/<id>/epoch_<N>; the self-test is redundant GPU time).
#   scripts/stop_after_epoch.sh runs/<id> <N>
set -euo pipefail
RUN="${1:?runs/<id>}"; N="${2:?epoch}"
until [[ -f "$RUN/epoch_$N/summary.json" ]]; do sleep 60; done
sleep 30
echo "$(date -Is) $RUN/epoch_$N saved: stopping its trainer"
pkill -TERM -f "train.py .*$(basename "$RUN")" || true; sleep 20; pkill -KILL -f "train.py .*$(basename "$RUN")" || true
