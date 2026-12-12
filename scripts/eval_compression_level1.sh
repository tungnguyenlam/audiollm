#!/usr/bin/env bash
# Evaluate token-compression Level 1 runs as they finish (Experiment Contract item 6: eval_and_bootstrap.py -> master JSONL).
#   scripts/eval_compression_level1.sh configs/level1_<arm>_r050_4ep_seed0.json [more configs...]
# Polls every 10 min. A run is ready when runs/*_<RUN_NAME>/epoch_<EPOCHS>/summary.json exists and no train.py for
# that config is alive. Each ready run is evaluated once on its final epoch (same checkpoint rule as the no-merge
# baseline, which is evaluated at epoch_4), tagged L1_<RUN_NAME>, and compared (paired bootstrap + TOST) against the
# Level 0 no-merge baseline, Level 0 uniform at the same R, and Level 1 uniform_mean / silence_first at the same R
# when present (Level 1 uniform is the fixed-rate trained control for H3). Comparisons stay within one schedule
# (4ep from the base LLM, or warm1ep = 1 epoch from en_base_4ep, the Level 2 protocol), plus the no-merge run of that schedule.
# A crashed run never blocks the others; the script exits when every config has been evaluated.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P="${PYTHON:-/home/shared/audiollm/.venv/bin/python}"
RD="${RESULTS_DIR:-/home/shared/audiollm/results}"; MASTER="${MASTER_JSONL:-$RD/master_results.jsonl}"
L0="${L0_PREFIX:-L0_en_base_4ep_s0_ep4}"
read -r -a SETS_ARR <<< "${SETS:-librispeech_clean librispeech_other}"
PENDING=("$@")
while ((${#PENDING[@]})); do
  NEXT=()
  for CFG in "${PENDING[@]}"; do
    read -r NAME ARM R EPOCHS SEED <<< "$("$P" -c "import json; c=json.load(open('$CFG')); print(c['RUN_NAME'], c['COMPRESSOR'], '%.2f' % c['COMPRESS_RETENTION'], c.get('EPOCHS', 4), c.get('SEED', 0))")"
    TAG="L1_${NAME}"
    if [[ -f "$RD/$TAG/summary.json" ]]; then echo "skip $TAG (exists)"; continue; fi
    CKPT=$(ls -d runs/*_"${NAME}"/epoch_"${EPOCHS}" 2>/dev/null | sort | tail -1 || true)
    if [[ -z "$CKPT" || ! -f "$CKPT/summary.json" ]] || pgrep -f "train.py --config $CFG" >/dev/null; then
      NEXT+=("$CFG"); continue
    fi
    CMP=()  # becomes "--compare_against dir..." when any comparison exists
    R3=$(printf '%03d' "$(python3 -c "print(round($R*100))")")
    SCHED=$(sed -E 's/.*_r[0-9]{3}_(.*)_seed[0-9]+$/\1/' <<< "$NAME")  # 4ep | warm1ep: compare within the same schedule
    LEVEL=1; [[ "$SCHED" == 4ep ]] || LEVEL="1-$SCHED"
    for c in "$RD/${L0}_no_merge_R1.00_s0" "$RD/${L0}_uniform_mean_R${R}_s0" "$RD/L1_level1_no_merge_r100_${SCHED}_seed${SEED}" \
             "$RD/L1_level1_uniform_mean_r${R3}_${SCHED}_seed${SEED}" "$RD/L1_level1_silence_first_r${R3}_${SCHED}_seed${SEED}" \
             "$RD/L2_level2_cif_dur_r${R3}_${SCHED}_seed${SEED}"; do
      if [[ -f "$c/summary.json" && "$c" != "$RD/$TAG" ]]; then CMP+=("$c"); fi
    done
    CMP_ARGS=(); if ((${#CMP[@]})); then CMP_ARGS=(--compare_against "${CMP[@]}"); fi
    echo "[$(date -Is)] evaluating $CKPT as $TAG (compare: ${CMP[*]:-none})"
    "$P" scripts/eval_and_bootstrap.py --run_dir "$CKPT" --arm "$ARM" --level "$LEVEL" --tag "$TAG" --results_dir "$RD" \
      --master_jsonl "$MASTER" --seed "$SEED" --sets "${SETS_ARR[@]}" "${CMP_ARGS[@]}" \
      || { echo "[$(date -Is)] eval of $TAG failed; will retry"; NEXT+=("$CFG"); }
  done
  PENDING=("${NEXT[@]}")
  if ((${#PENDING[@]})); then sleep 600; fi
done
echo "[$(date -Is)] all Level 1 runs evaluated -> $MASTER"
