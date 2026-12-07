#!/usr/bin/env bash
# Level 0 training-free compression sweep over a trained 12.5 Hz baseline checkpoint.
# Usage:
#   scripts/run_level0_sweep.sh <baseline_run_dir> [extra eval_and_bootstrap.py args...]
#
# Environment overrides:
#   SETS="librispeech_clean librispeech_other"   (space-separated benchmark sets)
#   BATCH_SIZE=16
#   SEED=0
#   MAX_SPAN=8
#   MASTER_JSONL=results/master_results.jsonl
#   RESULTS_DIR=results

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <baseline_run_dir> [extra eval_and_bootstrap.py args...]" >&2
  exit 2
fi

RUN_DIR="$1"
shift
EXTRA_ARGS=("$@")

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-.venv/bin/python}"
THRESH_JSON="${THRESH_JSON:-data/manifests/calibration_thresholds.json}"
BATCH_SIZE="${BATCH_SIZE:-16}"
SEED="${SEED:-0}"
MAX_SPAN="${MAX_SPAN:-8}"
RESULTS_DIR="${RESULTS_DIR:-results}"
MASTER_JSONL="${MASTER_JSONL:-${RESULTS_DIR}/master_results.jsonl}"
SETS_STR="${SETS:-librispeech_clean librispeech_other}"
read -r -a SETS_ARR <<< "$SETS_STR"

if [[ -f "$THRESH_JSON" ]]; then
  THETA_SIL="$("$PYTHON" -c "import json; print(json.load(open('$THRESH_JSON'))['theta_sil'])")"
else
  THETA_SIL="-0.953316"
fi

RUN_LABEL="$(basename "$RUN_DIR")"
BASE_TAG="L0_${RUN_LABEL}_no_merge_R1.00_s${SEED}"

echo "=== Level 0 Sweep ==="
echo "  run_dir:      $RUN_DIR"
echo "  theta_sil:    $THETA_SIL"
echo "  max_span:     $MAX_SPAN"
echo "  sets:         ${SETS_ARR[*]}"
echo "  master_jsonl: $MASTER_JSONL"
echo

# 1. Baseline: no_merge at R = 1.00
"$PYTHON" scripts/eval_and_bootstrap.py \
  --run_dir "$RUN_DIR" \
  --arm no_merge \
  --level 0 \
  --tag "$BASE_TAG" \
  --results_dir "$RESULTS_DIR" \
  --master_jsonl "$MASTER_JSONL" \
  --compressor none \
  --retention 1.0 \
  --seed "$SEED" \
  --batch_size "$BATCH_SIZE" \
  --sets "${SETS_ARR[@]}" \
  "${EXTRA_ARGS[@]}"

# 2. Retention sweep across training-free compressors
for R in 0.93 0.87 0.75 0.50; do
  UNI_TAG="L0_${RUN_LABEL}_uniform_mean_R${R}_s${SEED}"
  SIL_TAG="L0_${RUN_LABEL}_silence_first_R${R}_s${SEED}"

  "$PYTHON" scripts/eval_and_bootstrap.py \
    --run_dir "$RUN_DIR" \
    --arm uniform_mean \
    --level 0 \
    --tag "$UNI_TAG" \
    --results_dir "$RESULTS_DIR" \
    --master_jsonl "$MASTER_JSONL" \
    --compressor uniform_mean \
    --retention "$R" \
    --seed "$SEED" \
    --batch_size "$BATCH_SIZE" \
    --sets "${SETS_ARR[@]}" \
    --compare_against "${RESULTS_DIR}/${BASE_TAG}" \
    "${EXTRA_ARGS[@]}"

  "$PYTHON" scripts/eval_and_bootstrap.py \
    --run_dir "$RUN_DIR" \
    --arm silence_first \
    --level 0 \
    --tag "$SIL_TAG" \
    --results_dir "$RESULTS_DIR" \
    --master_jsonl "$MASTER_JSONL" \
    --compressor silence_first \
    --retention "$R" \
    --theta_sil "$THETA_SIL" \
    --seed "$SEED" \
    --batch_size "$BATCH_SIZE" \
    --sets "${SETS_ARR[@]}" \
    --compare_against "${RESULTS_DIR}/${BASE_TAG}" "${RESULTS_DIR}/${UNI_TAG}" \
    "${EXTRA_ARGS[@]}"

  for COMP in affinity_cos affinity_l2 random_adjacent; do
    ARM_TAG="L0_${RUN_LABEL}_${COMP}_R${R}_s${SEED}"
    "$PYTHON" scripts/eval_and_bootstrap.py \
      --run_dir "$RUN_DIR" \
      --arm "$COMP" \
      --level 0 \
      --tag "$ARM_TAG" \
      --results_dir "$RESULTS_DIR" \
      --master_jsonl "$MASTER_JSONL" \
      --compressor "$COMP" \
      --retention "$R" \
      --max_span "$MAX_SPAN" \
      --seed "$SEED" \
      --batch_size "$BATCH_SIZE" \
      --sets "${SETS_ARR[@]}" \
      --compare_against "${RESULTS_DIR}/${BASE_TAG}" "${RESULTS_DIR}/${UNI_TAG}" "${RESULTS_DIR}/${SIL_TAG}" \
      "${EXTRA_ARGS[@]}"
  done
done

echo "=== Level 0 Sweep complete -> ${MASTER_JSONL} ==="
