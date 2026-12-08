#!/usr/bin/env bash
# Token-compression Level 0 (0+): training-free info-IF sweep on a trained no-merge checkpoint. silence_first and random_adjacent
# are already covered by scripts/run_level0_sweep.sh; run that first so the no_merge / uniform_mean / silence_first
# tags exist for the paired bootstrap + TOST comparisons.
#   scripts/run_compression_level0_infoif.sh <baseline_run_dir> [extra eval_and_bootstrap.py args...]
# s_floor and the predictor path are read from the calibration JSON (never hand-copied).
set -euo pipefail
RUN_DIR="$1"; shift; EXTRA_ARGS=("$@")
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
THRESH_JSON="${THRESH_JSON:-data/manifests/calibration_thresholds.json}"
RESULTS_DIR="${RESULTS_DIR:-results}"; MASTER_JSONL="${MASTER_JSONL:-${RESULTS_DIR}/master_results.jsonl}"
SEED="${SEED:-0}"; BATCH_SIZE="${BATCH_SIZE:-16}"
read -r -a SETS_ARR <<< "${SETS:-librispeech_clean librispeech_other}"
read -r S_FLOOR PRED <<< "$("$PYTHON" -c "import json; d=json.load(open('$THRESH_JSON')); print(d['s_floor'], d['mel_predictor_path'])")"
LABEL="$(basename "$RUN_DIR")"; BASE_TAG="L0_${LABEL}_no_merge_R1.00_s${SEED}"
for R in 0.93 0.87 0.75 0.50; do
  "$PYTHON" scripts/eval_and_bootstrap.py --run_dir "$RUN_DIR" --arm info_if --level "0+" \
    --tag "L0_${LABEL}_info_if_R${R}_s${SEED}" --results_dir "$RESULTS_DIR" --master_jsonl "$MASTER_JSONL" \
    --compressor info_if --retention "$R" --s_floor "$S_FLOOR" --mel_predictor "$PRED" --seed "$SEED" \
    --batch_size "$BATCH_SIZE" --sets "${SETS_ARR[@]}" \
    --compare_against "${RESULTS_DIR}/${BASE_TAG}" "${RESULTS_DIR}/L0_${LABEL}_uniform_mean_R${R}_s${SEED}" \
                      "${RESULTS_DIR}/L0_${LABEL}_silence_first_R${R}_s${SEED}" \
    "${EXTRA_ARGS[@]}"
done
