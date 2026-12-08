#!/usr/bin/env bash
# PROVISIONAL token-compression checks on an intermediate no-merge checkpoint (epoch_2) while the 4-ep baseline is still training.
# Writes to results/provisional_<label>/provisional.jsonl, NEVER to master_results.jsonl: these numbers are for
# early signal / pipeline validation only. Final Level 0 runs on epoch_4 via scripts/run_compression_after_baseline.sh.
#   scripts/run_compression_provisional.sh <ckpt_dir> <label>   (SKIP_BENCH=1 to skip the efficiency bench)
set -euo pipefail
CKPT="$1"; LABEL="$2"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P="${PYTHON:-/home/shared/audiollm/.venv/bin/python}"
RD="/home/shared/audiollm/results/provisional_${LABEL}"; mkdir -p "$RD"
LIMIT="${LIMIT:-200}"; SETS_ARR=(librispeech_clean librispeech_other)
CAL=data/manifests/calibration_thresholds.json
THETA=$("$P" -c "import json; print(json.load(open('$CAL'))['theta_sil'])")
SF=$("$P" -c "import json; print(json.load(open('$CAL'))['s_floor'])")
PRED=$("$P" -c "import json; print(json.load(open('$CAL'))['mel_predictor_path'])")
ev() { "$P" scripts/eval_and_bootstrap.py --run_dir "$CKPT" --results_dir "$RD" --master_jsonl "$RD/provisional.jsonl" \
         --seed 0 --sets "${SETS_ARR[@]}" --limit "$LIMIT" "$@"; }
BASE="P_${LABEL}_no_merge_R1.00"
ev --arm no_merge --level 0 --tag "$BASE" --compressor none --retention 1.0
for R in 0.75 0.50; do
  ev --arm uniform_mean --level 0 --tag "P_${LABEL}_uniform_mean_R${R}" --compressor uniform_mean --retention "$R" \
     --compare_against "$RD/$BASE"
  ev --arm silence_first --level 0 --tag "P_${LABEL}_silence_first_R${R}" --compressor silence_first --retention "$R" \
     --theta_sil "$THETA" --compare_against "$RD/$BASE" "$RD/P_${LABEL}_uniform_mean_R${R}"
  ev --arm random_adjacent --level 0 --tag "P_${LABEL}_random_adjacent_R${R}" --compressor random_adjacent \
     --retention "$R" --compare_against "$RD/$BASE" "$RD/P_${LABEL}_uniform_mean_R${R}"
  ev --arm info_if --level "0+" --tag "P_${LABEL}_info_if_R${R}" --compressor info_if --retention "$R" \
     --s_floor "$SF" --mel_predictor "$PRED" \
     --compare_against "$RD/$BASE" "$RD/P_${LABEL}_uniform_mean_R${R}" "$RD/P_${LABEL}_silence_first_R${R}"
done
echo "=== provisional Level 0 done -> $RD/provisional.jsonl ==="
if [[ "${SKIP_BENCH:-0}" == 1 ]]; then exit 0; fi
"$P" scripts/bench_efficiency.py --run_dir "$CKPT" --out_dir "/home/shared/audiollm/results/efficiency/${LABEL}_contended" \
  --note "PROVISIONAL: ${LABEL}, GPU shared with the 4-ep baseline training (timings contended; cache/VRAM valid)"
echo "=== provisional efficiency bench done ==="
