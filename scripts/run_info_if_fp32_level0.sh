#!/usr/bin/env bash
# Level 0 info-IF with the fp32 Conv1D predictor on the final baseline epoch_4 (arm info_if_fp32), compared against
# no-merge, uniform, silence-first and the fp64 info-IF at the same R -> master_results.jsonl. Skips existing tags.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P="${PYTHON:-/home/shared/audiollm/.venv/bin/python}"
RD="${RESULTS_DIR:-/home/shared/audiollm/results}"; MASTER="${MASTER_JSONL:-$RD/master_results.jsonl}"
CKPT="${CKPT:-runs/en_base_4ep_s0_ep4}"; T="${T:-L0_en_base_4ep_s0_ep4}"
CAL=data/manifests/calibration_thresholds.json
SF=$("$P" -c "import json; print(json.load(open('$CAL'))['s_floor'])")
PRED=$("$P" -c "import json; print(json.load(open('$CAL'))['mel_predictor_path'])")
for R in 0.50 0.75 0.87 0.93; do
  TAG="${T}_info_if_fp32_R${R}_s0"
  if [[ -f "$RD/$TAG/summary.json" ]]; then echo "skip $TAG (exists)"; continue; fi
  "$P" scripts/eval_and_bootstrap.py --run_dir "$CKPT" --tag "$TAG" --results_dir "$RD" --master_jsonl "$MASTER" \
    --seed 0 --sets librispeech_clean librispeech_other --arm info_if_fp32 --level "0+" --compressor info_if \
    --retention "$R" --s_floor "$SF" --mel_predictor "$PRED" --predictor_dtype float32 \
    --compare_against "$RD/${T}_no_merge_R1.00_s0" "$RD/${T}_uniform_mean_R${R}_s0" \
      "$RD/${T}_silence_first_R${R}_s0" "$RD/${T}_info_if_R${R}_s0"
done
echo "[$(date -Is)] info_if_fp32 Level 0 done"
