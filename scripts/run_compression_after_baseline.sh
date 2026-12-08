#!/usr/bin/env bash
# Token-compression final Level 0 + efficiency, armed to start as soon as the 4-ep no-merge baseline has finished.
#   scripts/run_compression_after_baseline.sh <ckpt_dir> <label> <train_run_id>
# 1. waits until no `train.py` process for <train_run_id> is alive AND <ckpt_dir>/lora/adapter_model.safetensors is
#    readable (Tùng's checkpoints are saved 0600; it polls until he fixes the permission);
# 2. runs the efficiency benchmark FIRST (idle-GPU timings; GPU busy % is recorded in --note; SKIP_BENCH=1 skips);
# 3. runs Level 0 for the token-compression arms (no_merge + uniform_mean as comparison anchors, silence_first,
#    random_adjacent, info_if) at R in {0.93, 0.87, 0.75, 0.50} into results/master_results.jsonl.
#    Tags follow scripts/run_level0_sweep.sh (L0_<label>_<arm>_R<R>_s<seed>) and a tag whose summary.json already
#    exists is skipped, so nothing is evaluated or appended twice if a teammate ran it first. If the calibration JSON
#    has s_floor_gru / mel_predictor_path_gru (conv predictor promoted), the GRU info-IF is added as arm info_if_gru.
set -euo pipefail
CKPT="$1"; LABEL="$2"; TRAIN_ID="$3"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P="${PYTHON:-/home/shared/audiollm/.venv/bin/python}"
RD="${RESULTS_DIR:-/home/shared/audiollm/results}"; MASTER="${MASTER_JSONL:-$RD/master_results.jsonl}"
SEED="${SEED:-0}"; read -r -a SETS_ARR <<< "${SETS:-librispeech_clean librispeech_other}"
ADAPTER="$CKPT/lora/adapter_model.safetensors"

echo "[$(date -Is)] waiting for train.py ($TRAIN_ID) to exit and $ADAPTER to be readable"
warned=0
while pgrep -f "train.py.*${TRAIN_ID}" >/dev/null || ! head -c 8 "$ADAPTER" >/dev/null 2>&1; do
  if ! pgrep -f "train.py.*${TRAIN_ID}" >/dev/null && [[ $warned == 0 ]]; then
    echo "[$(date -Is)] training finished but $ADAPTER is not readable yet (needs chmod g+r / setfacl by its owner)"; warned=1
  fi
  sleep 120
done
echo "[$(date -Is)] baseline done and checkpoint readable"

if [[ "${SKIP_BENCH:-0}" != 1 ]]; then
GPU_BUSY=$(rocm-smi --showuse 2>/dev/null | grep -o 'GPU use (%): [0-9]*' | head -1 | grep -o '[0-9]*$' || echo "?")
OTHER=$(pgrep -af "python.*(train|benchmark|eval_and_bootstrap)\.py" | grep -v bench_efficiency | wc -l || true)
"$P" scripts/bench_efficiency.py --run_dir "$CKPT" --out_dir "$RD/efficiency/${LABEL}" \
  --note "final ${LABEL}; GPU busy ${GPU_BUSY}% and ${OTHER} other python GPU jobs at start"
echo "[$(date -Is)] efficiency bench done -> $RD/efficiency/${LABEL}"
fi

CAL=data/manifests/calibration_thresholds.json
THETA=$("$P" -c "import json; print(json.load(open('$CAL'))['theta_sil'])")
SF=$("$P" -c "import json; print(json.load(open('$CAL'))['s_floor'])")
PRED=$("$P" -c "import json; print(json.load(open('$CAL'))['mel_predictor_path'])")
# Optional GRU ablation: present once the conv predictor has been promoted (keys *_gru keep the original GRU).
SF_GRU=$("$P" -c "import json; print(json.load(open('$CAL')).get('s_floor_gru', ''))")
PRED_GRU=$("$P" -c "import json; print(json.load(open('$CAL')).get('mel_predictor_path_gru', ''))")
ev() {  # ev <tag> args...
  local tag="$1"; shift
  if [[ -f "$RD/$tag/summary.json" ]]; then echo "skip $tag (exists)"; return; fi
  "$P" scripts/eval_and_bootstrap.py --run_dir "$CKPT" --tag "$tag" --results_dir "$RD" --master_jsonl "$MASTER" \
    --seed "$SEED" --sets "${SETS_ARR[@]}" "$@"
}
T="L0_${LABEL}"; BASE="${T}_no_merge_R1.00_s${SEED}"
ev "$BASE" --arm no_merge --level 0 --compressor none --retention 1.0
for R in 0.50 0.75 0.87 0.93; do
  UNI="${T}_uniform_mean_R${R}_s${SEED}"; SIL="${T}_silence_first_R${R}_s${SEED}"
  ev "$UNI" --arm uniform_mean --level 0 --compressor uniform_mean --retention "$R" --compare_against "$RD/$BASE"
  ev "$SIL" --arm silence_first --level 0 --compressor silence_first --retention "$R" --theta_sil "$THETA" \
     --compare_against "$RD/$BASE" "$RD/$UNI"
  ev "${T}_random_adjacent_R${R}_s${SEED}" --arm random_adjacent --level 0 --compressor random_adjacent \
     --retention "$R" --compare_against "$RD/$BASE" "$RD/$UNI" "$RD/$SIL"
  ev "${T}_info_if_R${R}_s${SEED}" --arm info_if --level "0+" --compressor info_if --retention "$R" \
     --s_floor "$SF" --mel_predictor "$PRED" --compare_against "$RD/$BASE" "$RD/$UNI" "$RD/$SIL"
  if [[ -n "$PRED_GRU" ]]; then
    ev "${T}_info_if_gru_R${R}_s${SEED}" --arm info_if_gru --level "0+" --compressor info_if --retention "$R" \
       --s_floor "$SF_GRU" --mel_predictor "$PRED_GRU" \
       --compare_against "$RD/$BASE" "$RD/$UNI" "$RD/$SIL" "$RD/${T}_info_if_R${R}_s${SEED}"
  fi
done
echo "[$(date -Is)] token-compression Level 0 done -> $MASTER"
