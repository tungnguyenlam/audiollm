#!/usr/bin/env bash
# Token-compression end-to-end GPU queue (2026-12-08), run once inside its own systemd scope + tmux. Every step runs back to back
# on the shared GPU, so it never idles and no two token-compression jobs contend:
#   0. wait for the running idle efficiency bench (tmux socket quy_bench) to finish
#   1. train the causal Conv1D Mel predictor (same 120 h / 2 epochs / batch 32 / seed 0 as the GRU)
#   2. publish it to data/models/mel_predictor_conv_h120_seed0/
#   3. calibrate s_floor for it on calibration_512 ONLY, then promote it in calibration_thresholds.json
#      (the GRU values stay as *_gru keys; the previous file is backed up)
#   4. regenerate the info_if Level 1 configs (conv predictor + its s_floor)
#   5. microbenchmark GRU vs conv predictor (idle GPU)
#   6. idle-GPU efficiency bench on the final baseline epoch_4 (conv info-IF; plus a GRU info-IF run for the ablation)
#   7. final Level 0 on epoch_4: no_merge, uniform, silence_first, random_adjacent, info_if (conv), info_if_gru
#      x R in {.93, .87, .75, .50}, full LibriSpeech test-clean + test-other -> master_results.jsonl
#   8. Level 1 queue: 4-epoch runs from the no-merge baseline config, R = 0.50 first, then R = 0.75
# If any conv step (1-4) fails, the pipeline logs it and continues with the GRU predictor, so later steps still run.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P="${PYTHON:-/home/shared/audiollm/.venv/bin/python}"
RD=/home/shared/audiollm/results
CAL=data/manifests/calibration_thresholds.json
GRU=data/models/mel_predictor_h120_seed0/predictor.pt
RUN_DIR=runs/mel_predictor_conv_h120_seed0
DEST=data/models/mel_predictor_conv_h120_seed0
EP4=runs/en_base_4ep_s0_ep4
log() { echo "[$(date -Is)] $*"; }

log "0. waiting for the idle bench (quy_bench) to finish"
while tmux -L quy_bench has-session -t bench 2>/dev/null; do sleep 30; done

CONV_OK=1
if [[ -f "$RUN_DIR/predictor.summary.json" ]]; then
  log "1. conv predictor already trained ($RUN_DIR)"
else
  log "1. training conv predictor"
  mkdir -p "$RUN_DIR"
  "$P" scripts/train_mel_predictor.py --arch conv --hours 120 --epochs 2 --batch_size 32 --seed 0 \
    --out "$RUN_DIR/predictor.pt" 2>&1 | tee "$RUN_DIR/log.txt" || CONV_OK=0
  [[ -f "$RUN_DIR/predictor.summary.json" ]] || CONV_OK=0
fi

if ((CONV_OK)); then
  log "2. publishing conv predictor to $DEST"
  mkdir -p "$DEST" && cp "$RUN_DIR/predictor.pt" "$RUN_DIR/predictor.summary.json" "$RUN_DIR/log.txt" "$DEST/" \
    && chmod 664 "$DEST"/* || CONV_OK=0
fi

if ((CONV_OK)); then
  log "3. calibrating s_floor for the conv predictor (calibration_512 only)"
  "$P" scripts/calibrate_thresholds.py --mel_predictor "$DEST/predictor.pt" \
    --out data/manifests/calibration_thresholds_conv.json || CONV_OK=0
fi
if ((CONV_OK)); then
  "$P" - "$CAL" data/manifests/calibration_thresholds_conv.json "$DEST/predictor.pt" <<'EOF' || CONV_OK=0
import hashlib, json, shutil, sys, time
cal_path, conv_path, pred_path = sys.argv[1:4]
cur, new = json.load(open(cal_path)), json.load(open(conv_path))
assert abs(float(new["theta_sil"]) - float(cur["theta_sil"])) < 1e-9, "theta_sil changed: calibration split mismatch?"
pred_keys = [k for k in new if k == "s_floor" or "surprisal" in k or k in ("mel_predictor_path", "n_low_energy_tokens")]
if "mel_predictor_path_gru" not in cur:  # first promotion: keep the GRU values and a backup
    shutil.copy(cal_path, cal_path.replace(".json", f".pre_conv_{time.strftime('%Y%m%d')}.json"))
    for k in pred_keys + ["mel_predictor_sha256"]:
        if k in cur:
            cur[k + "_gru"] = cur[k]
for k in pred_keys:
    cur[k] = new[k]
cur["mel_predictor_path"] = pred_path
cur["mel_predictor_sha256"] = hashlib.sha256(open(pred_path, "rb").read()).hexdigest()
cur["mel_predictor_type"] = "conv"
json.dump(cur, open(cal_path, "w"), indent=2)
open(cal_path, "a").write("\n")
print(json.dumps({k: cur[k] for k in ("s_floor", "s_floor_gru", "mel_predictor_path", "mel_predictor_path_gru")}))
EOF
fi
if ((CONV_OK)); then
  log "4. regenerating info_if Level 1 configs with the conv predictor"
  "$P" scripts/make_compression_configs.py --arms info_if || log "config regeneration FAILED (info_if configs keep the GRU)"
else
  log "conv predictor steps FAILED: info-IF stays on the GRU predictor"
fi

log "5. predictor microbenchmark"
PREDS=("$GRU"); ((CONV_OK)) && PREDS+=("$DEST/predictor.pt")
"$P" scripts/bench_mel_predictor.py --predictors "${PREDS[@]}" --out "$RD/efficiency/predictor_microbench.json" \
  || log "microbench FAILED"

log "6. idle efficiency bench on epoch_4"
"$P" scripts/bench_efficiency.py --run_dir "$EP4" --out_dir "$RD/efficiency/en_base_4ep_s0_ep4_idle" \
  --note "idle GPU, final baseline epoch_4; info_if predictor from $CAL" || log "bench FAILED"
if ((CONV_OK)); then
  "$P" scripts/bench_efficiency.py --run_dir "$EP4" --arms none:1.0 info_if:0.75 info_if:0.5 --mel_predictor "$GRU" \
    --out_dir "$RD/efficiency/en_base_4ep_s0_ep4_idle_infoif_gru" --note "idle GPU, epoch_4, GRU predictor ablation" \
    || log "GRU bench FAILED"
fi

log "7. final Level 0 on epoch_4 -> master_results.jsonl"
SKIP_BENCH=1 scripts/run_compression_after_baseline.sh "$EP4" en_base_4ep_s0_ep4 20261207-155653_en_base_4ep_12.5hz_seed0 \
  || log "Level 0 FAILED (see above)"

log "8. Level 1 queue (4 epochs; R=0.50 then R=0.75)"
scripts/launch_compression_level1.sh \
  configs/level1_silence_first_r050_4ep_seed0.json configs/level1_info_if_r050_4ep_seed0.json \
  configs/level1_random_adjacent_r050_4ep_seed0.json configs/level1_silence_first_r075_4ep_seed0.json \
  configs/level1_info_if_r075_4ep_seed0.json configs/level1_random_adjacent_r075_4ep_seed0.json
log "pipeline done: all Level 1 runs launched (scripts/eval_compression_level1.sh evaluates them as they finish)"
