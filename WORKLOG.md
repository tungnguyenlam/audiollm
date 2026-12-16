# Worklog

Oldest entry first; append new entries at the bottom with `cat >> WORKLOG.md`.
Never read this file whole. See "Worklog" in `AGENTS.md`.
Earlier months: `docs/worklog_archive/YYYY-MM.md`.

## 2026-12-07 - Methodology reset, Experiment Contract & 4-epoch English baseline launch
- Saved `docs/methodology-and-workplan.pdf`; wiped all legacy `runs/` and `results/`; archived November entries to `docs/worklog_archive/2026-11.md`.
- Locked Experiment Contract manifests (`scripts/build_en_manifests.py`):
  - `data/manifests/en_full_train.jsonl`: 1,741,670 utts (3,169.36 h across 9 EN splits, 1–30s), SHA-256 `2c71ae0ab255487c57f32f7127fb8fee762eb78933409a2b82363a0476ac329c`.
  - `data/manifests/calibration_512.jsonl`: 512 disjoint utts (64×8 dev splits, 0 overlap with train/dev-200/test), SHA-256 `e30540a1a59fd046ad1b9d903feb9330318891b43ff1275b90a937b6f17c63ef`; calibrated `theta_sil = -0.953316` (`data/manifests/calibration_thresholds.json`).
  - Canonical MVN: `data/manifests/mvn_en_full_n2000.pt` (2,000 utts, seed 0).
- Implemented `BaseCompressor`/`CompressOutput` (`audiollm/compressors/`) for Level 0–2 (`none`, `uniform_mean`, `random_adjacent`, `silence_first`, `affinity_cos`, `affinity_l2`, `info_if` + 1.49M `CausalMelPredictor`, `cif` 393K params warm-start), wired into `SpeechLLM`/`trainer.py`, plus `scripts/eval_and_bootstrap.py`, `scripts/calibrate_thresholds.py`, `scripts/train_mel_predictor.py`, `scripts/run_level0_sweep.sh`, and configs for Baseline 4ep, Level 1, Level 2 CIF, and Level 3 Stride-16 (6.25 Hz).
- Verified `pytest -v tests/`: 26 passed (64 subtests), including all 4 mandatory tests in `tests/test_compressors.py`.
- Launched 4-epoch 12.5 Hz baseline from Base Model (`configs/en_base_4ep_12.5hz.json`, zero augmentation, 217,708 steps, `SAVE_EPOCH_CHECKPOINTS=true`): run `20261207-155653_en_base_4ep_12.5hz_seed0` in detached `tmux -L en_base_4ep` (`en-base-4ep-tmux.scope`).

## 2026-12-07 - Root-caused step 4950 crash (ephemeral agent TMPDIR) and resumed baseline
- `20261207-155653_en_base_4ep_12.5hz_seed0` failed at step ~4950 (`16:27:57`) with `FileNotFoundError(2, 'No such file or directory')`, 1 second after `t3code-acp-1962a411.scope` exited (`16:27:56`).
- Root cause: `tmux` inherited the agent shell's ephemeral `TMPDIR=~/.t3/userdata/antigravity-tmp/.../run-*`, which gets deleted when the agent scope ends.
- Fixes: (1) updated `AGENTS.md` to require `env TMPDIR=/tmp TMUX_TMPDIR=/tmp` on all `systemd-run` + `tmux` launches; (2) updated `train.py` to log full tracebacks to `log.txt` on failure.
- Resumed `runs/20261207-155653_en_base_4ep_12.5hz_seed0` from checkpoint step 4000 (best dev-clean WER 75.90) in `tmux -L en_base_4ep` (`en-base-4ep-resume-tmux.scope`, verified `TMPDIR=/tmp`, `TMUX_TMPDIR=/tmp`, non-`t3code` cgroup, 96% GPU).

## 2026-12-08 - Khối 2 (Quý): info-IF GPU-invariance fix, Mel predictor, s_floor calibration, Level 1 configs
- Branch `quy/khoi2-compressors` (worktree `/home/shared/audiollm-quy`); base commit = verbatim snapshot of the uncommitted contract scaffold. Details: `report/khoi2/STATUS.md` on that branch.
- Kept Tùng's silence_first/random_adjacent/info_if; changes: random_adjacent vectorised 32-bit hash (no per-utt RNG loop); info_if water-filling cap alpha<=1 (sum alpha = M_i exactly, <=2 outputs/token).
- Found info_if NOT batch-invariant on the RX 9060 XT (max dz 6.5e-4, spans differ; CPU tests miss it): fp32 MIOpen GRU (|ds|~6e-5) + fp32 cumulative IF mass. Fix: fp64 predictor + own O(N) fp64 two-output IF -> 2.4e-7, spans identical. Added GPU-only invariance test. `pytest tests/`: 29 passed (all 4 mandatory).
- Same fp32 issue in shared `integrate_and_fire` for CIF (max dz 1.5-3e-4 > 1e-4 on GPU) -> flagged for Huy.
- Mel predictor (GRU-384x2, 1.49M, 120h train audio label-free, 2 ep, 4112 steps, ~40 min concurrent with baseline): calib NLL -0.554 -> `data/models/mel_predictor_h120_seed0/predictor.pt` (sha256 03bd2075...ebc1b).
- Calibration (calibration_512 only): theta_sil -0.953316 (reproduced), s_floor -45.701878 (P17.5 low-energy surprisal) -> added to `data/manifests/calibration_thresholds.json` (old copy `.pre_sfloor_20261208.json`).
- Diagnostic (calib): silence tokens = 20% of input, info_if gives them 18.4% of budget at R=0.5 (P50 floor: 17.4%) -> info_if reallocates within speech, not silence removal; corr(surprisal, energy)=0.24.
- Cost: fp64 surprisal ~230-440 ms/train step (shared GPU), ~1.4 s per 110 s clip -> measure idle, then precompute per-utterance surprisal.
- Generated Level 1 configs (clone of 4ep baseline, only compressor keys differ) + `scripts/launch_khoi2_level1.sh`, `run_khoi2_level0_infoif.sh`, `bench_efficiency.py`; smoke-tested. Nothing launched.
- Blockers: (1) `runs/*/lora/adapter_model.safetensors` mode 0600 / ACL mask --- -> unreadable to zalo, blocks Level 0 + benchmark; (2) level1_template (1ep, LR 1e-4) != 4ep no-merge baseline -> epoch budget for Level 1 needs a team decision (4ep x 6 runs ~ 5 GPU-days).
- Predictor training slowed the baseline from ~0.37 to ~0.57 s/step for ~40 min.

## 2026-12-08 - Khối 2 (Quý): provisional Level 0 on epoch 2/3, efficiency bench, predictor-cost finding

- Checkpoint permissions: safetensors writes LoRA files as 0600 whatever the umask. The fix in `SpeechLLM.save` is on
  branch quy/khoi2-compressors (0657dd5); Tùng applied it. The running baseline still has the old code, so epoch_4 needs `chmod 664`.
- Provisional Level 0 (training-free, 200 utts/set, results/provisional_ep{2,3}/, NOT master), epoch_3 WER clean/other:
  no-merge 9.3/26.6. R=.75: uniform 24.1/47.6, silence_first 21.2/39.0, random_adj 39.4/52.9, info_if 26.5/44.8.
  R=.50: uniform 60.8/76.8, silence_first 55.9/71.6, random_adj 71.8/79.4, info_if 63.7/75.1.
  silence_first < uniform everywhere (sig); info_if is not better than uniform on clean and is worse than silence_first everywhere.
- Efficiency (epoch_2, GPU shared with training, so the timings are not reportable): LFM2 cache 14.3/10.7/7.2 MB at R=1/.75/.5.
  The info-IF GRU predictor takes 2.5 s per 110 s clip (fp64 GPU), 1.2 s (fp32) and 0.4 s (CPU fp32), against a prefill
  under 100 ms. Proposal: switch to a causal Conv1D predictor (decision pending).
- Armed: scope quy-final-l0 (`scripts/run_khoi2_after_baseline.sh`) runs the idle bench and the full Level 0 into master_results.jsonl
  once the baseline exits and epoch_4 is readable. Report: /home/shared/audiollm-quy/report/khoi2/provisional_results.md

## 2026-12-08 - Retry transient audio read errors and resume baseline from step 182000

- `20261207-155653_en_base_4ep_12.5hz_seed0` failed at step 182700/217708 (epoch 3.36, 13:09:32) with `soundfile.LibsndfileError: Error opening 'data/asr_corpora/gigaspeech_m/train/audio/YOU0000009839_S0000008.flac': System error.` in DataLoader worker 4 (`audiollm/features.py:extract_log_mel_spectrogram`).
- Root cause: transient OS/memory-pressure open error (job scope peaked at 47.3G RAM + 49.9G swap during concurrent runs); the `.flac` file itself reads cleanly (`74400` samples @ 16 kHz) and had already passed 3 full epochs.
- Fix: added `read_audio_waveform()` in `audiollm/features.py` (used by `extract_log_mel_spectrogram` and `LogMelFeaturizer.load_waveform`) to catch `(sf.LibsndfileError, OSError)`, run `gc.collect()`, and retry up to 6x with exponential backoff (`0.25s -> 4.0s`), raising a clean `RuntimeError` if exhausted (also avoiding PyTorch `ExceptionWrapper`'s `LibsndfileError` `<exception str() failed>`).
- Resumed `runs/20261207-155653_en_base_4ep_12.5hz_seed0` from checkpoint step 182000 (epoch 4 batch 37435, best dev-clean WER 10.55 @ 180000) in `tmux -L en_base_4ep` (`en-base-4ep-resume2-tmux.scope`, verified non-`t3code` cgroup, `TMPDIR=/tmp`, 95% GPU, step 182050 bit-identical `loss 0.2747`, `gnorm 2.13`).

## 2026-12-09 - Khối 2 (Quý): Conv1D predictor, final Level 0 on baseline epoch_4, Level 1 queue started
- Conv1D causal Mel predictor (1.53M params, RF 125 frames; dilated convs as shifted GEMMs because MIOpen dilated
  conv1d is ~500 ms/layer): 120 h / 2 ep, calib val NLL -3.46; s_floor -46.97 (GRU -45.70) on calibration_512 only,
  theta_sil unchanged. Promoted in calibration_thresholds.json (GRU kept as *_gru; backup .pre_conv_20261208.json).
- Predictor cost per 110 s clip (idle GPU): conv fp64 116 ms / fp32 18 ms; GRU fp64 1223 ms. Idle bench epoch_4
  (results/efficiency/en_base_4ep_s0_ep4_idle*): prefill 77.8 ms -> -17.8% (R .75) / -34% (R .5); info-IF merge
  105 ms (conv fp64) vs 1077 ms (GRU), so info-IF is a net prefill LOSS unless the predictor runs in fp32.
- Final Level 0, epoch_4, full test-clean/test-other WER (master_results.jsonl, tags L0_en_base_4ep_s0_ep4_*):
  no_merge 7.85/22.48. R .93/.87/.75/.50:
  uniform 12.47/29.22, 16.16/34.41, 22.72/43.63, 57.39/73.57
  silence_first 9.58/23.96, 12.40/26.83, 19.56/36.11, 52.61/66.66  (best at every R, sig. vs uniform)
  random_adj 13.92/30.38, 20.52/36.89, 35.47/51.40, 69.95/77.98
  info_if(conv) 12.81/28.67, 16.42/31.54, 26.36/41.05, 63.24/72.62; info_if_gru 11.94/28.42 ... 61.81/72.00
  -> info-IF beats uniform on test-other at R<=.87 but not on clean; GRU slightly better than conv (sig. on clean).
- Level 1 queue launched 23:20 (scripts/launch_khoi2_level1.sh): silence_first r050 first (217,708 steps,
  ~0.27 s/step, ETA ~15:45 Dec 9), then info_if r050, random_adj r050, the three r075. Stop: touch
  results/khoi2_queue.STOP. Open: fp32 vs fp64 predictor for info_if Level 1 (fp64 ~+0.27 s/step).

## 2026-12-09 - Rename "khoi2" to English names; branch quy/token-compression published
- Branch quy/khoi2-compressors renamed to quy/token-compression and pushed to origin (no rebase: master_results.jsonl
  rows record these commit hashes). Files: scripts/*_khoi2_* -> *_compression_*, report/khoi2/ -> report/compression/
  (refs_compression.bib), TestKhoi2Refinements -> TestCompressorRefinements. "Khối 2" in comments -> "token compression".
- Level 1 queue stop file is now results/compression_queue.STOP; results/khoi2_queue.STOP is a symlink to it, so
  `touch results/compression_queue.STOP` also stops the queue already running with the old script.

## 2026-12-09 - Merged master into quy/token-compression; info-IF Level 1 switched to the fp32 predictor
- Merged master 85b199f (audio read retry, workplan PDF): code conflicts resolved to the branch (master's copies equal
  the a5f1d19 snapshot). Level 1 runs launched from now on get the retry; the running silence_first r050 does not.
- New COMPRESS_PREDICTOR_DTYPE (default float64). scripts/check_info_if_invariance.py, 512 calib utts x 12 batch
  layouts: fp64 exact (0 span mismatch, |dz| 4.8e-7, |ds| 0); fp32 0 span mismatch but |dz| 1.01e-4 > 1e-4 tolerance,
  |ds| 1.7e-2: fp32 GEMMs depend on row position/M on the RX 9060 XT (hipBLASLt and rocBLAS; chunking does not help).
- Level 0 arm info_if_fp32 (epoch_4, full sets): 12.68/28.75, 16.37/31.59, 26.29/40.99, 63.19/72.62 at R .93/.87/.75/.50;
  TOST-equivalent to fp64 info_if everywhere (|delta| <= 0.13 pp, none significant).
- Decision (Quý): info-IF Level 1 configs use float32 (~0.30 vs ~0.52 s/step; 18 vs 116 ms predictor per 110 s).
  Reported as a deviation from contract item 3. Revert before ~15:45 Dec 9 with
  `make_compression_configs.py --arms info_if --predictor_dtype float64`. Details: report/compression/STATUS.md.

## 2026-12-09 - info-IF Level 1 back to the fp64 predictor (train and eval)
- Decision (Quý): reverses the same-day fp32 choice. Both Level 1 info-IF configs
  (`configs/level1_info_if_r{050,075}_4ep_seed0.json`) now set COMPRESS_PREDICTOR_DTYPE float64, and evaluation
  reads it from the run config. Training uses fp64 too, so contract item 3 (batch invariance) holds exactly in both.
- Why: fp32 fails the 1e-4 |dz| tolerance (1.01e-4). fp32 training + fp64 eval would add a train/eval mismatch for
  info-IF only, and pair WER/latency from different settings. fp32-vs-fp64 span agreement was never measured directly.
- Cost: ~0.52 vs ~0.30 s/step, ~+13 h per info-IF run (~+27 h for r050+r075). The queue now ends around Dec 14.
- fp32 is reported only as a separately labelled deployment variant (Level 0 TOST-equivalent, 18 vs 116 ms merge).
  Details: report/compression/STATUS.md.

## 2026-12-10 - Token compression: Method, Related Work and Efficiency sections drafted
- New `report/compression/{method,related_work,efficiency}.tex` (drop-in \section files, ICML 2026 template) and
  `draft.tex` to build them alone; they replace `method_controls_infoif.tex` / `related_work_additions.tex`.
  10 new bib keys in `refs_compression.bib`. Compiles cleanly with the proposal template (6 pages incl. refs).
- Style follows the alexwang.ai associative-memory post: plain-language goal first, then math, then a reading of it;
  bold terms on first use; concrete numbers; caveats in footnotes.
- Method covers exact budget, batch invariance, calibration, all controls, info-IF (Conv1D predictor, floor,
  water-filling, IF, fp64 numerics) and Level 0/1. Affinity and learned-CIF paragraphs carry TODO(Tùng)/TODO(Huy).
- Efficiency uses the idle epoch_4 bench: prefill -18%/-34% at R .75/.5, cache 14.3->10.7->7.2 MB; merge must stay
  under ~0.25 ms per audio second at R .5; info-IF fp64 (105 ms) doubles prefill; fp32 predictor (18 ms) not yet
  benchmarked end to end.

## 2026-12-11 - Level 1 info_if r050 done (10.06/26.58); its train.py was OOM-killed in the final self-test
- `runs/20261209-174711_level1_info_if_r050_4ep_seed0` (fp64 predictor) finished 217,708 steps in 31h47m (best val
  12.04 @ 208k). Official eval (eval_and_bootstrap, tag L1_level1_info_if_r050_4ep_seed0, epoch_4): test-clean/other
  10.06 / 26.58. vs L1 silence_first r050 (9.18 / 26.01): +0.88 clean (sig95), +0.56 other (CI95 [-0.20, +1.31], n.s.).
- train.py died at 01:37:29 Dec 11 at 93% of its own test-other pass, after epoch_4 was saved. Its scope peaked at
  48.5 GB RAM + 56.7 GB swap (silence_first r050: 49.6 GB + 55.6 GB), so almost certainly the OOM killer (kernel log
  not readable without adm). No result lost: only the duplicate train.py test_results.json is missing.
- Queue moved on: random_adjacent r050 started 01:39 (30% at 06:40, ETA ~18:15 Dec 11). Now 28 GB anon at 30%;
  8 DataLoader workers hold ~2.6 GB private + 1.6 GB swap each. Host-memory growth is an open risk for the 4 remaining
  runs and for other users on the box.

## 2026-12-11 - Level 1 queue reordered: uniform and affinity_cos arms added before the r075 runs
- Decision (Quý): add Level 1 uniform_mean (fixed-rate trained control, needed for H3) and affinity_cos (best Level 0
  arm at R >= 0.75) at R 0.5 and 0.75; configs identical to the other arms except COMPRESSOR. CPU check: exact budget,
  finite grads, affinity 14 ms per batch of 16.
- New order after random_adjacent r050 (running): uniform r050, affinity_cos r050, silence_first r075, uniform r075,
  affinity_cos r075, random_adjacent r075, info_if r075 (last). Queue ends ~Dec 17 08:00 if nothing is interrupted.
- Old launcher (pid 2475881) and evaluator replaced by `tmux -L quy_l1queue` / `tmux -L quy_l1eval` (scopes
  quy_l1queue2 / quy_l1eval2). The evaluator also compares against Level 1 uniform at the same R.
- Open risk: host-RAM growth (previous runs peaked ~49 GB + ~56 GB swap) can OOM-kill a run mid-training; resume with
  scripts/resume_compression_level1.sh.

## 2026-12-12 - Level 1 queue stall, random_adjacent resumed, warm1ep schedule added for the 15/12 deadline
- random_adjacent r050 trainer was OOM-killed at 23:13 11/12 (step ~208k) while Huy's level2 CIF run shared the GPU; an orphaned DataLoader worker (PPID 1, 4 MB) kept `pgrep train.py` true, so the queue sat idle ~20 h. Resumed from the step-206k checkpoint at 21:24 12/12.
- Huy's level2_cif_dur_r050_warm1ep (1 epoch from en_base_4ep): in-trainer test 8.67 / 24.78, vs L1 silence_first r050 (4 ep from base LLM) 9.18 / 26.01. Not equal compute, so added warm1ep controls with his exact hyperparameters.
- New queue (deadline 07:00 15/12): silence_first r050 warm1ep, uniform r050 warm1ep, no_merge warm1ep, uniform r050 4ep (H3 control), affinity r050 warm1ep, silence_first/uniform/affinity r075 warm1ep. Dropped: L1 4ep affinity, silence_first/uniform/random/info_if r075 (no time).
- Launcher now ignores train.py processes under 1 GB RSS; evaluator compares within a schedule (4ep vs warm1ep); `scripts/stop_after_epoch.sh` kills a trainer after its final epoch (skips redundant self-test/benchmark). uniform r050 4ep: BENCHMARK_SETS none (post-training only).

## 2026-12-13 - Level 1 r050 results: uniform ties silence_first; extra epoch does not help no-merge
- Official eval (test-clean / test-other, R=0.5): L1 4ep random_adjacent 13.84 / 34.53 (vs silence_first +4.66 / +8.51, sig).
- warm1ep (1 ep from en_base_4ep, Huy's L2 protocol): no_merge 7.75 / 22.27 (vs 4ep no-merge -0.10 / -0.21, n.s.; TOST-equivalent on other) -> base is converged, warm1ep is an equal-compute protocol.
- warm1ep silence_first 9.48 / 26.51, uniform_mean 9.17 / 26.37: uniform - silence_first = -0.31 (CI95 -0.55..-0.06, sig) / -0.15 (TOST-equivalent). H3 not supported: silence-first selection gives no gain over fixed-rate pooling once trained.
- Huy's CIF+dur r050 warm1ep (in-trainer test, which matches official eval within 0.05 on our warm runs): 8.67 / 24.78 -> only arm so far below uniform (-0.50 / -1.59); needs its official eval_and_bootstrap row.
- L1 4ep uniform r050 at 35% (step 77k): dev tracks silence_first (dev-clean 18.8 vs 19.2 @76k). ETA ~09:00 14/12.

## 2026-12-14 - uniform r050 4ep interrupted twice; resumed; queue trimmed to the 07:00 15/12 deadline
- Trainer died near step 134.3k (early 14/12; cause not logged), resumed 10:30 from 134k with --num_workers 4 (TRAIN_EXTRA_ARGS, commit 8d62428); the host rebooted at 15:43 (step ~195k) and the GPU sat idle until 17:17, when it was resumed from 194k. ETA ~19:45.
- dev[:200] at 192k: uniform 11.43 / 19.57 vs silence_first 11.24 / 19.67 -> expected tie, consistent with warm1ep.
- Queue after it: affinity_cos r050 warm1ep (~01:30 15/12), uniform r075 warm1ep (~07:15, at risk), then silence_first r075 / affinity r075 warm1ep (past deadline).

## 2026-12-14 - Official eval of Huy's CIF+dur r050 warm1ep (run from audiollm-huy worktree, dirty tree)
- L2_level2_cif_dur_r050_warm1ep_seed0: 8.65 / 24.79 (in-trainer 8.67 / 24.78). vs uniform warm1ep -0.52 [-0.78,-0.24] / -1.58 [-1.94,-1.22]; vs silence_first warm1ep -0.83 / -1.73; vs silence_first 4ep -0.53 / -1.23; vs no_merge warm1ep +0.90 / +2.52. All sig95.
- Only arm that beats fixed-rate uniform. Open confound: learned boundaries vs duration embedding (no CIF-without-dur warm1ep run exists).
- Experiment deadline moved to 00:00 15/12: after uniform r050 4ep (~19:45) no further warm1ep run (~5.6 h) fits.

## 2026-12-15 - Overnight results (uniform 4ep, affinity warm1ep); milestone report and backlog
- L1 uniform r050 4ep: 8.77 / 25.50. silence_first is worse by +0.41 [0.11, 0.74] on clean (sig) and +0.52 [-0.08, 1.18] on other (n.s.). info-IF is +1.29 / +1.08 (sig) and random_adjacent +5.07 / +9.03.
- L1 affinity_cos r050 warm1ep: 11.99 / 30.21, i.e. +2.82 / +3.85 vs uniform warm1ep (sig). Affinity is the best Level 0 arm but the worst trained arm.
- Cross-schedule paired bootstrap (`results/analysis/milestone_cross_schedule_bootstrap.json`):
  - CIF+dur (warm1ep) vs uniform (4ep): -0.12 [-0.49, 0.23] (n.s.) / -0.71 [-1.36, -0.05].
  - uniform 4ep vs warm1ep: -0.40 / -0.87 (sig), so extra training under the compressor helps compressed arms. The schedule is a confound for the CIF claim.
- H1 (Level 0) holds, H2 holds, H3 fails for every hand-designed compressor. CIF+dur is the only arm below uniform, but it is single-seed and component-confounded.
- Milestone report: `report/milestone/` (6 pages plus references, ICML template unchanged). It includes the threats to validity and the changes since the proposal. The PDF and zip are in `/home/shared/audiollm/report/Milestone_*`. Still open: the mentor line, and each member confirming their contributions.
- Extension options moved to `docs/BACKLOG.md`. The report names next steps only in general terms.
- Running: uniform r075 warm1ep (step 8.1k/54k at 10:40, about 1.16 s/step and ETA ~14 h, because Huy's multi-domain eval shares the GPU).
## 2026-12-16 - affinity_cos r075 warm1ep resumed after reboots
- Host rebooted at 07:50 and again at 12:03 16/12. The trainer died at step ~21.25k; the last checkpoint is 20k. Resumed 12:38 from 20k with --num_workers 4 (scripts/resume_compression_level1.sh, no further configs queued) and restarted the evaluator (quy_l1eval).
- Has the GPU to itself: 0.37 s/step, ETA ~16:10 16/12.
