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
