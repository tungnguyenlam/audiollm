# Training Datasets (Used vs. Total Available)

Last verified against local manifests (`data/LibriSpeech/*/manifest.jsonl`, `data/asr_corpora/*/*/manifest.jsonl`), [`audiollm/data.py`](../audiollm/data.py), and [`results/vi_en_replay_20261108/duration_totals.json`](../results/vi_en_replay_20261108/duration_totals.json) on 2026-11-15.

`train.py` filters every training split to utterances with non-empty normalized transcripts and duration in `[MIN_TRAIN_SEC, MAX_TRAIN_SEC]` = `[1.0, 30.0]` seconds.

---

## 1. English Baseline Mix (`Stage C`)

Active baseline for the audio-token merging research track: run `20261106-101155_mix3200h_conv_stack8_stageC_55k` (3 full epochs over the 9-split English mix; see [`runs/20261106-101155_mix3200h_conv_stack8_stageC_55k/config.json`](../runs/20261106-101155_mix3200h_conv_stack8_stageC_55k/config.json)).

| Split | Used in Training (1–30 s) | Eligible Utterances | Train Split Raw (On Disk) | On-Disk All Splits | Full Upstream Dataset Total |
|---|---:|---:|---:|---:|---|
| `gigaspeech_m/train` (GigaSpeech) | 990.21 h | 868,375 | 999.95 h | 1,011.31 h *(train + val)* | **10,000 h** labelled (+33k h unlabelled); subset `M` downloaded |
| `train-other-500` (LibriSpeech) | 496.86 h | 148,686 | 496.86 h | 982.31 h *(all 7 LS splits)* | **~982 h** full LibriSpeech (961.06 h train + 21.25 h dev/test) |
| `train-clean-360` (LibriSpeech) | 363.61 h | 104,014 | 363.61 h | *(included in 982.31 h above)* | *(part of ~982 h LibriSpeech)* |
| `train-clean-100` (LibriSpeech) | 100.59 h | 28,539 | 100.59 h | *(included in 982.31 h above)* | *(part of ~982 h LibriSpeech)* |
| `voxpopuli_en/train` (VoxPopuli EN) | 488.18 h | 175,002 | 501.27 h | 505.98 h *(train + val)* | **~543 h** transcribed English |
| `tedlium3/train` (TED-LIUM 3) | 453.81 h | 268,248 | 453.81 h | 455.41 h *(train + val)* | **~452–455 h** |
| `spgispeech_s/train` (SPGISpeech) | 196.24 h | 77,073 | 196.24 h | 229.56 h *(train + val)* | **~5,000 h** full corpus; subset `S` downloaded |
| `ami_ihm/train` (AMI IHM) | 72.42 h | 69,137 | 77.89 h | 86.83 h *(train + val)* | **~100 h** full AMI |
| `fleurs_en/train` (FLEURS `en_us`) | 7.44 h | 2,596 | 7.49 h | 8.54 h *(train + val)* | **~12 h** full `en_us` (test split is in `data/esb/`) |
| **Total (9 splits)** | **3,169.36 h** | **1,741,670** | **3,197.71 h** | **3,279.94 h** | **~17,090+ h** across upstream corpora |

*Note: If `train.py` is run without `--config` or `--train_split`, [`audiollm/config.py`](../audiollm/config.py) defaults to the smaller 4-split mix `train-clean-100+train-clean-360+ami_ihm/train+fleurs_en/train` (**544.06 h** eligible / 204,286 utterances).*

---

## 2. Vietnamese + 20% English Replay Mix (`vi_full_en20` / `vi_full_en20_zac8`)

Used by the most recent completed run `20261110-072427_vi_full_en20_zac8` (`runs/latest`; [`configs/vi_full_en20_zac8.json`](../configs/vi_full_en20_zac8.json)), and the unweighted base mix [`configs/vi_full_en20.json`](../configs/vi_full_en20.json). The ZAC 2026 track was paused on 2026-11-11 in favor of returning to the merging research.

- **Primary Vietnamese splits:** 7 splits totaling **722.15 h** eligible (**277,723** utterances) base. In `vi_full_en20_zac8`, `zac2026/train` is repeated `×8` (`*8`), giving **755.86 h** (**302,587** utterances) per epoch before replay.
- **English replay (`REPLAY_FRACTION: 0.2`):** Cycles without replacement through the full **3,169.36 h / 1,741,670-utterance** English catalog in Section 1, drawing 20% of each epoch's utterances (`69,431` EN utts/epoch unweighted; `75,647` EN utts/epoch with `zac2026/train*8`).

| Split | Used in Training (1–30 s) | Eligible Utterances | Train Split Raw (On Disk) | On-Disk All Splits | Full Upstream Dataset Total |
|---|---:|---:|---:|---:|---|
| `phoaudiobook_200h/train` (PhoAudiobook) | 421.38 h | 129,900 | 421.38 h | 423.07 h *(train + val + test)* | **1,494 h** (940 h base + 554 h short; first 100 train shards downloaded) |
| `vlsp2020_100h/train` (VLSP 2020 VinAI) | 98.51 h | 55,483 | 101.38 h | 101.38 h *(train only)* | **~100 h** (101.38 h) |
| `lsvsc/train` (LSVSC) | 80.60 h | 45,357 | 80.63 h | 100.66 h *(train + val + test)* | **~100 h** (100.66 h) |
| `vimd/train` (ViMD) | 77.65 h | 14,578 | 81.43 h | 102.56 h *(train + val + test)* | **102.6 h** (102.56 h) |
| `fpt_fosd/train` (FPT FOSD) | 30.15 h | 25,863 | 30.18 h | 30.18 h *(train only)* | **~30 h** (30.18 h) |
| `fleurs_vi/train` (FLEURS `vi_vn`) | 9.04 h | 2,990 | 9.08 h | 13.27 h *(train + val + test)* | **~12 h** (13.27 h) |
| `zac2026/train` (ZAC 2026) | 4.82 h *(×8 = 38.53 h in `zac8`)* | 3,552 *(×8 = 28,416)* | 4.82 h | 9.59 h *(train + dev + holdout + public_test)* | **9.59 h** local ZAC dataset |
| **Total Vietnamese (base)** | **722.15 h** | **277,723** | **728.89 h** | **780.71 h** | **~1,848–1,852 h** across upstream corpora |

*Eval-only Vietnamese corpus on disk:* `gigaspeech2_vi` has **21.25 h** unpacked (`10.23 h` validation + `11.02 h` test) out of **6,039 h** refined upstream; it has no local training split.
