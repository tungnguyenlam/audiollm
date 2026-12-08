# Token-compression provisional results (2026-12-08, intermediate checkpoints)

PROVISIONAL: these numbers come from intermediate no-merge checkpoints (epoch_2, epoch_3) of
`20261207-155653_en_base_4ep_12.5hz_seed0`, while that run was still training. They are written only to
`results/provisional_<ep>/provisional.jsonl`, never to `master_results.jsonl`. The final Level 0 sweep on epoch_4
(full test sets, master JSONL) is armed in `scripts/run_compression_after_baseline.sh`.

## Level 0 (training-free), epoch_2

Corpus WER (%) on 200 evenly spaced utterances per set (`--limit 200`). Realized R is 0.744 for target 0.75 and 0.496
for target 0.50, because of the per-utterance floor.

| R | arm | test-clean | test-other |
|---|---|---|---|
| 1.00 | no-merge | 12.79 | 33.22 |
| 0.75 | uniform_mean | 32.16 | 54.99 |
| 0.75 | silence_first | **27.82** | **45.69** |
| 0.75 | random_adjacent | 43.96 | 57.89 |
| 0.75 | info_if | 31.96 | 49.82 |
| 0.50 | uniform_mean | 64.10 | 79.41 |
| 0.50 | silence_first | **60.23** | **73.49** |
| 0.50 | random_adjacent | 74.15 | 79.27 |
| 0.50 | info_if | 66.39 | 76.23 |

Paired speaker-cluster bootstrap (95% CI on ΔWER, absolute):

- **silence_first vs uniform:** better on both sets at both R (R = 0.75: −4.3 / −9.3; R = 0.50: −3.9 / −5.9). All are significant.
- **info_if vs uniform:** test-other is better (−5.2 at 0.75, −3.2 at 0.50; significant). test-clean shows no difference
  (−0.2 at 0.75, +2.3 at 0.50; not significant).
- **info_if vs silence_first:** worse at both R on both sets (+2.7 to +6.2; significant).
- **random_adjacent vs uniform:** worse on test-clean (+11.8 / +10.1); not significant on test-other.

Reading: without training, silence-first is the best data-independent allocation, and info-IF is the second best.
Every arm loses heavily at Level 0 (uniform at R = 0.75 adds +19 WER), so Level 1 training is what decides the
ranking. TOST equivalence fails everywhere, as expected at Level 0.

## Level 0, epoch_3 (same protocol)

| R | arm | test-clean | test-other |
|---|---|---|---|
| 1.00 | no-merge | 9.31 | 26.62 |
| 0.75 | uniform_mean | 24.08 | 47.60 |
| 0.75 | silence_first | **21.19** | **39.01** |
| 0.75 | random_adjacent | 39.40 | 52.87 |
| 0.75 | info_if | 26.52 | 44.77 |
| 0.50 | uniform_mean | 60.82 | 76.80 |
| 0.50 | silence_first | **55.89** | **71.56** |
| 0.50 | random_adjacent | 71.83 | 79.35 |
| 0.50 | info_if | 63.70 | 75.09 |

The ranking from epoch_2 holds: silence_first < uniform (−2.9 to −8.6, all significant) and random_adjacent > uniform
(all significant). info_if is **worse** than uniform on test-clean at epoch_3 (+2.4 / +2.9, significant), and only
non-significantly better on test-other (−2.8 / −1.7). info_if remains worse than silence_first everywhere (+3.5 to
+7.8). Reading: training-free, the surprisal allocation does not beat a pure silence prior. Whether it helps once the
LLM adapts (Level 1) is still open.

## Efficiency, epoch_2 (`results/efficiency/ep2_contended/summary.md`)

There are 12 test-clean clips of 82–119 s each (bs = 1, bf16). The GPU was **shared with baseline training**, so the
timings are contended and not reportable. The cache size and the predictor cost are robust.

| arm | R | KV + conv cache MB | merge ms / clip |
|---|---|---|---|
| none | 1.00 | 14.3 | 0 |
| uniform / random_adjacent / silence_first / affinity_cos | 0.75 | 10.7 | 3–5 |
| same | 0.50 | 7.2 | 3–5 |
| info_if | 0.75 / 0.50 | 10.7 / 7.2 | **~3,400–3,500** |

**The info-IF predictor cost cancels the gain.** The LFM2 cache shrinks exactly with R (14.3 → 10.7 → 7.2 MB, so the
attention K/V part is linear in N). The prefill saving that compression can buy is under 100 ms per 110 s clip.
Microbenchmark of the 2-layer GRU-384 predictor alone on a 110 s input (11,000 frames):

| device and precision | ms / clip |
|---|---|
| GPU fp64 (current; needed for exact batch invariance) | 2,461 |
| GPU fp32 | 1,245 |
| GPU bf16 | 848 |
| CPU fp32 | 411 |

A GRU runs over 11 k frames one step at a time, and no precision or device change closes a 10–25× gap. Options:

1. **Causal Conv1D (TCN) predictor:** dilated causal convolutions (workplan-allowed alternative), parallel over time, so
   expected to cost a few ms. It needs retraining (~0.5 GPU-h), re-calibrating s_floor on calibration_512, and
   regenerating the info-IF configs. Exact batch invariance is easier too (no recurrent kernel).
2. **Report info-IF accuracy with the GRU and its cost honestly:** precomputing surprisal is exact for training
   throughput, but it is not a valid inference-cost claim.
