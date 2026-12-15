# Project backlog (token compression)

This file holds options to extend or improve the research, to revisit later. The milestone report
(`report/milestone/`) names only the general next steps. Each item says why it matters and roughly what it
costs on the shared RX 9060 XT: a Schedule B run takes about 6 h, a Schedule A run 1–1.5 days, and an eval
takes 6–10 min per arm on LibriSpeech.

Status values: `open`, `running`, `done`, `dropped`. Add the date and the run id when an item changes.
Created 2026-12-15 from the milestone review of the R=0.5 results.

## A. Reliability of the current claims (highest priority)

| ID | Item | Why | Cost | Status |
|---|---|---|---|---|
| A1 | Second seed for CIF+dur (B) and uniform (B) | Only test-set sampling is measured. Training variance is unknown. | 2 × 6 h | open |
| A2 | Seed 1 of no-merge (B) | Cheapest direct estimate of run-to-run WER noise | 6 h | open |
| A3 | CIF+dur under Schedule A (4 ep from the base LLM) | Against uniform A, CIF's gain shrinks to −0.12 (n.s.) / −0.71 | 1.5 days | open |
| A4 | Ablation: CIF without the duration embedding (B) | Separates learned boundaries from the duration/energy input | 6 h | open |
| A5 | Ablation: uniform + duration/energy embedding (B) | The same question from the other side. Is the gain just side information? | 6 h | open |
| A6 | Parameter- and LR-matched control: uniform with the same +0.46 M params, compressor LR ×5 and quantity loss | CIF is not component-matched | 6 h | open |
| A7 | Ask Huy how λ=0.5 and LR mult 5 were chosen (dev or test?); commit his tree and re-run the official eval from a clean commit | Rules out selection bias; `git_dirty` on the CIF row | small | open |
| A8 | Multi-domain eval (TED-LIUM, VoxPopuli, GigaSpeech, SPGISpeech) for no-merge, uniform, silence-first and CIF (B) | Results are LibriSpeech-only so far | ~1 h | running (Huy, `results/extra4_eval`) |
| A9 | Add AMI, FLEURS, Earnings-22 and EdAcc (held out) | Proposal promise; spontaneous and accented speech | ~1–2 h | open |
| A10 | Pre-register the comparison family; apply Holm correction | Many pairwise tests, no multiplicity control | small | open |
| A11 | Re-run Level 0 from a clean commit | Level 0 rows are `git_dirty` | ~2 h | open |
| A12 | Finish the R=0.75 arms (uniform, silence-first, affinity, B) | Only R=0.5 is trained | 3 × 6 h (currently slow, ~14 h each) | running |

## B. Evaluation and analysis

| ID | Item | Why | Status |
|---|---|---|---|
| B1 | Error analysis stratified by utterance duration, speaking rate and energy, with per-bucket bootstrap | Planned in the proposal; shows where CIF helps | open |
| B2 | Boundary diagnostics: alignment of CIF and info-IF boundaries with forced-aligned word/phone boundaries; group-length histograms | Do learned boundaries track linguistic units? | open |
| B3 | Idle-GPU efficiency for CIF+dur, and end-to-end runs for the fp32 info-IF predictor | CIF merge cost was only measured under contention | open |
| B4 | Report RTFx only from the idle benchmark; drop the contended RTFx from the eval logs | The contended numbers are misleading | open |
| B5 | R=0.4 stress test for the finalists | The proposal planned it; is the ranking stable at a tighter budget? | open |
| B6 | Whisper large-v3 as an external reference row | Proposal promise; context only | open |
| B7 | Track training-dynamics evidence for the non-stationary-boundary hypothesis (how often boundaries change across checkpoints) | Explains why affinity gets worse after training | open |

## C. Stronger or cheaper token-merging methods

| ID | Item | Rationale | Status |
|---|---|---|---|
| C1 | Affinity on contextual features (hidden states after LLM layer k), not on raw projector outputs | Affinity Pooling and in-LLM merging work on contextual states; raw Mel/projector similarity is weak | open |
| C2 | Stationary boundaries: compute heuristic boundaries from a frozen copy of the projector (or from Mel only) | Tests whether moving boundaries make training harder | open |
| C3 | Curriculum: start uniform, then anneal towards adaptive boundaries | Keeps the stable grid early in training | open |
| C4 | Bounded-deviation hybrid: a uniform grid whose boundaries may shift ±k tokens by content | Keeps uniform's regularity, adds local adaptivity | open |
| C5 | Duration/energy embedding for every heuristic arm (silence-first+dur, info-IF+dur) | If side information is the active ingredient, the heuristics may catch up | open |
| C6 | CTC-supervised compressor (auxiliary CTC head; merge frames with the same label), as in Speech-LLaMA | Literature reports gains over stacking | open |
| C7 | Boundary scores trained end to end with the ASR loss (Gumbel top-k / straight-through) under the exact budget | A learned alternative to CIF with hard boundaries | open |
| C8 | DTW-supervised (ACIF) or RL-segmented (ASSET) boundaries | Stronger learned segmentation baselines | open |
| C9 | Cheaper info-IF: fp32 predictor (18 ms per clip), a smaller TCN, or a predictor on projector features | Must stay under 0.25 ms per second of audio to save time | open |
| C10 | Intermediate-layer merging (k > 0) at a matched token-layer proxy E | Proposal ablation; not done under the new contract | open |
| C11 | Native stride-16 (6.25 Hz) projector trained through the full schedule (Level 3 config exists) | Is uniform pooling handicapped compared with a native low rate? | open |

## D. Scope items from the proposal not yet started

| ID | Item | Status |
|---|---|---|
| D1 | CREMA-D emotion-retention probe (frozen features, speaker-disjoint logistic regression) | open |
| D2 | Three seeds per finalist | open (see A1–A2) |

## E. Infrastructure

| ID | Item | Why | Status |
|---|---|---|---|
| E1 | One GPU scheduler for all members; never co-locate two trainings | OOM kill of random_adjacent; slow runs | open |
| E2 | Record resume events (step, cause) in the run metadata and the results row | Two Schedule A runs were resumed | open |
| E3 | Official evals only from clean commits (`git_dirty: false`) | Reproducibility | open |
