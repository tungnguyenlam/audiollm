#!/usr/bin/env python3
"""
Unified ASR evaluation, paired cluster-bootstrap significance testing, and TOST equivalence testing
(Experiment Contract Điều khoản 5).

Uses the exact same greedy decoding (`SpeechLLM.transcribe`) and Whisper `EnglishTextNormalizer`
as `benchmark.py`, writes per-utterance JSONL under `results/<tag>/<set>.jsonl`, and appends one
structured summary line to `results/master_results.jsonl`.

Examples:
    # Evaluate a checkpoint on LibriSpeech clean & other
    .venv/bin/python scripts/eval_and_bootstrap.py \\
        --run_dir runs/<id> --arm no_merge --level 0 \\
        --sets librispeech_clean librispeech_other

    # Evaluate a Level 0 compressor override and compare against baseline
    .venv/bin/python scripts/eval_and_bootstrap.py \\
        --run_dir runs/<id> --arm silence_first --level 0 \\
        --compressor silence_first --retention 0.75 --theta_sil -0.953316 \\
        --compare_against results/L0_no_merge_R1.00_s0

    # Pure offline paired bootstrap + TOST between already-evaluated directories
    .venv/bin/python scripts/eval_and_bootstrap.py \\
        --bootstrap_only --eval_dir results/<cand_tag> \\
        --compare_against results/<ref_tag> --arm silence_first --level 0
"""
import argparse
import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------- git & naming helpers
def get_git_info() -> tuple[str, bool]:
    """Return (git_commit_sha, git_dirty)."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
            ).strip()
        )
        return commit, dirty
    except Exception:
        return "unknown", False


def set_to_filename(set_name: str) -> str:
    """Map a benchmark or split name to its JSONL filename stem."""
    return set_name.replace("/", "__")


def extract_speaker_id(utt_id: str, dataset_name: str = "") -> str:
    """
    Extract a speaker/session cluster ID when present (LibriSpeech, AMI, VoxPopuli, GigaSpeech,
    Earnings22, SPGISpeech); otherwise fall back to the utterance ID itself.
    """
    uid = str(utt_id)
    # LibriSpeech: <speaker>-<chapter>-<utt> e.g. 4507-16021-0047
    m = re.match(r"^(\d+)-\d+-\d+$", uid)
    if m:
        return m.group(1)
    # AMI: AMI_<meeting>_<headset>_<speaker>_<start>_<end>
    m = re.match(r"^AMI_[^_]+_[^_]+_([^_]+)_\d+_\d+$", uid)
    if m:
        return m.group(1)
    # VoxPopuli: <date>-<time>-PLENARY-..._<timestamp>_<seg>
    m = re.match(r"^(\d{8}-\d{4}-PLENARY[^_]*_[^_]+)_\d+$", uid)
    if m:
        return m.group(1)
    # GigaSpeech: POD1000000005_S0000339 / YOU1000000136_S0000281
    m = re.match(r"^([A-Z]+\d+)_S\d+$", uid)
    if m:
        return m.group(1)
    # Earnings22 / SPGISpeech: <call_or_doc_id>/<seg>.wav
    m = re.match(r"^([^/]+)/[^/]+$", uid)
    if m:
        return m.group(1)
    return uid


def default_tag(arm: str, level: str, retention: float, seed: int, limit: int | None = None) -> str:
    level_clean = re.sub(r"[^A-Za-z0-9._+-]+", "_", str(level)).replace("+", "p").replace("->", "_to_")
    arm_clean = re.sub(r"[^A-Za-z0-9._-]+", "_", str(arm))
    tag = f"L{level_clean}_{arm_clean}_R{retention:.2f}_s{seed}"
    if limit:
        tag += f"_limit{limit}"
    return tag


# ---------------------------------------------------------------- WER, Bootstrap, TOST
def utterance_edit_counts(norm_ref: str, norm_hyp: str) -> tuple[int, int, int, int]:
    """Return (substitutions, deletions, insertions, n_ref_words) for one normalised utterance."""
    ref_words = norm_ref.split()
    hyp_words = norm_hyp.split()
    if not ref_words:
        return 0, 0, len(hyp_words), 0
    if not hyp_words:
        return 0, len(ref_words), 0, len(ref_words)
    out = jiwer.process_words(norm_ref, norm_hyp)
    n_words = int(out.hits + out.substitutions + out.deletions)
    return int(out.substitutions), int(out.deletions), int(out.insertions), n_words


def summarize_utterance_rows(rows: list[dict], wall_sec: float | None = None) -> dict:
    """Compute corpus-level WER, S/D/I rates, duration, RTFx, realized_R, avg_merge_ms from utterance rows."""
    scored = [r for r in rows if int(r["n_words"]) > 0]
    total_s = sum(int(r["s"]) for r in scored)
    total_d = sum(int(r["d"]) for r in scored)
    total_i = sum(int(r["i"]) for r in scored)
    total_w = max(1, sum(int(r["n_words"]) for r in scored))
    total_err = total_s + total_d + total_i
    audio_sec = sum(float(r.get("sec", 0.0)) for r in rows)
    realized_r_vals = [float(r["realized_R"]) for r in rows if r.get("realized_R") is not None]
    merge_ms_vals = [float(r["merge_ms"]) for r in rows if r.get("merge_ms") is not None]

    metrics = {
        "wer": round(100.0 * total_err / total_w, 2),
        "sub": round(100.0 * total_s / total_w, 2),
        "del": round(100.0 * total_d / total_w, 2),
        "ins": round(100.0 * total_i / total_w, 2),
        "n_utt": len(scored),
        "audio_hours": round(audio_sec / 3600.0, 4),
        "rtfx": round(audio_sec / wall_sec, 1) if (wall_sec is not None and wall_sec > 0) else None,
        "realized_R": round(float(np.mean(realized_r_vals)), 4) if realized_r_vals else 1.0,
        "avg_merge_ms": round(float(np.mean(merge_ms_vals)), 4) if merge_ms_vals else 0.0,
    }
    return metrics


def tost_equivalence(delta_samples, delta_bound: float) -> dict:
    """
    Two One-Sided Tests (TOST) equivalence check via the 90% bootstrap CI of delta = cand_wer - ref_wer,
    plus two-sided 95% significance check.
    """
    arr = np.asarray(delta_samples, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("delta_samples must be non-empty")
    delta_bound = float(delta_bound)
    if delta_bound < 0.0:
        raise ValueError(f"delta_bound must be non-negative, got {delta_bound}")

    ci_90 = [float(np.percentile(arr, 5.0)), float(np.percentile(arr, 95.0))]
    ci_95 = [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
    equivalent_tost = bool(ci_90[0] >= -delta_bound and ci_90[1] <= delta_bound)
    significant_95 = bool(ci_95[1] < 0.0 or ci_95[0] > 0.0)
    return {
        "ci_95": ci_95,
        "ci_90": ci_90,
        "delta_bound": delta_bound,
        "equivalent_tost": equivalent_tost,
        "significant_95": significant_95,
    }


def paired_bootstrap_wer(
    ref_rows: list[dict],
    cand_rows: list[dict],
    n_resamples: int = 2000,
    seed: int = 2026,
    cluster_by_speaker: bool = True,
    tost_rel_delta: float = 0.03,
    tost_abs_delta: float | None = None,
) -> dict:
    """
    Paired cluster-bootstrap WER comparison between `ref_rows` and `cand_rows`.

    - Aligns strictly on matching `id`s (asserts exact ID set equality and no duplicates).
    - Resamples speaker/session clusters when `cluster_by_speaker=True` and multi-utterance
      clusters exist, otherwise resamples individual utterances.
    - Computes exact corpus-level WER `(sum_s + sum_d + sum_i) / sum_n_words * 100` on each
      resample and `delta = cand_wer - ref_wer` (negative = candidate improves over reference).
    """
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")

    ref_by_id = {}
    for row in ref_rows:
        uid = row["id"]
        if uid in ref_by_id:
            raise ValueError(f"Duplicate utterance id in ref_rows: {uid!r}")
        ref_by_id[uid] = row

    cand_by_id = {}
    for row in cand_rows:
        uid = row["id"]
        if uid in cand_by_id:
            raise ValueError(f"Duplicate utterance id in cand_rows: {uid!r}")
        cand_by_id[uid] = row

    ref_ids = set(ref_by_id)
    cand_ids = set(cand_by_id)
    if ref_ids != cand_ids:
        only_ref = sorted(ref_ids - cand_ids)[:5]
        only_cand = sorted(cand_ids - ref_ids)[:5]
        raise ValueError(
            f"Utterance ID mismatch between ref ({len(ref_ids)}) and cand ({len(cand_ids)}): "
            f"only_ref={only_ref}, only_cand={only_cand}"
        )

    aligned_ids = sorted(ref_ids)
    scored_pairs = []
    for uid in aligned_ids:
        r_row = ref_by_id[uid]
        c_row = cand_by_id[uid]
        r_words = int(r_row["n_words"])
        c_words = int(c_row["n_words"])
        if r_words != c_words:
            raise ValueError(f"Reference word count mismatch for id={uid!r}: ref={r_words} vs cand={c_words}")
        if r_words <= 0:
            continue
        r_err = int(r_row["s"]) + int(r_row["d"]) + int(r_row["i"])
        c_err = int(c_row["s"]) + int(c_row["d"]) + int(c_row["i"])
        spk = str(r_row.get("speaker_id") or extract_speaker_id(uid)) if cluster_by_speaker else uid
        scored_pairs.append((uid, spk, r_err, c_err, r_words))

    if not scored_pairs:
        raise ValueError("No non-empty reference utterances available for paired bootstrap")

    # Group into clusters (speaker/session if multi-utterance clusters exist, else utterance)
    cluster_map: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for uid, spk, r_err, c_err, n_w in scored_pairs:
        key = spk if cluster_by_speaker else uid
        cluster_map[key].append((r_err, c_err, n_w))

    has_multi_utt_clusters = cluster_by_speaker and (len(cluster_map) < len(scored_pairs))
    cluster_mode = "speaker" if has_multi_utt_clusters else "utterance"

    cluster_keys = sorted(cluster_map)
    n_clusters = len(cluster_keys)
    ref_err_c = np.array([sum(x[0] for x in cluster_map[k]) for k in cluster_keys], dtype=np.float64)
    cand_err_c = np.array([sum(x[1] for x in cluster_map[k]) for k in cluster_keys], dtype=np.float64)
    words_c = np.array([sum(x[2] for x in cluster_map[k]) for k in cluster_keys], dtype=np.float64)

    total_words = float(words_c.sum())
    ref_wer = float(ref_err_c.sum() / total_words * 100.0)
    cand_wer = float(cand_err_c.sum() / total_words * 100.0)
    delta_wer = cand_wer - ref_wer

    rng = np.random.default_rng(int(seed))
    delta_samples = np.empty(n_resamples, dtype=np.float64)
    chunk_size = max(1, min(n_resamples, 10_000_000 // max(1, n_clusters)))
    offset = 0
    while offset < n_resamples:
        b = min(chunk_size, n_resamples - offset)
        idx = rng.integers(0, n_clusters, size=(b, n_clusters))
        w_sum = np.maximum(1.0, words_c[idx].sum(axis=1))
        r_b = ref_err_c[idx].sum(axis=1) / w_sum * 100.0
        c_b = cand_err_c[idx].sum(axis=1) / w_sum * 100.0
        delta_samples[offset : offset + b] = c_b - r_b
        offset += b

    delta_bound = float(tost_abs_delta) if tost_abs_delta is not None else abs(ref_wer) * float(tost_rel_delta)
    tost = tost_equivalence(delta_samples, delta_bound)

    return {
        "ref_wer": ref_wer,
        "cand_wer": cand_wer,
        "delta_wer": delta_wer,
        "ci_95": tost["ci_95"],
        "ci_90": tost["ci_90"],
        "delta_bound": tost["delta_bound"],
        "equivalent_tost": tost["equivalent_tost"],
        "significant_95": tost["significant_95"],
        "n_utt": len(scored_pairs),
        "n_clusters": n_clusters,
        "cluster_mode": cluster_mode,
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }


# ---------------------------------------------------------------- dataset loading
def resolve_eval_sets(sets: list[str]) -> list[str]:
    """Expand 'all' / 'openasr' while preserving benchmark.py English sets and local dev splits."""
    import benchmark as B

    flat = []
    for item in sets:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                flat.append(part)
    if flat == ["all"]:
        return list(B.ALL_SETS)
    if flat == ["openasr"]:
        return list(B.OPENASR_SETS)
    return flat


def load_eval_items(set_name: str, limit: int | None = None) -> list[dict]:
    """
    Load either a benchmark.py English set (ESB / local test sets) or a local dev/test split
    (e.g. 'dev-clean', 'dev-other', 'ami_ihm/validation', 'test-clean').
    """
    import benchmark as B
    from audiollm.data import load_split

    if set_name in B.ALL_SETS:
        return B.load_set(set_name, limit=limit)

    items = load_split(set_name, lang="en")
    if not items:
        raise SystemExit(f"No items found for split {set_name!r}")
    items = sorted(items, key=lambda it: -float(it["sec"]))
    if limit:
        idxs = np.linspace(0, len(items) - 1, min(limit, len(items))).astype(int)
        items = [items[i] for i in idxs]
    return items


def load_item_waveform(item: dict, target_sr: int) -> np.ndarray:
    """Decode waveform from either ESB/parquet audio bytes or a local audio file path."""
    import benchmark as B

    if "bytes" in item and item["bytes"] is not None:
        return B.read_wav(item["bytes"], target_sr=target_sr)
    wav, sr = sf.read(item["path"], dtype="float32")
    wav = wav if wav.ndim == 1 else wav.mean(axis=1)
    if sr != target_sr:
        import soxr
        wav = soxr.resample(wav, sr, target_sr).astype(np.float32)
    return wav


# ---------------------------------------------------------------- model & inference
def load_eval_model(
    run_dir: str | Path,
    compressor: str | None = None,
    retention: float | None = None,
    max_span: int | None = None,
    theta_sil: float | None = None,
    s_floor: float | None = None,
    mel_predictor: str | None = None,
    predictor_dtype: str | None = None,
    cif_scale: bool | None = None,
    device: str | None = None,
):
    """
    Load a SpeechLLM checkpoint from `run_dir` with optional Level 0 compressor overrides applied
    purely in-memory (saved checkpoint files are never modified).
    """
    from audiollm import config as C
    from audiollm.features import LogMelFeaturizer, load_run_mvn_stats
    from audiollm.model import SpeechLLM

    run_path = Path(run_dir)
    cfg_path = run_path / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Checkpoint config.json not found in {run_path}")
    saved_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    C.apply_config(C.with_legacy_defaults(saved_cfg))
    if device:  # e.g. "cpu" / "mps" for local smoke runs; saved configs say "cuda"
        C.DEVICE = device

    if compressor is not None:
        C.COMPRESSOR = compressor
        if compressor == "none":
            C.MERGE = "none"
    if retention is not None:
        C.COMPRESS_RETENTION = float(retention)
    if max_span is not None:
        C.COMPRESS_MAX_SPAN = int(max_span)
    if theta_sil is not None:
        C.COMPRESS_THETA_SIL = float(theta_sil)
    if s_floor is not None:
        C.COMPRESS_S_FLOOR = float(s_floor)
    if mel_predictor is not None:
        C.COMPRESS_MEL_PREDICTOR = str(mel_predictor)
    if predictor_dtype is not None:
        C.COMPRESS_PREDICTOR_DTYPE = str(predictor_dtype)
    if cif_scale is not None:
        C.COMPRESS_CIF_SCALE = bool(cif_scale)

    model = SpeechLLM.load(str(run_path), trainable=False)
    model.eval()
    featurizer = LogMelFeaturizer(load_run_mvn_stats(run_path))
    return model, featurizer, saved_cfg


@torch.no_grad()
def evaluate_set(
    model,
    featurizer,
    items: list[dict],
    normalizer,
    out_jsonl: Path,
    batch_size: int = 16,
    set_name: str = "",
) -> tuple[list[dict], dict]:
    """Run greedy decoding (`SpeechLLM.transcribe`) on `items`, write per-utterance JSONL, return (rows, metrics)."""
    from audiollm import config as C
    from audiollm.data import collate_speech_batch
    from audiollm.utils import compute_context

    rows = []
    t0 = time.perf_counter()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as handle:
        for start in range(0, len(items), batch_size):
            batch_items = items[start : start + batch_size]
            collated_inputs = [
                {
                    "features": featurizer.from_waveform(load_item_waveform(it, C.SR)),
                    "target": [],
                    "text": it["text"],
                    "id": it["id"],
                    "sec": float(it["sec"]),
                }
                for it in batch_items
            ]
            batch = collate_speech_batch(collated_inputs)
            with compute_context():
                hyps, projected = model.transcribe(batch)

            comp_out = getattr(model, "last_compress_output", None)
            batch_merge_ms = float(comp_out.stats.get("merge_ms", 0.0)) if comp_out is not None else 0.0
            per_utt_merge_ms = batch_merge_ms / max(1, len(batch_items))

            for idx, (it, hyp) in enumerate(zip(batch_items, hyps)):
                norm_ref = normalizer(it["text"])
                norm_hyp = normalizer(hyp)
                sub_c, del_c, ins_c, n_words = utterance_edit_counts(norm_ref, norm_hyp)

                if comp_out is not None:
                    m_i = int(comp_out.out_lengths[idx].item())
                    spans_i = comp_out.group_spans[idx] if idx < len(comp_out.group_spans) else []
                    n_i = int(spans_i[-1][1]) if spans_i else m_i
                    utt_realized_r = float(m_i / max(1, n_i))
                else:
                    utt_realized_r = 1.0

                row = {
                    "id": str(it["id"]),
                    "speaker_id": extract_speaker_id(str(it["id"]), dataset_name=set_name),
                    "ref": it["text"],
                    "hyp": hyp,
                    "norm_ref": norm_ref,
                    "norm_hyp": norm_hyp,
                    "s": sub_c,
                    "d": del_c,
                    "i": ins_c,
                    "n_words": n_words,
                    "sec": round(float(it["sec"]), 4),
                    "realized_R": round(utt_realized_r, 6),
                    "merge_ms": round(per_utt_merge_ms, 4),
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)

    wall = time.perf_counter() - t0
    metrics = summarize_utterance_rows(rows, wall_sec=wall)
    return rows, metrics


# ---------------------------------------------------------------- JSONL IO & comparisons
def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def resolve_results_dir(spec: str, results_root: Path = Path("results")) -> Path:
    """Resolve either an explicit directory path or a bare tag under `results/`."""
    p = Path(spec)
    if p.exists():
        return p
    alt = results_root / spec
    if alt.exists():
        return alt
    raise FileNotFoundError(f"Comparison directory not found: {spec} (also checked {alt})")


def run_comparisons(
    cand_rows_by_set: dict[str, list[dict]],
    compare_against: list[str],
    n_resamples: int = 2000,
    seed: int = 2026,
    tost_rel_delta: float = 0.03,
    tost_abs_delta: float | None = None,
    results_root: Path = Path("results"),
) -> dict:
    """Run paired bootstrap + TOST against each reference directory for every common set."""
    comparisons = {}
    for ref_spec in compare_against:
        ref_dir = resolve_results_dir(ref_spec, results_root=results_root)
        ref_tag = ref_dir.name
        per_set = {}
        for set_name, cand_rows in cand_rows_by_set.items():
            ref_file = ref_dir / f"{set_to_filename(set_name)}.jsonl"
            if not ref_file.exists():
                continue
            ref_rows = read_jsonl(ref_file)
            per_set[set_name] = paired_bootstrap_wer(
                ref_rows=ref_rows,
                cand_rows=cand_rows,
                n_resamples=n_resamples,
                seed=seed,
                cluster_by_speaker=True,
                tost_rel_delta=tost_rel_delta,
                tost_abs_delta=tost_abs_delta,
            )
        comparisons[ref_tag] = per_set
    return comparisons


def append_master_jsonl(master_path: Path, record: dict) -> None:
    """Append one JSON record line to master_results.jsonl."""
    master_path.parent.mkdir(parents=True, exist_ok=True)
    with open(master_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", default="", help="Checkpoint directory (e.g. runs/<id> or runs/<id>/epoch_4)")
    ap.add_argument("--arm", default="", help="Arm label (e.g. no_merge, uniform_mean, silence_first, info_if, cif, stride16)")
    ap.add_argument("--level", default="0", help='Experiment level string ("0", "1", "0+->1", "2", "3")')
    ap.add_argument("--tag", default="", help="Output tag under results/<tag>/ (default derived from arm, level, R, seed)")
    ap.add_argument("--results_dir", default="results", help="Root results directory (default: results)")
    ap.add_argument("--sets", nargs="+", default=None,
                    help="Benchmark sets (default: librispeech_clean librispeech_other; supports all, openasr, dev-clean, dev-other, local splits)")
    ap.add_argument("--limit", type=int, default=None, help="Optional int cap per set (for fast smoke checks)")
    ap.add_argument("--batch_size", type=int, default=16, help="Eval batch size (default: 16)")
    ap.add_argument("--device", default=None,
                    help="Override the checkpoint's DEVICE (e.g. cpu or mps for local Mac smoke runs; default: as saved)")
    ap.add_argument("--seed", type=int, default=None, help="Override seed logged in metadata (default: checkpoint config SEED)")

    comp = ap.add_argument_group("Level 0 compressor overrides (applied in-memory without touching checkpoint)")
    comp.add_argument("--compressor", default=None, help="Compressor name override")
    comp.add_argument("--retention", type=float, default=None, help="Target retention ratio R in (0, 1]")
    comp.add_argument("--max_span", type=int, default=None, help="Affinity max span cap L_max")
    comp.add_argument("--theta_sil", type=float, default=None, help="Silence-first MVN energy threshold")
    comp.add_argument("--s_floor", type=float, default=None, help="InfoIF surprisal floor")
    comp.add_argument("--mel_predictor", default=None, help="Path to frozen CausalMelPredictor .pt checkpoint")
    comp.add_argument("--predictor_dtype", choices=["float64", "float32"], default=None,
                      help="InfoIF Mel predictor precision (default: the checkpoint config, else float64)")
    comp.add_argument("--cif_scale", action=argparse.BooleanOptionalAction, default=None,
                      help="CIF exact-budget scaling (--cif_scale / --no-cif_scale)")

    stat = ap.add_argument_group("Paired Bootstrap + TOST comparison")
    stat.add_argument("--compare_against", nargs="+", default=[],
                      help="One or more reference result directories (e.g. results/no_merge or bare tag)")
    stat.add_argument("--bootstrap_samples", type=int, default=2000, help="Bootstrap resamples (default: 2000)")
    stat.add_argument("--bootstrap_seed", type=int, default=2026, help="Bootstrap RNG seed (default: 2026)")
    stat.add_argument("--tost_rel_delta", type=float, default=0.03,
                      help="TOST relative WER equivalence margin (default: 0.03 = +-3%% relative)")
    stat.add_argument("--tost_abs_delta", type=float, default=None,
                      help="Optional absolute WER percentage-point margin overriding --tost_rel_delta")
    stat.add_argument("--bootstrap_only", action="store_true",
                      help="Skip GPU inference and run paired bootstrap + TOST between --eval_dir and --compare_against")
    stat.add_argument("--eval_dir", default="",
                      help="Existing results/<tag> directory to read per-set JSONLs from when --bootstrap_only is set")

    ap.add_argument("--master_jsonl", default="results/master_results.jsonl",
                    help="Master JSONL path (appends 1 JSON line per evaluated run)")
    return ap


def run_cli(argv=None) -> dict:
    from audiollm import config as C

    ap = build_parser()
    args = ap.parse_args(argv)
    results_root = Path(args.results_dir)
    git_commit, git_dirty = get_git_info()
    timestamp = datetime.now(timezone.utc).isoformat()

    if args.bootstrap_only:
        eval_dir = resolve_results_dir(args.eval_dir or args.tag, results_root=results_root)
        tag = args.tag or eval_dir.name
        existing_summary = {}
        summary_file = eval_dir / "summary.json"
        if summary_file.exists():
            existing_summary = json.loads(summary_file.read_text(encoding="utf-8"))

        if args.sets is not None:
            sets = resolve_eval_sets(args.sets)
        else:
            sets = sorted(p.stem.replace("__", "/") for p in eval_dir.glob("*.jsonl"))
            if not sets:
                raise SystemExit(f"No per-set .jsonl files found in {eval_dir}")

        rows_by_set = {}
        metrics = {}
        for s in sets:
            p = eval_dir / f"{set_to_filename(s)}.jsonl"
            if not p.exists():
                raise FileNotFoundError(f"Expected evaluation JSONL not found: {p}")
            rows = read_jsonl(p)
            rows_by_set[s] = rows
            m = summarize_utterance_rows(rows)
            prev_m = existing_summary.get("metrics", {}).get(s, {})
            if m["rtfx"] is None and prev_m.get("rtfx") is not None:
                m["rtfx"] = prev_m["rtfx"]
            metrics[s] = m

        arm = args.arm or existing_summary.get("arm") or tag
        level = args.level or existing_summary.get("level", "0")
        retention = args.retention if args.retention is not None else float(existing_summary.get("R", 1.0))
        seed = args.seed if args.seed is not None else int(existing_summary.get("seed", 0))
        run_dir_str = args.run_dir or existing_summary.get("run_dir", "")
        manifest_sha256 = existing_summary.get("manifest_sha256", "")
        extra_params = dict(existing_summary.get("extra_params", {}))
        extra_params.update({
            "bootstrap_only": True,
            "bootstrap_samples": args.bootstrap_samples,
            "bootstrap_seed": args.bootstrap_seed,
            "tost_rel_delta": args.tost_rel_delta,
            "tost_abs_delta": args.tost_abs_delta,
        })
        out_dir = eval_dir
    else:
        if not args.run_dir:
            ap.error("--run_dir is required unless --bootstrap_only is set")
        sets = resolve_eval_sets(args.sets or ["librispeech_clean", "librispeech_other"])
        model, featurizer, saved_cfg = load_eval_model(
            run_dir=args.run_dir,
            compressor=args.compressor,
            retention=args.retention,
            max_span=args.max_span,
            theta_sil=args.theta_sil,
            s_floor=args.s_floor,
            mel_predictor=args.mel_predictor,
            predictor_dtype=args.predictor_dtype,
            cif_scale=args.cif_scale,
            device=args.device,
        )
        from transformers import WhisperTokenizer
        normalizer = WhisperTokenizer.from_pretrained("openai/whisper-large-v3").normalize

        effective_comp = C.COMPRESSOR
        retention = 1.0 if effective_comp == "none" else float(C.COMPRESS_RETENTION)
        seed = args.seed if args.seed is not None else int(C.SEED)
        arm = args.arm or ("no_merge" if effective_comp == "none" else effective_comp)
        level = str(args.level)
        tag = args.tag or default_tag(arm=arm, level=level, retention=retention, seed=seed, limit=args.limit)
        out_dir = results_root / tag
        out_dir.mkdir(parents=True, exist_ok=True)
        run_dir_str = str(args.run_dir)
        manifest_sha256 = str(saved_cfg.get("TRAIN_MANIFEST_SHA256", ""))

        rows_by_set = {}
        metrics = {}
        for set_name in sets:
            items = load_eval_items(set_name, limit=args.limit)
            out_jsonl = out_dir / f"{set_to_filename(set_name)}.jsonl"
            rows, set_metrics = evaluate_set(
                model=model,
                featurizer=featurizer,
                items=items,
                normalizer=normalizer,
                out_jsonl=out_jsonl,
                batch_size=args.batch_size,
                set_name=set_name,
            )
            rows_by_set[set_name] = rows
            metrics[set_name] = set_metrics
            print(f"[eval] {tag} | {set_name}: WER={set_metrics['wer']:.2f}% "
                  f"(S={set_metrics['sub']:.2f} D={set_metrics['del']:.2f} I={set_metrics['ins']:.2f}) "
                  f"R={set_metrics['realized_R']:.4f} merge={set_metrics['avg_merge_ms']:.2f}ms "
                  f"RTFx={set_metrics['rtfx']}", flush=True)

        extra_params = {
            "compressor": effective_comp,
            "stack": int(C.STACK),
            "max_span": int(C.COMPRESS_MAX_SPAN),
            "theta_sil": float(C.COMPRESS_THETA_SIL),
            "s_floor": float(C.COMPRESS_S_FLOOR),
            "mel_predictor": str(C.COMPRESS_MEL_PREDICTOR),
            "predictor_dtype": str(C.COMPRESS_PREDICTOR_DTYPE),
            "cif_scale": bool(C.COMPRESS_CIF_SCALE),
            "batch_size": int(args.batch_size),
            "limit": args.limit,
            "bootstrap_samples": args.bootstrap_samples,
            "bootstrap_seed": args.bootstrap_seed,
            "tost_rel_delta": args.tost_rel_delta,
            "tost_abs_delta": args.tost_abs_delta,
        }
        if args.device:
            extra_params["device"] = args.device

    comparisons = {}
    if args.compare_against:
        comparisons = run_comparisons(
            cand_rows_by_set=rows_by_set,
            compare_against=args.compare_against,
            n_resamples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
            tost_rel_delta=args.tost_rel_delta,
            tost_abs_delta=args.tost_abs_delta,
            results_root=results_root,
        )
        for ref_tag, per_set in comparisons.items():
            for set_name, cmp_res in per_set.items():
                print(
                    f"[bootstrap] {tag} vs {ref_tag} | {set_name}: "
                    f"delta={cmp_res['delta_wer']:+.3f}% "
                    f"CI95=[{cmp_res['ci_95'][0]:+.3f}, {cmp_res['ci_95'][1]:+.3f}] "
                    f"CI90=[{cmp_res['ci_90'][0]:+.3f}, {cmp_res['ci_90'][1]:+.3f}] "
                    f"bound=+-{cmp_res['delta_bound']:.3f} "
                    f"TOST={cmp_res['equivalent_tost']} sig95={cmp_res['significant_95']} "
                    f"({cmp_res['cluster_mode']} clusters={cmp_res['n_clusters']})",
                    flush=True,
                )

    record = {
        "timestamp": timestamp,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "arm": arm,
        "level": level,
        "R": float(retention),
        "seed": int(seed),
        "manifest_sha256": manifest_sha256,
        "extra_params": extra_params,
        "run_dir": run_dir_str,
        "tag": tag,
        "metrics": metrics,
        "comparisons": comparisons,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.master_jsonl:
        append_master_jsonl(Path(args.master_jsonl), record)
    return record


if __name__ == "__main__":
    run_cli()
