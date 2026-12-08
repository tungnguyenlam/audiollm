#!/usr/bin/env python3
"""
RQ3 real-efficiency benchmark (token compression): merge overhead, prefill latency, peak VRAM, KV/cache size and end-to-end
RTF of each compressor arm on long (60-120 s) audio built by concatenating consecutive LibriSpeech test-clean
utterances of the same speaker.

Every arm runs on the same checkpoint, hardware, dtype and batch (bs = 1, so no padding), with warm-up and repeats;
we report the median and IQR. Only the compressor module is swapped between arms (the LLM is loaded once).

Measured per long utterance and arm:
  (a) merge_ms     : compression branch only (token energy + compressor forward, incl. the Mel predictor for info_if),
                     device-synchronised.
  (b) prefill_ms   : projector + compression + input layout + one LLM forward over [BOS][audio][prompt] with
                     use_cache=True (what a real request pays before the first decoded token).
      llm_prefill_ms: the LLM forward alone.
  (c) peak_vram_mb : torch.cuda.max_memory_allocated during (b), and cache_mb = bytes of every tensor held by the
                     returned past_key_values (LFM2 is hybrid: attention K/V plus short-conv states).
  (d) rtf          : wall time of a full greedy transcription (SpeechLLM.transcribe) / audio seconds.

The GPU should be otherwise idle: pass --note to record what else was running. Output: one JSON line per
(utterance, arm) in <out_dir>/raw.jsonl and an aggregated <out_dir>/summary.json + summary.md.

Usage:
    .venv/bin/python scripts/bench_efficiency.py --run_dir runs/<baseline>/epoch_4 \
        --mel_predictor runs/mel_predictor_h120_seed0/predictor.pt --out_dir results/efficiency/<tag>
"""
import argparse
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_ARMS = [
    "none:1.0",
    "uniform_mean:0.75", "uniform_mean:0.5",
    "random_adjacent:0.75", "random_adjacent:0.5",
    "silence_first:0.75", "silence_first:0.5",
    "affinity_cos:0.75", "affinity_cos:0.5",
    "info_if:0.75", "info_if:0.5",
]


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-c", "safe.directory=*", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def build_long_utterances(items, n_utts, min_sec, max_sec, seed):
    """Concatenate consecutive same-speaker utterances (sorted by id) into n_utts clips of min_sec..max_sec."""
    rng = random.Random(seed)
    by_spk = {}
    for it in sorted(items, key=lambda r: r["id"]):
        by_spk.setdefault(it["id"].split("-")[0], []).append(it)
    clips = []
    for spk in sorted(by_spk):
        target = rng.uniform(min_sec, max_sec)
        cur, cur_sec = [], 0.0
        for it in by_spk[spk]:
            if cur_sec + it["sec"] > max_sec:
                break
            cur.append(it)
            cur_sec += it["sec"]
            if cur_sec >= target:
                break
        if cur_sec >= min_sec:
            clips.append({"id": f"{spk}_long", "parts": [c["id"] for c in cur], "paths": [c["path"] for c in cur],
                          "text": " ".join(c["text"] for c in cur), "sec": cur_sec})
    rng.shuffle(clips)
    return sorted(clips[:n_utts], key=lambda c: c["id"])


def cache_nbytes(obj, seen=None, depth=0) -> int:
    """Bytes of all unique tensors reachable from a (hybrid) cache object."""
    seen = set() if seen is None else seen
    if depth > 6 or obj is None:
        return 0
    if torch.is_tensor(obj):
        key = (obj.data_ptr(), obj.numel())
        if key in seen or obj.numel() == 0:
            return 0
        seen.add(key)
        return obj.numel() * obj.element_size()
    if isinstance(obj, (list, tuple)):
        return sum(cache_nbytes(o, seen, depth + 1) for o in obj)
    if isinstance(obj, dict):
        return sum(cache_nbytes(o, seen, depth + 1) for o in obj.values())
    if hasattr(obj, "__dict__"):
        return sum(cache_nbytes(o, seen, depth + 1) for o in vars(obj).values())
    return 0


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def med_iqr(xs):
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return None
    q1, q3 = np.percentile(xs, [25, 75])
    return {"median": float(statistics.median(xs)), "iqr": float(q3 - q1), "n": len(xs)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True, help="Trained no-merge checkpoint dir (with config.json)")
    ap.add_argument("--arms", nargs="+", default=DEFAULT_ARMS, help="compressor:R pairs")
    ap.add_argument("--split", default="test-clean")
    ap.add_argument("--n_utts", type=int, default=12)
    ap.add_argument("--min_sec", type=float, default=60.0)
    ap.add_argument("--max_sec", type=float, default=120.0)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=10, help="repeats for merge and prefill timing")
    ap.add_argument("--e2e_repeats", type=int, default=2, help="repeats of full greedy transcription")
    ap.add_argument("--max_new_tokens", type=int, default=1024, help="decode cap (default config cap 256 truncates 120 s)")
    ap.add_argument("--calibration_json", default="data/manifests/calibration_thresholds.json")
    ap.add_argument("--mel_predictor", default="")
    ap.add_argument("--predictor_dtype", choices=["float64", "float32"], default="float64")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--note", default="", help="free text recorded with results (e.g. concurrent GPU jobs)")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    from audiollm import config as C
    from audiollm.compressors import build_compressor, compute_token_energy
    from audiollm.data import load_split, normalize_training_text
    from audiollm.features import LogMelFeaturizer, load_run_mvn_stats
    from audiollm.model import SpeechLLM

    run_path = Path(args.run_dir)
    saved_cfg = json.loads((run_path / "config.json").read_text())
    C.apply_config(C.with_legacy_defaults(saved_cfg))
    C.MAX_NEW_TOKENS = int(args.max_new_tokens)
    calib = json.loads(Path(args.calibration_json).read_text()) if Path(args.calibration_json).exists() else {}
    theta_sil = float(calib.get("theta_sil", C.COMPRESS_THETA_SIL))
    s_floor = float(calib.get("s_floor", C.COMPRESS_S_FLOOR))
    mel_predictor = args.mel_predictor or calib.get("mel_predictor_path", "")

    torch.manual_seed(args.seed)
    model = SpeechLLM.load(str(run_path), trainable=False)
    model.eval()
    featurizer = LogMelFeaturizer(load_run_mvn_stats(run_path))

    items = load_split(args.split)
    clips = build_long_utterances(items, args.n_utts, args.min_sec, args.max_sec, args.seed)
    print(f"[bench] {len(clips)} long clips from {args.split}: "
          f"{min(c['sec'] for c in clips):.1f}-{max(c['sec'] for c in clips):.1f}s")
    batches = []
    for clip in clips:
        wave = np.concatenate([featurizer.load_waveform(p) for p in clip["paths"]])
        feats = featurizer.from_waveform(wave)
        tgt = model.tokenizer(" " + clip["text"], add_special_tokens=False).input_ids
        batches.append({
            "features": feats.unsqueeze(0), "feature_lengths": torch.tensor([feats.shape[0]]),
            "target": [tgt], "text": [clip["text"]], "id": [clip["id"]], "sec": [clip["sec"]], "prompt_ids": [None],
        })

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw.jsonl"
    raw_f = raw_path.open("w")
    commit = git_commit()
    summary = {"git_commit": commit, "run_dir": str(run_path), "split": args.split, "n_clips": len(clips),
               "clip_secs": [round(c["sec"], 2) for c in clips], "theta_sil": theta_sil, "s_floor": s_floor,
               "mel_predictor": mel_predictor, "predictor_dtype": args.predictor_dtype, "seed": args.seed, "note": args.note,
               "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "dtype": str(C.DTYPE), "arms": {}}

    causal_lm = model.llm.get_base_model()
    for arm in args.arms:
        name, r = arm.split(":")
        r = float(r)
        C.COMPRESSOR, C.COMPRESS_RETENTION = name, r
        C.COMPRESS_THETA_SIL, C.COMPRESS_S_FLOOR, C.COMPRESS_MEL_PREDICTOR = theta_sil, s_floor, mel_predictor
        comp = build_compressor(name, model.llm.config.hidden_size, theta_sil=theta_sil, s_floor=s_floor,
                                predictor_path=mel_predictor, seed=args.seed, max_span=C.COMPRESS_MAX_SPAN,
                                predictor_dtype=args.predictor_dtype)
        model.compressor = comp.to(C.DEVICE).eval()
        rows = []
        for b in batches:
            with torch.no_grad():
                feats = b["features"].to(C.DEVICE, next(model.projector.parameters()).dtype)
                flen = b["feature_lengths"].to(C.DEVICE)
                proj = model.projector(feats, flen)
                aux = {"mel": feats, "mel_lengths": flen, "utt_ids": b["id"]}

                def run_merge():
                    if name == "none":
                        return proj.lengths
                    aux["energy"] = compute_token_energy(feats, proj.lengths, C.STACK, mel_lengths=flen)
                    return model.compressor(proj.embeds, proj.lengths, r, aux).out_lengths

                merge_ms = []
                for i in range(args.warmup + args.repeats):
                    sync(); t0 = time.perf_counter(); out_len = run_merge(); sync()
                    if i >= args.warmup:
                        merge_ms.append((time.perf_counter() - t0) * 1e3)

                prefill_ms, llm_ms, peak, cache_mb, seq_len = [], [], [], None, None
                for i in range(args.warmup + args.repeats):
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                    base_mem = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
                    sync(); t0 = time.perf_counter()
                    emb, mask, _, _ = model.build_inputs(b, is_train=False)
                    sync(); t1 = time.perf_counter()
                    out = causal_lm(inputs_embeds=emb, attention_mask=mask, use_cache=True, logits_to_keep=1)
                    sync(); t2 = time.perf_counter()
                    if i >= args.warmup:
                        prefill_ms.append((t2 - t0) * 1e3)
                        llm_ms.append((t2 - t1) * 1e3)
                        if torch.cuda.is_available():
                            peak.append((torch.cuda.max_memory_allocated() - base_mem) / 2**20)
                        cache_mb = cache_nbytes(out.past_key_values) / 2**20
                        seq_len = int(emb.shape[1])
                    del out, emb, mask

                e2e, hyp, n_gen = [], "", None
                for i in range(1 + args.e2e_repeats):  # first pass = warm-up
                    sync(); t0 = time.perf_counter()
                    hyps, _ = model.transcribe(b)
                    sync()
                    if i >= 1:
                        e2e.append(time.perf_counter() - t0)
                    hyp = hyps[0]
            ref_n, hyp_n = normalize_training_text(b["text"][0]), normalize_training_text(hyp)
            try:
                import jiwer
                wer = float(jiwer.wer(ref_n, hyp_n)) if ref_n else None
            except Exception:
                wer = None
            row = {"arm": name, "R": r, "id": b["id"][0], "sec": b["sec"][0],
                   "n_audio_in": int(proj.lengths[0]), "n_audio_out": int(out_len[0]), "seq_len": seq_len,
                   "merge_ms": statistics.median(merge_ms), "prefill_ms": statistics.median(prefill_ms),
                   "llm_prefill_ms": statistics.median(llm_ms),
                   "peak_vram_mb": statistics.median(peak) if peak else None, "cache_mb": cache_mb,
                   "e2e_s": statistics.median(e2e), "rtf": statistics.median(e2e) / b["sec"][0],
                   "hyp_words": len(hyp_n.split()), "wer_sanity": wer}
            rows.append(row)
            raw_f.write(json.dumps(row) + "\n"); raw_f.flush()
        agg = {k: med_iqr([row[k] for row in rows]) for k in
               ("merge_ms", "prefill_ms", "llm_prefill_ms", "peak_vram_mb", "cache_mb", "rtf", "seq_len")}
        agg["realized_R"] = sum(row["n_audio_out"] for row in rows) / max(1, sum(row["n_audio_in"] for row in rows))
        summary["arms"][arm] = agg
        print(f"[bench] {arm:22s} merge {agg['merge_ms']['median']:7.2f} ms | prefill {agg['prefill_ms']['median']:7.1f}"
              f" ms (llm {agg['llm_prefill_ms']['median']:6.1f}) | cache {agg['cache_mb']['median']:6.1f} MB | "
              f"peak {agg['peak_vram_mb']['median'] if agg['peak_vram_mb'] else float('nan'):7.1f} MB | "
              f"RTF {agg['rtf']['median']:.4f}", flush=True)
    raw_f.close()

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    base = summary["arms"].get("none:1.0")
    lines = ["| arm | R | realized R | merge ms | prefill ms (LLM) | Δprefill vs none | cache MB | peak VRAM MB | RTF |",
             "|---|---|---|---|---|---|---|---|---|"]
    for arm, a in summary["arms"].items():
        name, r = arm.split(":")
        rel = (f"{100 * (a['prefill_ms']['median'] / base['prefill_ms']['median'] - 1):+.1f}%" if base else "")
        pk = a["peak_vram_mb"]["median"] if a["peak_vram_mb"] else float("nan")
        lines.append(f"| {name} | {r} | {a['realized_R']:.3f} | {a['merge_ms']['median']:.2f} ± {a['merge_ms']['iqr']:.2f}"
                     f" | {a['prefill_ms']['median']:.1f} ({a['llm_prefill_ms']['median']:.1f}) | {rel} | "
                     f"{a['cache_mb']['median']:.1f} | {pk:.0f} | {a['rtf']['median']:.4f} |")
    md = (f"# Efficiency benchmark ({summary['device']}, {summary['dtype']}, bs=1)\n\n"
          f"commit `{commit}` · {len(clips)} clips {min(summary['clip_secs'])}-{max(summary['clip_secs'])} s "
          f"from {args.split} · median ± IQR over clips of per-clip medians ({args.repeats} repeats, "
          f"{args.warmup} warm-up) · note: {args.note or '-'}\n\n" + "\n".join(lines) + "\n")
    (out_dir / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
