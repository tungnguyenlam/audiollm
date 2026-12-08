#!/usr/bin/env python3
"""
Real-data batch-invariance check for the info-IF compressor at a given Mel predictor precision (Experiment Contract
item 3). Every calibration_512 utterance is compressed alone and inside several padded batches of different
composition (random shuffles + length-sorted), on the GPU, and we report:
  - span mismatches: utterances whose group_spans differ between alone and batched (must be 0)
  - max |z_alone - z_batched| over valid output slots (must be < 1e-4, as in tests/test_compressors.py)
  - max |s_alone - s_batched| of the raw token surprisal (diagnostic)
Uses audio only (no transcripts). h is a fixed random [N, D] per utterance: only the IF weights depend on the
predictor, so spans and z differences come from the surprisal alone.

    .venv/bin/python scripts/check_info_if_invariance.py --predictor_dtype float32 \
        --out results/efficiency/info_if_invariance_fp32.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audiollm import config as C
from audiollm.compressors.info_if import InfoIFCompressor
from audiollm.features import LogMelFeaturizer

CAL = "data/manifests/calibration_512.jsonl"


def pad_batch(items, dev):
    """items: list of (mel [T, F], h [N, D]) -> padded mel, mel_lengths, h, lengths (padding filled with garbage)."""
    t_max = max(m.shape[0] for m, _ in items)
    n_max = max(h.shape[0] for _, h in items)
    b, f, d = len(items), items[0][0].shape[1], items[0][1].shape[1]
    mel = torch.full((b, t_max, f), 7.0, dtype=torch.float32)
    hh = torch.full((b, n_max, d), -3.0, dtype=torch.float32)
    for i, (m, h) in enumerate(items):
        mel[i, :m.shape[0]] = m
        hh[i, :h.shape[0]] = h
    mel_len = torch.tensor([m.shape[0] for m, _ in items])
    lens = torch.tensor([h.shape[0] for _, h in items])
    return mel.to(dev), mel_len.to(dev), hh.to(dev), lens.to(dev)


@torch.no_grad()
def run(comp, items, r, dev):
    mel, mel_len, h, lens = pad_batch(items, dev)
    out = comp(h, lens, retention=r, aux_features={"mel": mel, "mel_lengths": mel_len})
    s = comp.predictor.token_surprisal(mel.to(next(comp.predictor.parameters()).dtype), lens, stack=comp.stack,
                                       mel_lengths=mel_len).double().cpu()
    return out, s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibration_json", default="data/manifests/calibration_thresholds.json")
    ap.add_argument("--mel_predictor", default="", help="default: mel_predictor_path in --calibration_json")
    ap.add_argument("--predictor_dtype", choices=["float64", "float32"], required=True)
    ap.add_argument("--retentions", type=float, nargs="+", default=[0.75, 0.5])
    ap.add_argument("--batch_sizes", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--shuffles", type=int, default=3, help="random batch compositions per batch size")
    ap.add_argument("--limit", type=int, default=0, help="first N calibration utterances (0 = all 512)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    calib = json.loads(Path(args.calibration_json).read_text())
    pred_path = args.mel_predictor or calib["mel_predictor_path"]
    featurizer = LogMelFeaturizer(torch.load(calib.get("mvn_path", "data/manifests/mvn_en_full_n2000.pt"),
                                             map_location="cpu", weights_only=True))
    recs = [json.loads(line) for line in open(CAL) if line.strip()]
    if args.limit:
        recs = recs[:args.limit]
    gen = torch.Generator().manual_seed(0)
    items = []
    for rec in recs:
        mel = featurizer(rec["path"]).float()
        n_tok = (mel.shape[0] + C.STACK - 1) // C.STACK
        items.append((mel, torch.randn(n_tok, 64, generator=gen)))
    print(f"[inv] {len(items)} utterances, predictor {pred_path} in {args.predictor_dtype} on {dev}", flush=True)

    comp = InfoIFCompressor(predictor_path=pred_path, s_floor=float(calib["s_floor"]), stack=C.STACK,
                            mel_dim=C.N_MELS, predictor_dtype=args.predictor_dtype).to(dev).eval()
    t0 = time.time()
    report = {"predictor": pred_path, "predictor_dtype": args.predictor_dtype, "s_floor": float(calib["s_floor"]),
              "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "torch": torch.__version__,
              "n_utt": len(items), "batch_sizes": args.batch_sizes, "shuffles": args.shuffles, "per_R": {}}
    for r in args.retentions:
        alone = [run(comp, [it], r, dev) for it in items]
        mism, zdiff, sdiff, n_cmp = set(), 0.0, 0.0, 0
        layouts = []
        for bs in args.batch_sizes:
            for k in range(args.shuffles):
                layouts.append(torch.randperm(len(items), generator=torch.Generator().manual_seed(1000 * bs + k)).tolist())
            layouts.append(sorted(range(len(items)), key=lambda i: -items[i][0].shape[0]))  # length-sorted, like buckets
            for order in layouts[-(args.shuffles + 1):]:
                for start in range(0, len(order), bs):
                    idx = order[start:start + bs]
                    out_b, s_b = run(comp, [items[i] for i in idx], r, dev)
                    for j, i in enumerate(idx):
                        out_1, s_1 = alone[i]
                        n_i, m_i = items[i][1].shape[0], int(out_1.out_lengths[0])
                        n_cmp += 1
                        if out_1.group_spans[0] != out_b.group_spans[j]:
                            mism.add(i)
                        zdiff = max(zdiff, (out_1.z[0, :m_i].float() - out_b.z[j, :m_i].float()).abs().max().item())
                        sdiff = max(sdiff, (s_1[0, :n_i] - s_b[j, :n_i]).abs().max().item())
        report["per_R"][str(r)] = {"comparisons": n_cmp, "span_mismatch_utts": sorted(mism),
                                   "n_span_mismatch_utts": len(mism), "max_abs_z_diff": zdiff,
                                   "max_abs_surprisal_diff": sdiff}
        print(f"[inv] R={r}: {n_cmp} comparisons, span-mismatch utterances={len(mism)}, max|dz|={zdiff:.3e}, "
              f"max|ds|={sdiff:.3e}", flush=True)
    ok = all(v["n_span_mismatch_utts"] == 0 and v["max_abs_z_diff"] < 1e-4 for v in report["per_R"].values())
    report["pass"] = ok
    report["elapsed_s"] = round(time.time() - t0, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(f"[inv] {'PASS' if ok else 'FAIL'} -> {args.out}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
