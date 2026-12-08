#!/usr/bin/env python3
"""
Microbenchmark the frozen info-IF Mel predictor(s) on long inputs: wall time of one forward pass per clip for each
checkpoint x device x dtype, plus the parameter count. Run on an idle GPU.

    .venv/bin/python scripts/bench_mel_predictor.py --predictors data/models/mel_predictor_h120_seed0/predictor.pt \
        data/models/mel_predictor_conv_h120_seed0/predictor.pt --out results/efficiency/predictor_microbench.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audiollm.compressors.info_if import load_mel_predictor_checkpoint


def time_forward(model, x, device, reps):
    with torch.no_grad():
        model(x)  # warm-up (kernel selection)
        if device == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(reps):
            t = time.perf_counter()
            model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t) * 1000)
    times.sort()
    return times[len(times) // 2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictors", nargs="+", required=True)
    ap.add_argument("--seconds", type=float, nargs="+", default=[10.0, 60.0, 110.0], help="clip lengths (100 frames/s)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--cpu_threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.cpu_threads)

    devices = (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]
    rows = []
    for path in args.predictors:
        base = load_mel_predictor_checkpoint(path).eval()
        kind = base.arch_dict()["type"]
        n_params = sum(p.numel() for p in base.parameters())
        for device in devices:
            for dtype in (torch.float64, torch.float32):
                model = load_mel_predictor_checkpoint(path).to(device=device, dtype=dtype).eval()
                for sec in args.seconds:
                    x = torch.randn(1, int(sec * 100), model.input_dim, device=device, dtype=dtype)
                    ms = time_forward(model, x, device, args.reps)
                    row = {"predictor": path, "type": kind, "params": n_params, "device": device,
                           "dtype": str(dtype).replace("torch.", ""), "clip_s": sec, "ms": round(ms, 2)}
                    rows.append(row)
                    print(f"{kind:4s} {device:4s} {row['dtype']:7s} {sec:6.1f}s  {ms:9.2f} ms", flush=True)
    meta = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__, "cpu_threads": args.cpu_threads, "reps": args.reps}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"meta": meta, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
