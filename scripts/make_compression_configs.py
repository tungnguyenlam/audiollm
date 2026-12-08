#!/usr/bin/env python3
"""
Generate token-compression Level 1 training configs (silence_first, random_adjacent, info_if x R x seed) from the no-merge
baseline config, changing ONLY the compressor keys, RUN_NAME and SEED. Thresholds are read from the calibration JSON
(never hand-copied), so every arm shares the baseline's manifest + SHA-256, sample order (SHUFFLE_SEED_OFFSET), optimizer,
LR schedule and epoch budget (Experiment Contract item 5).

Usage:
    .venv/bin/python scripts/make_compression_configs.py                       # base = configs/en_base_4ep_12.5hz.json
    .venv/bin/python scripts/make_compression_configs.py --base configs/level1_template.json --tag 1ep
"""
import argparse
import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ARMS = ("silence_first", "random_adjacent", "info_if")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="configs/en_base_4ep_12.5hz.json", help="no-merge baseline config to clone")
    ap.add_argument("--calibration_json", default="data/manifests/calibration_thresholds.json")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--retentions", nargs="+", type=float, default=[0.75, 0.5])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--tag", default="4ep", help="schedule tag in RUN_NAME / file name")
    ap.add_argument("--out_dir", default="configs")
    ap.add_argument("--predictor_dtype", choices=["float64", "float32"], default="float64",
                    help="info_if Mel predictor precision (COMPRESS_PREDICTOR_DTYPE)")
    args = ap.parse_args()

    base = json.loads((REPO_ROOT / args.base).read_text())
    if base.get("COMPRESSOR", "none") != "none":
        raise SystemExit(f"--base must be a no-merge config, got COMPRESSOR={base['COMPRESSOR']!r}")
    calib = json.loads((REPO_ROOT / args.calibration_json).read_text())
    if "info_if" in args.arms and "s_floor" not in calib:
        raise SystemExit("calibration JSON has no s_floor: run scripts/calibrate_thresholds.py --mel_predictor ... first")
    predictor = calib.get("mel_predictor_path", "")
    pred_sha = sha256(REPO_ROOT / predictor)[:16] if predictor and (REPO_ROOT / predictor).exists() else ""

    written = []
    for arm in args.arms:
        for r in args.retentions:
            for seed in args.seeds:
                cfg = dict(base)
                rtag = f"r{int(round(r * 100)):03d}"
                cfg.update({
                    "RUN_NAME": f"level1_{arm}_{rtag}_{args.tag}_seed{seed}",
                    "SEED": seed,
                    "COMPRESSOR": arm,
                    "COMPRESS_RETENTION": r,
                    "COMPRESS_THETA_SIL": float(calib["theta_sil"]),
                    "COMPRESS_S_FLOOR": float(calib.get("s_floor", 0.0)) if arm == "info_if" else 0.0,
                    "COMPRESS_MEL_PREDICTOR": predictor if arm == "info_if" else "",
                })
                if arm == "info_if":
                    cfg["COMPRESS_PREDICTOR_DTYPE"] = args.predictor_dtype
                out = REPO_ROOT / args.out_dir / f"level1_{arm}_{rtag}_{args.tag}_seed{seed}.json"
                out.write_text(json.dumps(cfg, indent=2) + "\n")
                written.append(str(out.relative_to(REPO_ROOT)))
    print(json.dumps({"base": args.base, "theta_sil": calib["theta_sil"], "s_floor": calib.get("s_floor"),
                      "mel_predictor": predictor, "mel_predictor_sha256_16": pred_sha, "configs": written}, indent=2))


if __name__ == "__main__":
    main()
