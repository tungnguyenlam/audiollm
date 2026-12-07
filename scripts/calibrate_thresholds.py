#!/usr/bin/env python3
"""
Calibrate acoustic compression thresholds (theta_sil and optional s_floor) strictly on
data/manifests/calibration_512.jsonl (never dev/test labels or statistics).

Usage:
    .venv/bin/python scripts/calibrate_thresholds.py
    .venv/bin/python scripts/calibrate_thresholds.py --mel_predictor runs/mel_predictor/predictor.pt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from audiollm import config as C
from audiollm.compressors.base import compute_token_energy
from audiollm.compressors.info_if import CausalMelPredictor
from audiollm.data import verify_file_sha256
from audiollm.features import LogMelFeaturizer

DEFAULT_CALIBRATION_MANIFEST = "data/manifests/calibration_512.jsonl"
DEFAULT_CALIBRATION_SHA256 = "e30540a1a59fd046ad1b9d903feb9330318891b43ff1275b90a937b6f17c63ef"
DEFAULT_MVN_PATH = "data/manifests/mvn_en_full_n2000.pt"
DEFAULT_OUT_PATH = "data/manifests/calibration_thresholds.json"


def load_mel_predictor(predictor_path: str | Path, device: str = "cpu") -> CausalMelPredictor:
    """Load a CausalMelPredictor checkpoint (supports metadata wrapper dict or bare state_dict)."""
    ckpt = torch.load(predictor_path, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
        cfg = ckpt.get("arch", ckpt)
        predictor = CausalMelPredictor(
            input_dim=int(cfg.get("input_dim", C.N_MELS)),
            hidden_size=int(cfg.get("hidden_size", 384)),
            num_layers=int(cfg.get("num_layers", 2)),
            min_log_var=float(cfg.get("min_log_var", -6.0)),
            max_log_var=float(cfg.get("max_log_var", 6.0)),
        )
    else:
        state = ckpt
        predictor = CausalMelPredictor(input_dim=C.N_MELS)
    predictor.load_state_dict(state)
    predictor.to(device)
    predictor.eval()
    for p in predictor.parameters():
        p.requires_grad_(False)
    return predictor


@torch.no_grad()
def calibrate_thresholds(
    manifest_path: str | Path = DEFAULT_CALIBRATION_MANIFEST,
    expected_sha256: str = DEFAULT_CALIBRATION_SHA256,
    mvn_path: str | Path = DEFAULT_MVN_PATH,
    stack: int = 8,
    sil_percentile: float = 20.0,
    mel_predictor_path: str = "",
    surprisal_percentile: float = 17.5,
    batch_size: int = 32,
    device: str | None = None,
    out_path: str | Path | None = DEFAULT_OUT_PATH,
) -> dict:
    """
    Compute theta_sil (and optionally s_floor) strictly on the locked calibration manifest.
    Never reads or touches transcripts/labels.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Calibration manifest not found: {manifest_path}")
    actual_sha256 = verify_file_sha256(manifest_path, expected_sha256)

    mvn_path = Path(mvn_path)
    if not mvn_path.exists():
        raise FileNotFoundError(f"MVN stats file not found: {mvn_path}")
    mvn_stats = torch.load(mvn_path, map_location="cpu", weights_only=True)
    featurizer = LogMelFeaturizer(mvn_stats)

    with open(manifest_path, encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if not records:
        raise ValueError(f"Calibration manifest is empty: {manifest_path}")

    mels = []
    mel_lengths_list = []
    token_lengths_list = []
    energy_chunks = []

    for rec in records:
        mel = featurizer(rec["path"])  # (T, N_MELS), float32
        t_len = int(mel.shape[0])
        n_tok = (t_len + stack - 1) // stack
        e = compute_token_energy(
            mel.unsqueeze(0),
            torch.tensor([n_tok], dtype=torch.long),
            stack=stack,
            mel_lengths=torch.tensor([t_len], dtype=torch.long),
        )[0, :n_tok]
        energy_chunks.append(e.cpu().numpy().astype(np.float64))
        if mel_predictor_path:
            mels.append(mel)
            mel_lengths_list.append(t_len)
            token_lengths_list.append(n_tok)

    all_energies = np.concatenate(energy_chunks, axis=0)
    quantiles = (10, 15, 20, 25, 30, 50)
    energy_percentiles = {
        f"p{q}": round(float(np.percentile(all_energies, q)), 6) for q in quantiles
    }
    theta_sil = round(float(np.percentile(all_energies, sil_percentile)), 6)

    result = {
        "calibration_manifest": str(manifest_path),
        "calibration_manifest_sha256": actual_sha256,
        "mvn_path": str(mvn_path),
        "stack": int(stack),
        "n_utterances": len(records),
        "n_tokens": int(all_energies.shape[0]),
        "sil_percentile": float(sil_percentile),
        "theta_sil": theta_sil,
        "energy_percentiles": energy_percentiles,
        "energy_summary": {
            "mean": round(float(all_energies.mean()), 6),
            "std": round(float(all_energies.std()), 6),
            "min": round(float(all_energies.min()), 6),
            "max": round(float(all_energies.max()), 6),
        },
    }

    if mel_predictor_path:
        run_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        predictor = load_mel_predictor(mel_predictor_path, device=run_device)
        surprisal_chunks = []
        for start in range(0, len(mels), batch_size):
            batch_mels = mels[start : start + batch_size]
            batch_mlens = mel_lengths_list[start : start + batch_size]
            batch_tlens = token_lengths_list[start : start + batch_size]
            max_t = max(batch_mlens)
            feat_dim = batch_mels[0].shape[1]
            padded = torch.zeros(len(batch_mels), max_t, feat_dim, dtype=torch.float32)
            for row, mel_i in enumerate(batch_mels):
                padded[row, : mel_i.shape[0]] = mel_i
            s_batch = predictor.token_surprisal(
                padded.to(run_device),
                torch.tensor(batch_tlens, dtype=torch.long, device=run_device),
                stack=stack,
                mel_lengths=torch.tensor(batch_mlens, dtype=torch.long, device=run_device),
            ).cpu()
            for row, n_tok in enumerate(batch_tlens):
                surprisal_chunks.append(s_batch[row, :n_tok].numpy().astype(np.float64))

        all_surprisals = np.concatenate(surprisal_chunks, axis=0)
        low_mask = all_energies < theta_sil
        if not np.any(low_mask):
            raise RuntimeError(f"No tokens fell below theta_sil={theta_sil}; cannot calibrate s_floor")
        low_surprisals = all_surprisals[low_mask]
        s_floor = round(float(np.percentile(low_surprisals, surprisal_percentile)), 6)
        result.update({
            "mel_predictor_path": str(mel_predictor_path),
            "surprisal_percentile": float(surprisal_percentile),
            "n_low_energy_tokens": int(low_mask.sum()),
            "s_floor": s_floor,
            "low_energy_surprisal_percentiles": {
                "p10": round(float(np.percentile(low_surprisals, 10.0)), 6),
                "p15": round(float(np.percentile(low_surprisals, 15.0)), 6),
                "p17.5": round(float(np.percentile(low_surprisals, 17.5)), 6),
                "p20": round(float(np.percentile(low_surprisals, 20.0)), 6),
                "p25": round(float(np.percentile(low_surprisals, 25.0)), 6),
                "p50": round(float(np.percentile(low_surprisals, 50.0)), 6),
            },
        })

    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=DEFAULT_CALIBRATION_MANIFEST, help="Path to calibration JSONL manifest")
    ap.add_argument("--manifest_sha256", default=DEFAULT_CALIBRATION_SHA256, help="Expected SHA-256 of manifest")
    ap.add_argument("--mvn_path", default=DEFAULT_MVN_PATH, help="Canonical MVN stats .pt path")
    ap.add_argument("--stack", type=int, default=8, help="Mel frames per token (default: 8 -> 12.5 Hz)")
    ap.add_argument("--sil_percentile", type=float, default=20.0, help="Energy percentile for theta_sil")
    ap.add_argument("--mel_predictor", default="", help="Optional frozen CausalMelPredictor checkpoint (.pt)")
    ap.add_argument("--surprisal_percentile", type=float, default=17.5,
                    help="Surprisal percentile on low-energy tokens for s_floor (15-20th percentile)")
    ap.add_argument("--batch_size", type=int, default=32, help="Batch size for mel predictor inference")
    ap.add_argument("--device", default=None, help="Device for mel predictor (default: cuda if available else cpu)")
    ap.add_argument("--out", default=DEFAULT_OUT_PATH, help="Output JSON path")
    args = ap.parse_args()

    result = calibrate_thresholds(
        manifest_path=args.manifest,
        expected_sha256=args.manifest_sha256,
        mvn_path=args.mvn_path,
        stack=args.stack,
        sil_percentile=args.sil_percentile,
        mel_predictor_path=args.mel_predictor,
        surprisal_percentile=args.surprisal_percentile,
        batch_size=args.batch_size,
        device=args.device,
        out_path=args.out,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
