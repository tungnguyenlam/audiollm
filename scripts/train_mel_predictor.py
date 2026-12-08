#!/usr/bin/env python3
"""
Standalone self-supervised trainer for `CausalMelPredictor` (used by InfoIF, Level 0+ -> 1).

Samples audio-only utterances from the locked full English manifest (never reads transcripts),
loads the canonical MVN statistics, optimizes Gaussian diagonal next-frame NLL with AdamW +
cosine schedule + AMP bfloat16 + gradient clipping, and selects the best checkpoint strictly on
`data/manifests/calibration_512.jsonl` (never dev or test splits).

Usage:
    .venv/bin/python scripts/train_mel_predictor.py --hours 200 --epochs 2 --out runs/mel_predictor/predictor.pt
    .venv/bin/python scripts/train_mel_predictor.py --hours 5 --max_steps 50 --out /tmp/pred_smoke.pt
"""
import argparse
import contextlib
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from audiollm import config as C
from audiollm.compressors.info_if import CausalConvMelPredictor, CausalMelPredictor
from audiollm.data import create_length_batched_sampler, init_dataloader_worker, verify_file_sha256
from audiollm.features import LogMelFeaturizer
from audiollm.utils import seed_everything

DEFAULT_TRAIN_MANIFEST = "data/manifests/en_full_train.jsonl"
DEFAULT_TRAIN_SHA256 = "2c71ae0ab255487c57f32f7127fb8fee762eb78933409a2b82363a0476ac329c"
DEFAULT_VAL_MANIFEST = "data/manifests/calibration_512.jsonl"
DEFAULT_VAL_SHA256 = "e30540a1a59fd046ad1b9d903feb9330318891b43ff1275b90a937b6f17c63ef"
DEFAULT_MVN_PATH = "data/manifests/mvn_en_full_n2000.pt"
DEFAULT_OUT_PATH = "runs/mel_predictor/predictor.pt"


def load_audio_only_manifest(manifest_path: str | Path, expected_sha256: str = "") -> tuple[list[dict], str]:
    """Load only {path, sec} from a JSONL manifest (strictly ignoring any transcript text)."""
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    sha256 = verify_file_sha256(path, expected_sha256) if expected_sha256 else ""
    items = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            items.append({"path": row["path"], "sec": float(row["sec"])})
    return items, sha256


def sample_audio_hours(items: list[dict], hours: float, seed: int) -> list[dict]:
    """Deterministically sample utterances up to `hours` of audio (hours <= 0 keeps all)."""
    if hours <= 0:
        return list(items)
    target_sec = float(hours) * 3600.0
    order = list(range(len(items)))
    random.Random(int(seed)).shuffle(order)
    selected = []
    acc_sec = 0.0
    for idx in order:
        item = items[idx]
        selected.append(item)
        acc_sec += item["sec"]
        if acc_sec >= target_sec:
            break
    return selected


class AudioOnlyMelDataset(Dataset):
    """Loads MVN-normalized log-mel features directly from audio paths without touching text."""

    def __init__(self, items: list[dict], featurizer: LogMelFeaturizer):
        self.items = items
        self.featurizer = featurizer

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        mel = self.featurizer(self.items[index]["path"])
        return {"mel": mel, "length": int(mel.shape[0])}


def collate_mel_batch(samples: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([s["length"] for s in samples], dtype=torch.long)
    max_t = int(lengths.max().item())
    feat_dim = int(samples[0]["mel"].shape[1])
    mels = samples[0]["mel"].new_zeros((len(samples), max_t, feat_dim))
    for i, s in enumerate(samples):
        mels[i, : s["length"]] = s["mel"]
    return mels, lengths


def masked_mean_frame_nll(
    model: CausalMelPredictor,
    mel: torch.Tensor,
    mel_lengths: torch.Tensor,
) -> torch.Tensor:
    """Mean diagonal-Gaussian frame NLL across all valid (unpadded) frames."""
    nll = model.frame_nll(mel, mel_lengths=mel_lengths)
    total_frames = mel_lengths.to(device=nll.device, dtype=torch.float32).sum().clamp(min=1.0)
    return nll.sum() / total_frames


def mel_predictor_train_step(
    model: CausalMelPredictor,
    mel: torch.Tensor,
    mel_lengths: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    device: str = "cpu",
    use_amp: bool = True,
    grad_clip: float = 1.0,
) -> float:
    """Run one optimization step on a batch of padded log-mel tensors and return scalar NLL loss."""
    model.train()
    mel_dev = mel.to(device=device, non_blocking=True)
    len_dev = mel_lengths.to(device=device, non_blocking=True)
    dev_type = torch.device(device).type
    amp_ctx = (
        torch.autocast(device_type=dev_type, dtype=torch.bfloat16)
        if (use_amp and dev_type == "cuda")
        else contextlib.nullcontext()
    )
    optimizer.zero_grad(set_to_none=True)
    with amp_ctx:
        loss = masked_mean_frame_nll(model, mel_dev, len_dev)
    loss.backward()
    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
    optimizer.step()
    return float(loss.detach().item())


@torch.no_grad()
def evaluate_mel_predictor(
    model: CausalMelPredictor,
    loader: DataLoader,
    device: str = "cpu",
    use_amp: bool = True,
) -> float:
    """Compute exact corpus-weighted mean frame NLL over a DataLoader."""
    model.eval()
    dev_type = torch.device(device).type
    amp_ctx = (
        torch.autocast(device_type=dev_type, dtype=torch.bfloat16)
        if (use_amp and dev_type == "cuda")
        else contextlib.nullcontext()
    )
    total_nll = 0.0
    total_frames = 0
    for mel, mel_lengths in loader:
        mel_dev = mel.to(device=device, non_blocking=True)
        len_dev = mel_lengths.to(device=device, non_blocking=True)
        with amp_ctx:
            nll = model.frame_nll(mel_dev, mel_lengths=len_dev)
        total_nll += float(nll.sum().item())
        total_frames += int(len_dev.sum().item())
    return total_nll / max(1, total_frames)


def cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.05) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def save_predictor_checkpoint(path: Path, model: CausalMelPredictor, metadata: dict) -> None:
    """Atomically write CausalMelPredictor checkpoint compatible with torch.load(..., weights_only=True)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "arch": model.arch_dict(),
        **metadata,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train_manifest", default=DEFAULT_TRAIN_MANIFEST)
    ap.add_argument("--train_manifest_sha256", default=DEFAULT_TRAIN_SHA256)
    ap.add_argument("--val_manifest", default=DEFAULT_VAL_MANIFEST,
                    help="Calibration manifest for validation NLL (strictly calibration_512.jsonl, never dev/test)")
    ap.add_argument("--val_manifest_sha256", default=DEFAULT_VAL_SHA256)
    ap.add_argument("--mvn_path", default=DEFAULT_MVN_PATH)
    ap.add_argument("--hours", type=float, default=200.0, help="Audio hours sampled deterministically from train manifest")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arch", choices=("gru", "conv"), default="gru",
                    help="gru = 2-layer GRU (sequential); conv = dilated causal TCN (parallel over time)")
    ap.add_argument("--channels", type=int, default=192, help="conv: channel width")
    ap.add_argument("--hidden_size", type=int, default=384)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=None, help="Optional cap on optimizer steps for smoke testing")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min_lr_ratio", type=float, default=0.05)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--warmup_steps", type=int, default=500)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=DEFAULT_OUT_PATH)
    return ap


def train_mel_predictor(args: argparse.Namespace) -> dict:
    seed_everything(args.seed)
    train_all, train_sha = load_audio_only_manifest(args.train_manifest, args.train_manifest_sha256)
    val_items, val_sha = load_audio_only_manifest(args.val_manifest, args.val_manifest_sha256)

    train_items = sample_audio_hours(train_all, hours=args.hours, seed=args.seed)
    sampled_hours = sum(it["sec"] for it in train_items) / 3600.0
    print(
        f"[mel_predictor] train={len(train_items)} utts ({sampled_hours:.2f}h) | "
        f"val(calib)={len(val_items)} utts | device={args.device}",
        flush=True,
    )

    mvn_stats = torch.load(args.mvn_path, map_location="cpu", weights_only=True)
    featurizer = LogMelFeaturizer(mvn_stats)
    train_ds = AudioOnlyMelDataset(train_items, featurizer)
    val_ds = AudioOnlyMelDataset(val_items, featurizer)

    val_batches = create_length_batched_sampler(val_items, batch_size=args.batch_size, seed=args.seed)
    val_loader = DataLoader(
        val_ds,
        batch_sampler=val_batches,
        collate_fn=collate_mel_batch,
        num_workers=min(args.num_workers, 4),
        worker_init_fn=init_dataloader_worker,
    )

    if args.arch == "conv":
        model = CausalConvMelPredictor(input_dim=C.N_MELS, channels=args.channels).to(args.device)
    else:
        model = CausalMelPredictor(
            input_dim=C.N_MELS,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
        ).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[mel_predictor] {type(model).__name__} params={n_params:,} arch={model.arch_dict()}", flush=True)

    steps_per_epoch = max(1, math.ceil(len(train_items) / args.batch_size))
    total_steps = args.max_steps if args.max_steps is not None else args.epochs * steps_per_epoch
    warmup_steps = min(args.warmup_steps, max(0, total_steps // 5))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: cosine_lr_multiplier(s, total_steps=total_steps, warmup_steps=warmup_steps,
                                                 min_lr_ratio=args.min_lr_ratio),
    )

    out_path = Path(args.out)
    best_val_nll = float("inf")
    best_step = 0
    global_step = 0
    t0 = time.perf_counter()

    def run_eval_and_maybe_save():
        nonlocal best_val_nll, best_step
        val_nll = evaluate_mel_predictor(model, val_loader, device=args.device, use_amp=True)
        improved = val_nll < best_val_nll
        if improved:
            best_val_nll = val_nll
            best_step = global_step
            save_predictor_checkpoint(
                out_path,
                model,
                metadata={
                    "val_nll": round(best_val_nll, 6),
                    "best_step": int(best_step),
                    "total_steps": int(total_steps),
                    "train_manifest": str(args.train_manifest),
                    "train_manifest_sha256": train_sha,
                    "val_manifest": str(args.val_manifest),
                    "val_manifest_sha256": val_sha,
                    "mvn_path": str(args.mvn_path),
                    "sampled_hours": round(sampled_hours, 4),
                    "n_train_utts": len(train_items),
                    "seed": int(args.seed),
                },
            )
        print(
            f"[mel_predictor] step {global_step}/{total_steps} | "
            f"calib_val_nll={val_nll:.4f} (best={best_val_nll:.4f} @ {best_step})"
            + (" *saved*" if improved else ""),
            flush=True,
        )
        return val_nll

    stop = False
    for epoch in range(1, args.epochs + 1):
        if stop:
            break
        batches = create_length_batched_sampler(train_items, batch_size=args.batch_size, seed=args.seed + epoch * 1009)
        train_loader = DataLoader(
            train_ds,
            batch_sampler=batches,
            collate_fn=collate_mel_batch,
            num_workers=args.num_workers,
            worker_init_fn=init_dataloader_worker,
        )
        running_loss = 0.0
        running_n = 0
        for mel, mel_lengths in train_loader:
            loss = mel_predictor_train_step(
                model=model,
                mel=mel,
                mel_lengths=mel_lengths,
                optimizer=optimizer,
                device=args.device,
                use_amp=True,
                grad_clip=args.grad_clip,
            )
            scheduler.step()
            global_step += 1
            running_loss += loss
            running_n += 1

            if global_step % args.log_every == 0 or global_step == 1:
                avg_loss = running_loss / max(1, running_n)
                lr_now = optimizer.param_groups[0]["lr"]
                elapsed = time.perf_counter() - t0
                print(
                    f"[mel_predictor] ep {epoch} step {global_step}/{total_steps} | "
                    f"train_nll={avg_loss:.4f} | lr={lr_now:.2e} | elapsed={elapsed:.1f}s",
                    flush=True,
                )
                running_loss = 0.0
                running_n = 0

            if args.eval_every > 0 and global_step % args.eval_every == 0:
                run_eval_and_maybe_save()

            if args.max_steps is not None and global_step >= args.max_steps:
                stop = True
                break

        if not stop:
            run_eval_and_maybe_save()

    if best_step != global_step:
        run_eval_and_maybe_save()

    summary = {
        "out": str(out_path),
        "best_val_nll": round(best_val_nll, 6),
        "best_step": int(best_step),
        "total_steps": int(global_step),
        "sampled_hours": round(sampled_hours, 4),
        "n_params": int(n_params),
    }
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[mel_predictor] done: {json.dumps(summary)}", flush=True)
    return summary


def main():
    args = build_parser().parse_args()
    train_mel_predictor(args)


if __name__ == "__main__":
    main()
