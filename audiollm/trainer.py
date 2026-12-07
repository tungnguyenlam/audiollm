"""Training loop: data -> SpeechLLM -> optimizer/schedule, with val passes, checkpoint and final test eval."""
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

import runs as runs_lib
from audiollm import config as C
from audiollm.data import (SpeechDataset, create_dataloader, create_length_batched_sampler,
                           create_token_batched_sampler, replay_epoch_indices, load_train_items, load_validation_items, parse_val_splits)
from audiollm.evaluate import evaluate_dataset, format_eval_metrics, run_test_evaluation, val_hypotheses_path
from audiollm.asr_noise import Noiser
from audiollm.features import LogMelFeaturizer, SpecAugment, WaveAugment, compute_or_load_mvn_stats, load_run_mvn_stats
from audiollm.model import SpeechLLM
from audiollm.utils import compute_context, format_duration, make_progress_bar


def build_optimizer(lora_params, proj_params, log_and_print, embed_params=(), compressor_params=()):
    # Separate param groups so projector (PROJ_LR_MULT), embeddings (EMBED_LR_MULT), and trainable compressor
    # (COMPRESS_LR_MULT) can each use their own LR multiplier while LoRA can start late (PROJ_ONLY_STEPS).
    param_groups = [
        {"params": lora_params, "name": "lora"},
        {"params": proj_params, "name": "proj"},
    ]
    if embed_params:
        if C.OPTIMIZER != "adamw":
            raise ValueError("TRAIN_EMBEDDINGS needs OPTIMIZER='adamw'")
        param_groups.append({"params": list(embed_params), "name": "embed"})
    if compressor_params:
        if C.OPTIMIZER != "adamw":
            raise ValueError("Trainable COMPRESSOR needs OPTIMIZER='adamw'")
        param_groups.append({"params": list(compressor_params), "name": "compressor"})
    if C.OPTIMIZER == "adamw":
        return torch.optim.AdamW(param_groups, lr=C.LR, weight_decay=C.WEIGHT_DECAY, betas=(0.9, 0.999))
    if C.OPTIMIZER == "muon":
        log_and_print(f"optimizer: Muon ({C.MUON_ADJUST_LR}) on all {len(lora_params) + len(proj_params)} trainable "
                      "2D weights, no AdamW (projector bias frozen)")
        return torch.optim.Muon(param_groups, lr=C.LR, weight_decay=C.WEIGHT_DECAY, adjust_lr_fn=C.MUON_ADJUST_LR)
    raise ValueError(f"unknown OPTIMIZER {C.OPTIMIZER!r} (expected 'adamw' or 'muon')")


def build_lr_scheduler(optimizer, total_optimizer_steps):
    """Linear warmup, then cosine or linear decay; LoRA held at 0 for PROJ_ONLY_STEPS, then its own warmup."""
    def compute_lr_multiplier(step_idx):
        if step_idx < C.WARMUP_STEPS:
            return (step_idx + 1) / C.WARMUP_STEPS
        decay_progress = min(1.0, (step_idx - C.WARMUP_STEPS) / max(1, total_optimizer_steps - C.WARMUP_STEPS))
        if C.LR_SCHEDULE == "cosine":
            return C.MIN_LR_RATIO + (1.0 - C.MIN_LR_RATIO) * 0.5 * (1.0 + math.cos(math.pi * decay_progress))
        if C.LR_SCHEDULE == "linear":
            return 1.0 - decay_progress
        raise ValueError(f"unknown LR_SCHEDULE {C.LR_SCHEDULE!r} (expected 'cosine' or 'linear')")

    def compute_lora_lr_multiplier(step_idx):
        """0 while only the projector trains, then a fresh linear warmup into the shared schedule."""
        if step_idx < C.PROJ_ONLY_STEPS:
            return 0.0
        return min(1.0, (step_idx - C.PROJ_ONLY_STEPS + 1) / max(1, C.WARMUP_STEPS)) * compute_lr_multiplier(step_idx)

    lambdas = []
    for idx, group in enumerate(optimizer.param_groups):
        name = group.get("name")
        if name == "lora" or (name is None and idx == 0):
            lambdas.append(compute_lora_lr_multiplier if C.PROJ_ONLY_STEPS else compute_lr_multiplier)
        elif name == "proj" or (name is None and idx == 1):
            lambdas.append(lambda step_idx: C.PROJ_LR_MULT * compute_lr_multiplier(step_idx))
        elif name == "embed" or (name is None and idx == 2):
            lambdas.append(lambda step_idx: C.EMBED_LR_MULT * compute_lr_multiplier(step_idx))
        elif name == "compressor":
            lambdas.append(lambda step_idx: C.COMPRESS_LR_MULT * compute_lr_multiplier(step_idx))
        else:
            lambdas.append(compute_lr_multiplier)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambdas)


def make_epoch_sampler(train_items, sequence_lengths, epoch):
    """Batches (lists of item indices) for one epoch: fixed BATCH_SIZE, or BATCH_TOKENS padded positions."""
    seed = C.SEED + C.SHUFFLE_SEED_OFFSET + epoch
    if C.REPLAY_SPLIT:
        indices = replay_epoch_indices(train_items, epoch, C.REPLAY_FRACTION,
                                       C.SEED + C.SHUFFLE_SEED_OFFSET)
        subset = [train_items[i] for i in indices]
        if C.BATCH_TOKENS:
            lengths = [sequence_lengths[i] for i in indices]
            batches = create_token_batched_sampler(subset, lengths, C.BATCH_TOKENS,
                                                   chunk_size=C.BATCH_SIZE * 50, seed=seed)
        else:
            batches = create_length_batched_sampler(subset, C.BATCH_SIZE, seed=seed)
        return [[indices[i] for i in batch] for batch in batches]
    if C.BATCH_TOKENS:
        return create_token_batched_sampler(train_items, sequence_lengths, C.BATCH_TOKENS,
                                            chunk_size=C.BATCH_SIZE * 50, seed=seed)
    return create_length_batched_sampler(train_items, C.BATCH_SIZE, seed=seed)


def estimate_sequence_lengths(train_items, model, frame_rate):
    """[BOS?][audio][prompt][text][EOS] length of each train utterance, for BATCH_TOKENS batching."""
    texts = [" " + item["text"] for item in train_items]
    text_lengths = [len(ids) for ids in model.tokenizer(texts, add_special_tokens=False).input_ids]
    prefix = int(model.tokenizer.bos_token_id is not None) + len(model.prompt_token_ids)
    lengths = []
    for item, n_text in zip(train_items, text_lengths):
        n_audio = model.projector.num_tokens(int(item["sec"] * frame_rate) + 1)
        if C.COMPRESSOR != "none" and C.COMPRESS_RETENTION < 1.0:
            n_audio = max(1, int(C.COMPRESS_RETENTION * n_audio))
        lengths.append(prefix + n_audio + n_text + 1)
    return lengths


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(checkpoint_dir, model, optimizer, lr_scheduler, loop_state):
    """
    Resumable checkpoint: checkpoint/{lora/, proj.pt} (same layout as a run dir, so SpeechLLM.load reads it) +
    trainer_state.pt (optimizer, LR schedule, loop counters, RNG). Written to checkpoint.tmp/ and swapped in, so a
    crash mid-save leaves the previous checkpoint intact.
    """
    tmp_dir, old_dir = checkpoint_dir.with_name("checkpoint.tmp"), checkpoint_dir.with_name("checkpoint.old")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True)
    model.save(tmp_dir)
    torch.save({**loop_state, "optimizer": optimizer.state_dict(), "lr_scheduler": lr_scheduler.state_dict(),
                "rng": rng_state()}, tmp_dir / "trainer_state.pt")
    if checkpoint_dir.exists():
        checkpoint_dir.rename(old_dir)
    tmp_dir.rename(checkpoint_dir)
    shutil.rmtree(old_dir, ignore_errors=True)


def save_epoch_checkpoint(run_dir, epoch_num, model, summary):
    """
    Save a standalone per-epoch checkpoint (LoRA + projector/compressor weights via model.save, mvn.pt, config.json,
    and lightweight summary.json — never the frozen backbone) to runs/<id>/epoch_<epoch_num>/ atomically.
    """
    epoch_dir = Path(run_dir) / f"epoch_{epoch_num}"
    tmp_dir = epoch_dir.with_name(f"epoch_{epoch_num}.tmp")
    old_dir = epoch_dir.with_name(f"epoch_{epoch_num}.old")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True)
    model.save(tmp_dir)
    for filename in ("mvn.pt", "config.json"):
        src = Path(run_dir) / filename
        if src.exists():
            shutil.copy2(src, tmp_dir / filename)
    (tmp_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if epoch_dir.exists():
        epoch_dir.rename(old_dir)
    tmp_dir.rename(epoch_dir)
    shutil.rmtree(old_dir, ignore_errors=True)
    return epoch_dir


def drop_metrics_after(run_dir, step):
    """Remove metrics.jsonl rows logged after the checkpoint step: the resumed run logs those steps again."""
    metrics_path = run_dir / "metrics.jsonl"
    if metrics_path.exists():
        rows = metrics_path.read_text().splitlines()
        metrics_path.write_text("".join(row + "\n" for row in rows if json.loads(row).get("step", 0) <= step))


def train(args, run_dir, tracker, log_and_print, hub=None):
    """
    Full training loop + final test eval. Writes metrics to tracker and checkpoints to run_dir; args.resume continues
    from run_dir/checkpoint/. hub (audiollm.hub.HubSync or None) gets the run dir pushed after every checkpoint.
    """
    log_and_print(f"model {C.MODEL} | lang {C.LANG} | device {torch.cuda.get_device_name(0)} | dtype {C.DTYPE} | precision {C.PRECISION}")

    # Load dataset splits
    train_items = load_train_items()
    # Always from the full split, so TRAIN_N runs share the cache; a copy in the run dir makes it portable (Hub, Colab)
    if args.resume and (run_dir / "mvn.pt").exists():
        mvn_stats = load_run_mvn_stats(run_dir)
    else:
        mvn_stats = compute_or_load_mvn_stats(train_items)
        torch.save(mvn_stats, run_dir / "mvn.pt")
    featurizer = LogMelFeaturizer(mvn_stats)
    if C.TRAIN_N:
        train_items = sorted(random.Random(C.SEED).sample(train_items, C.TRAIN_N), key=lambda it: it["id"])
    if C.VAL_FROM_TRAIN:
        validation_sets = {f"{C.TRAIN_SPLIT}(train)": train_items[:C.VAL_N]}
    else:
        validation_sets = {name: load_validation_items(name) for name in parse_val_splits(C.VAL_SPLIT)}
    val_ablations = [name.strip() for name in C.EVAL_AUDIO_ABLATIONS.split(",") if name.strip()]

    total_train_hours = sum(item["sec"] for item in train_items) / 3600.0
    log_and_print(f"train utts {len(train_items)} ({total_train_hours:.1f} h), val utts " +
                  ", ".join(f"{runs_lib.split_label(name)} {len(items)}" for name, items in validation_sets.items()))
    batch_text = f"tokens {C.BATCH_TOKENS}" if C.BATCH_TOKENS else f"{C.BATCH_SIZE}"
    log_and_print(
        f"batch {batch_text} x accum {C.GRAD_ACCUM} | {C.OPTIMIZER} lr {C.LR:.1e} {C.LR_SCHEDULE} warmup {C.WARMUP_STEPS} "
        f"| epochs {C.EPOCHS}{f' (train_steps {C.TRAIN_STEPS})' if C.TRAIN_STEPS else ''} | features {featurizer.feature_dim}-d "
        f"at {featurizer.frame_rate:g} Hz | lora r{C.LORA_R} a{C.LORA_ALPHA} on LLM {C.LORA_TARGETS}"
    )

    # Backbone + projector -> one trainable model
    checkpoint_dir = run_dir / "checkpoint"
    if args.resume and not (checkpoint_dir / "trainer_state.pt").exists():
        raise SystemExit(f"--resume {run_dir}: no checkpoint/trainer_state.pt (was CHECKPOINT_EVERY set?)")
    model = SpeechLLM.load(checkpoint_dir if args.resume else (C.INIT_FROM or None), trainable=True)
    if args.resume:
        log_and_print(f"resume: LoRA + projector weights from {checkpoint_dir}")
    elif C.INIT_FROM:
        log_and_print(f"init: LoRA + projector weights from {C.INIT_FROM} (fresh optimizer and LR schedule)")
    elif C.INIT_PROJ_FROM:
        model.projector.load_checkpoint(torch.load(Path(C.INIT_PROJ_FROM, "proj.pt"), map_location=C.DEVICE))
        log_and_print(f"init: projector weights from {C.INIT_PROJ_FROM}, fresh LoRA")
    if C.GRAD_CKPT:
        model.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    # Muon only takes 2D matrices and nothing falls back to AdamW, so the (1D) projector bias stays at its init
    if C.OPTIMIZER == "muon":
        if C.PROJECTOR != "linear":
            raise ValueError(f"OPTIMIZER='muon' requires PROJECTOR='linear' (2D weights only), got {C.PROJECTOR!r}")
        for param in model.projector.parameters():
            if param.ndim < 2:
                param.requires_grad_(False)

    trainable_lora_params = model.lora_parameters()
    trainable_proj_params = [p for p in model.projector.parameters() if p.requires_grad]
    trainable_embed_params = model.embedding_parameters()
    trainable_comp_params = model.compressor_parameters()
    summary_text, param_counts = model.summary()
    for line in summary_text.splitlines():
        log_and_print(line)
    (run_dir / "model_summary.txt").write_text(summary_text + "\n")
    tracker.update(**param_counts)

    optimizer = build_optimizer(
        trainable_lora_params,
        trainable_proj_params,
        log_and_print,
        trainable_embed_params,
        trainable_comp_params,
    )
    if trainable_embed_params:
        log_and_print(f"training the embedding matrix too ({trainable_embed_params[0].numel() / 1e6:.1f}M, fp32, "
                      f"lr x{C.EMBED_LR_MULT})")
    if trainable_comp_params:
        n_comp = sum(p.numel() for p in trainable_comp_params)
        log_and_print(f"training compressor ({C.COMPRESSOR}, {n_comp / 1e6:.3f}M params, lr x{C.COMPRESS_LR_MULT})")

    # Steps: fixed batches give ceil(utts / BATCH_SIZE) per epoch; token batches are counted on epoch 0's sampler
    sequence_lengths = estimate_sequence_lengths(train_items, model, featurizer.frame_rate) if C.BATCH_TOKENS else None
    if C.BATCH_TOKENS or C.REPLAY_SPLIT:
        epoch_batches = make_epoch_sampler(train_items, sequence_lengths, 0)
        log_and_print(f"token batching: {len(epoch_batches)} batches/epoch, "
                      f"{len(train_items) / len(epoch_batches):.1f} utts/batch on average")
        steps_per_epoch = max(1, len(epoch_batches) // C.GRAD_ACCUM)
    else:
        steps_per_epoch = max(1, math.ceil(len(train_items) / C.BATCH_SIZE) // C.GRAD_ACCUM)
    total_optimizer_steps = args.max_steps or C.TRAIN_STEPS or (steps_per_epoch * C.EPOCHS)
    num_epochs = math.ceil(total_optimizer_steps / steps_per_epoch)
    lr_scheduler = build_lr_scheduler(optimizer, total_optimizer_steps)
    log_and_print(f"steps/epoch {steps_per_epoch}, total steps {total_optimizer_steps} | proj {C.PROJECTOR} "
                  f"(init {C.PROJ_INIT}, lr x{C.PROJ_LR_MULT}), LoRA frozen for first {C.PROJ_ONLY_STEPS} steps")
    if C.TRAIN_N or C.VAL_FROM_TRAIN or val_ablations:
        log_and_print(f"diagnostics: train subset {C.TRAIN_N or 'all'}, val on {', '.join(validation_sets)}, "
                      f"audio ablations {val_ablations or 'none'}")

    augment = SpecAugment.from_config()
    wave_augment = WaveAugment.from_config()
    noiser = Noiser(C.CORRECTION_CONFUSIONS) if C.CORRECTION_P > 0 else None
    log_and_print(f"train augmentation: {augment or 'no SpecAugment'} | {wave_augment or 'no waveform augmentation'}")
    if noiser:
        n_real = sum(1 for item in train_items if item.get("hyp"))
        log_and_print(f"correction mode: p {C.CORRECTION_P:g} with prompt {C.CORRECTION_PROMPT!r}; real hyps on {n_real} "
                      f"train utts (used with p {C.CORRECTION_REAL_P:g}), else synthetic (clean p {C.CORRECTION_CLEAN_P:g}, "
                      f"{len(noiser.confusions)} mined confusion words)")
    train_dataset = SpeechDataset(train_items, featurizer, model.tokenizer, augment=augment, wave_augment=wave_augment,
                                  noiser=noiser)

    optimizer_step = 0
    micro_step = 0
    start_epoch, start_epoch_batches = 0, 0
    best_val_wer, best_val_step = float("inf"), None
    if args.resume:
        state = torch.load(checkpoint_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        lr_scheduler.load_state_dict(state["lr_scheduler"])
        optimizer_step, micro_step = state["optimizer_step"], state["micro_step"]
        start_epoch, start_epoch_batches = state["epoch"], state["epoch_batches_done"]
        best_val_wer, best_val_step = state["best_val_wer"], state["best_val_step"]
        drop_metrics_after(run_dir, optimizer_step)
        log_and_print(f"resume: step {optimizer_step}/{total_optimizer_steps}, epoch {start_epoch + 1} batch "
                      f"{start_epoch_batches}, best val {best_val_wer * 100:.2f} @ {best_val_step}")
    resumed_step = optimizer_step
    train_start_time = time.time()

    # Per-logging-window accumulators (reset every LOG_EVERY optimizer steps)
    def reset_window_stats():
        return {
            "start_time": time.time(), "loss_sum": 0.0, "micro_steps": 0, "tokens": 0, "padded_tokens": 0,
            "target_tokens": 0, "audio_tokens": 0, "utts": 0, "audio_sec": 0.0, "data_wait_sec": 0.0,
            "grad_norms": [], "lora_grad_norms": [], "proj_grad_norms": [], "proj_stats": {},
        }

    window = reset_window_stats()
    step_loss_sum = 0.0  # loss summed over the micro-batches of the current optimizer step (for the bar)

    progress_bar = make_progress_bar(total=total_optimizer_steps, initial=optimizer_step, desc="train", unit="step")

    for epoch in range(start_epoch, num_epochs):
        epoch_sampler = make_epoch_sampler(train_items, sequence_lengths, epoch)
        # A resumed epoch skips the batches it already trained on (the sampler is a pure function of SEED + epoch)
        epoch_batches_done = start_epoch_batches if epoch == start_epoch else 0
        dataloader = create_dataloader(train_dataset, epoch_sampler[epoch_batches_done:])
        progress_bar.set_description(f"train ep {epoch + 1}/{num_epochs}")

        batch_iterator = iter(dataloader)  # draws the workers' base seed from the torch RNG
        if args.resume and epoch == start_epoch:
            # The checkpoint's RNG state was saved after this epoch's iterator was created, so restore it only now:
            # dropout then continues exactly as in an uninterrupted run (SpecAugment masks, drawn in workers, differ)
            set_rng_state(state["rng"])

        data_wait_start = time.time()
        for batch in batch_iterator:
            window["data_wait_sec"] += time.time() - data_wait_start
            epoch_batches_done += 1

            with compute_context():
                loss, aux = model(batch)
            (loss / C.GRAD_ACCUM).backward()

            attention_mask, projected = aux["attention_mask"], aux["projected"]
            loss_value = loss.item()
            step_loss_sum += loss_value
            window["loss_sum"] += loss_value
            window["micro_steps"] += 1
            window["tokens"] += int(attention_mask.sum())
            window["padded_tokens"] += attention_mask.numel()
            window["target_tokens"] += int((aux["target_labels"] != -100).sum())
            window["audio_tokens"] += int(projected.lengths.sum())
            window["utts"] += len(batch["id"])
            window["audio_sec"] += sum(batch["sec"])
            for key, val in projected.stats.items():
                window["proj_stats"][key] = window["proj_stats"].get(key, 0.0) + float(val)
            micro_step += 1

            if micro_step % C.GRAD_ACCUM != 0:
                data_wait_start = time.time()
                continue

            if optimizer_step < C.PROJ_ONLY_STEPS:
                for param in trainable_lora_params:  # LoRA frozen: drop its grads so they neither step nor eat the clip budget
                    param.grad = None
            # Clip LoRA and projector independently so neither component starves the other's gradient budget
            lora_grad_norm = (torch.nn.utils.clip_grad_norm_(trainable_lora_params, C.GRAD_CLIP).item()
                              if trainable_lora_params and optimizer_step >= C.PROJ_ONLY_STEPS else 0.0)
            proj_grad_norm = torch.nn.utils.clip_grad_norm_(trainable_proj_params, C.GRAD_CLIP).item()
            if trainable_embed_params:
                torch.nn.utils.clip_grad_norm_(trainable_embed_params, C.GRAD_CLIP)
            comp_grad_norm = (torch.nn.utils.clip_grad_norm_(trainable_comp_params, C.GRAD_CLIP).item()
                              if trainable_comp_params else 0.0)
            grad_norm = math.hypot(lora_grad_norm, proj_grad_norm, comp_grad_norm)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_step += 1
            window["grad_norms"].append(grad_norm)
            window["lora_grad_norms"].append(lora_grad_norm)
            window["proj_grad_norms"].append(proj_grad_norm)

            current_lr = lr_scheduler.get_last_lr()[0]
            progress_bar.update(1)
            progress_bar.set_postfix(
                loss=f"{step_loss_sum / C.GRAD_ACCUM:.3f}",
                gnorm=f"{grad_norm:.2f}",
                lr=f"{current_lr:.1e}",
                best_wer="-" if best_val_step is None else f"{best_val_wer * 100:.2f}",
                refresh=False,
            )
            step_loss_sum = 0.0

            if optimizer_step % C.LOG_EVERY == 0:
                elapsed_time = time.time() - window["start_time"]
                average_loss = window["loss_sum"] / window["micro_steps"]
                grad_norms = window["grad_norms"]
                total_elapsed = time.time() - train_start_time
                eta_seconds = total_elapsed / (optimizer_step - resumed_step) * (total_optimizer_steps - optimizer_step)
                epoch_progress = micro_step / len(epoch_sampler)  # fractional epochs completed (all epochs)
                num_clipped = sum(norm > C.GRAD_CLIP for norm in grad_norms)
                proj_stats = {f"proj_{key}": val / window["micro_steps"] for key, val in window["proj_stats"].items()}

                log_and_print(
                    f"ep {epoch_progress:.2f} step {optimizer_step}/{total_optimizer_steps} "
                    f"({optimizer_step / total_optimizer_steps * 100:.1f}%) | "
                    f"loss {average_loss:.4f} ppl {math.exp(min(average_loss, 20)):.2f} | "
                    f"gnorm {grad_norm:.2f} (avg {np.mean(grad_norms):.2f} max {np.max(grad_norms):.2f} "
                    f"clipped {num_clipped}/{len(grad_norms)}) | "
                    f"pre-clip gnorm lora {np.mean(window['lora_grad_norms']):.2f} proj {np.mean(window['proj_grad_norms']):.2f} | "
                    f"lr {current_lr:.2e} proj lr {lr_scheduler.get_last_lr()[1]:.2e} | "
                    f"elapsed {format_duration(total_elapsed)} eta {format_duration(eta_seconds)}"
                )
                log_and_print(
                    f"    perf: {elapsed_time / len(grad_norms):.2f}s/step tok/s {window['tokens'] / elapsed_time:.0f} "
                    f"tgt tok/s {window['target_tokens'] / elapsed_time:.0f} utt/s {window['utts'] / elapsed_time:.1f} "
                    f"audio {window['audio_sec'] / elapsed_time:.0f}x realtime "
                    f"({window['audio_tokens'] / max(1e-9, window['audio_sec']):.2f} audio tok/s of speech) | "
                    f"pad eff {window['tokens'] / max(1, window['padded_tokens']) * 100:.0f}% "
                    f"data wait {window['data_wait_sec'] / elapsed_time * 100:.0f}% | "
                    f"mem {torch.cuda.memory_allocated() / 2**30:.1f}G "
                    f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f}G "
                    f"reserved {torch.cuda.memory_reserved() / 2**30:.1f}G"
                    + "".join(f" | {key} {val:.4g}" for key, val in proj_stats.items())
                )
                tracker.log_metrics(
                    "train", step=optimizer_step, epoch=round(epoch_progress, 4), loss=average_loss,
                    lr=current_lr, grad_norm=grad_norm, grad_norm_avg=float(np.mean(grad_norms)),
                    grad_norm_max=float(np.max(grad_norms)), clipped=num_clipped,
                    lora_grad_norm_avg=float(np.mean(window["lora_grad_norms"])),
                    proj_grad_norm_avg=float(np.mean(window["proj_grad_norms"])),
                    proj_lr=lr_scheduler.get_last_lr()[1],
                    sec_per_step=elapsed_time / len(grad_norms), tok_per_sec=window["tokens"] / elapsed_time,
                    audio_tok_per_speech_sec=window["audio_tokens"] / max(1e-9, window["audio_sec"]),
                    peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30, elapsed_sec=total_elapsed, **proj_stats,
                )
                tracker.update(step=optimizer_step, total_steps=total_optimizer_steps, train_loss=average_loss)
                window = reset_window_stats()
                if optimizer_step % C.PLOT_EVERY == 0:
                    runs_lib.refresh_run_views(run_dir, log_and_print)

            if optimizer_step % C.EVAL_EVERY == 0 or optimizer_step == total_optimizer_steps:
                val_wers = {}
                for val_index, (val_name, validation_items) in enumerate(validation_sets.items()):
                    val_metrics = evaluate_dataset(
                        validation_items,
                        featurizer,
                        model,
                        progress_desc=f"val {runs_lib.split_label(val_name)} @{optimizer_step}",
                        output_hypotheses_path=val_hypotheses_path(run_dir, val_name, optimizer_step),
                    )
                    val_wers[val_name] = round(val_metrics["wer"] * 100, 2)
                    best_text = ""
                    if val_index == 0:  # the first dev split selects the best step
                        is_best = val_metrics["wer"] < best_val_wer
                        if is_best:
                            best_val_wer, best_val_step = val_metrics["wer"], optimizer_step
                        best_text = f" | best {best_val_wer * 100:.2f} @ step {best_val_step}{' (new best)' if is_best else ''}"
                    ablation_wers = {}
                    for ablation in val_ablations:
                        ablation_wers[f"wer_{ablation}"] = evaluate_dataset(
                            validation_items, featurizer, model,
                            progress_desc=f"val {runs_lib.split_label(val_name)} {ablation} @{optimizer_step}", audio_ablation=ablation,
                        )["wer"]
                    ablation_text = "".join(f" | {key} {val * 100:.2f}" for key, val in ablation_wers.items())
                    log_and_print(
                        f"[val] step {optimizer_step} {runs_lib.split_label(val_name)}[:{len(validation_items)}] "
                        f"{format_eval_metrics(val_metrics)}{best_text}{ablation_text}"
                    )
                    for example in val_metrics["examples"]:
                        log_and_print(f"    [{example['id']}] REF: {example['ref']}")
                        log_and_print(f"    [{example['id']}] HYP: {example['hyp']}")
                    tracker.log_metrics(
                        "val", step=optimizer_step, split=val_name,
                        **{key: val for key, val in val_metrics.items() if key != "examples"}, **ablation_wers,
                    )
                tracker.update(
                    step=optimizer_step, total_steps=total_optimizer_steps,
                    val_wer=next(iter(val_wers.values())), val_wers=val_wers,
                    best_val_wer=round(best_val_wer * 100, 2), best_val_step=best_val_step,
                )
                runs_lib.refresh_run_views(run_dir, log_and_print)
                window = reset_window_stats()  # exclude eval time from training throughput

            if C.CHECKPOINT_EVERY and optimizer_step % C.CHECKPOINT_EVERY == 0 and optimizer_step <= total_optimizer_steps:
                if hub:
                    hub.wait()  # the upload reads checkpoint/, which save_checkpoint is about to replace
                save_checkpoint(checkpoint_dir, model, optimizer, lr_scheduler, {
                    "optimizer_step": optimizer_step, "micro_step": micro_step, "epoch": epoch,
                    "epoch_batches_done": epoch_batches_done, "best_val_wer": best_val_wer, "best_val_step": best_val_step,
                })
                tracker.update(checkpoint_step=optimizer_step)
                log_and_print(f"checkpoint: step {optimizer_step} -> {checkpoint_dir}")
                if hub:
                    runs_lib.refresh_run_views(run_dir, log_and_print)
                    hub.push(f"step {optimizer_step}")

            if optimizer_step >= total_optimizer_steps:
                break

            data_wait_start = time.time()

        epoch_completed = (
            epoch_batches_done >= len(epoch_sampler)
            or (not args.max_steps and not C.TRAIN_STEPS and epoch == C.EPOCHS - 1 and optimizer_step >= total_optimizer_steps)
        )
        if C.SAVE_EPOCH_CHECKPOINTS and epoch_completed:
            epoch_num = epoch + 1
            epoch_summary = {
                "epoch": epoch_num,
                "step": optimizer_step,
                "total_steps": total_optimizer_steps,
                "best_val_wer": round(best_val_wer * 100, 2) if best_val_step is not None else None,
                "best_val_step": best_val_step,
                "val_wer": tracker.summary.get("val_wer"),
                "val_wers": tracker.summary.get("val_wers"),
                "train_loss": tracker.summary.get("train_loss"),
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            epoch_dir = save_epoch_checkpoint(run_dir, epoch_num, model, epoch_summary)
            tracker.update(last_epoch_checkpoint=epoch_num)
            log_and_print(f"epoch checkpoint: epoch {epoch_num} step {optimizer_step} -> {epoch_dir}")

        if optimizer_step >= total_optimizer_steps:
            break

    progress_bar.close()
    log_and_print(
        f"training done: {optimizer_step} steps in {format_duration(time.time() - train_start_time)}, "
        f"best val WER {best_val_wer * 100:.2f} @ step {best_val_step}"
    )

    # Save trained LoRA adapter and projector; runs/latest_model -> the newest (non-smoke) run that has weights
    if hub:
        hub.wait()
    model.save(run_dir)
    tracker.update(weights_saved_step=optimizer_step)
    if hub:
        hub.push(f"trained weights at step {optimizer_step}", final=True)
    if not args.max_steps:
        runs_lib.update_latest_link(run_dir, "latest_model")
    log_and_print("saved", run_dir)

    if args.max_steps:
        return model, featurizer  # Smoke test run: skip full evaluation on test splits

    test_results = run_test_evaluation(run_dir, featurizer, model, log_fn=log_and_print)
    wer_summary = {split_name: round(metrics["wer"] * 100, 2) for split_name, metrics in test_results.items()}
    for split_name, metrics in test_results.items():
        tracker.log_metrics("test", step=optimizer_step, split=split_name, **metrics)
    tracker.update(test_wer=wer_summary)
    log_and_print("TEST", json.dumps(wer_summary))
    return model, featurizer
