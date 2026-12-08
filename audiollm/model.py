"""
SpeechLLM = backbone (LLM + LoRA + tokenizer) + audio projector, laid out as
[BOS][audio tokens][PROMPT][text][EOS] (or without [BOS] on BOS-less tokenizers like Qwen3), with the loss on [text][EOS] only.
"""
import math
import os
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from audiollm import config as C
from audiollm.backbone import attach_lora, describe_llm, describe_lora_placement, load_llm
from audiollm.compressors import build_compressor, compute_token_energy
from audiollm.merging import merge_tokens
from audiollm.projectors import build_projector
from audiollm.projectors.base import ProjectorOutput
from audiollm.utils import trainable_dtype


def decode_token_budget(audio_seconds):
    """Max new tokens for one utterance: MAX_TOKENS_PER_SEC * sec + MAX_TOKENS_PAD, never above MAX_NEW_TOKENS."""
    if C.MAX_TOKENS_PER_SEC <= 0:
        return C.MAX_NEW_TOKENS
    return min(C.MAX_NEW_TOKENS, math.ceil(C.MAX_TOKENS_PER_SEC * audio_seconds) + C.MAX_TOKENS_PAD)


class SpeechLLM(nn.Module):
    def __init__(self, tokenizer, llm, projector, compressor=None):
        super().__init__()
        self.tokenizer = tokenizer
        self.llm = llm
        self.projector = projector
        self.compressor = compressor if compressor is not None else build_compressor("none", llm.config.hidden_size)
        self.last_compress_output = None
        self.prompt_token_ids = tokenizer(C.PROMPT, add_special_tokens=False).input_ids
        self.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    @classmethod
    def load(cls, saved_run_dir=None, trainable=False):
        """
        Fresh LoRA + projector (saved_run_dir=None), or a run's lora/ + proj.pt (trainable=True keeps the loaded
        LoRA trainable, for INIT_FROM). The projector is built before LoRA, so seeded inits match older runs.
        """
        tokenizer, llm = load_llm(saved_run_dir)
        embedding_std = llm.get_input_embeddings().weight.float().std().item()
        projector = build_projector(C.N_MELS, llm.config.hidden_size, embedding_std).to(C.DEVICE, trainable_dtype())
        llm = attach_lora(llm, saved_run_dir, trainable)
        if saved_run_dir is not None:
            projector.load_checkpoint(torch.load(os.path.join(saved_run_dir, "proj.pt"), map_location=C.DEVICE))
        compressor = build_compressor(
            C.COMPRESSOR,
            llm.config.hidden_size,
            seed=C.SEED,
            max_span=C.COMPRESS_MAX_SPAN,
            theta_sil=C.COMPRESS_THETA_SIL,
            s_floor=C.COMPRESS_S_FLOOR,
            predictor_path=C.COMPRESS_MEL_PREDICTOR,
            cif_hidden=C.COMPRESS_CIF_HIDDEN,
            init_retention=C.COMPRESS_RETENTION if C.COMPRESS_RETENTION < 1.0 else 0.5,
            lambda_qty=C.COMPRESS_CIF_LAMBDA,
            scale_to_budget=C.COMPRESS_CIF_SCALE,
            stack=C.STACK,
            mel_dim=C.N_MELS,
        )
        has_trainable_comp = any(p.requires_grad for p in compressor.parameters())
        if has_trainable_comp:
            compressor = compressor.to(C.DEVICE, trainable_dtype())
        else:
            compressor = compressor.to(C.DEVICE)
        if saved_run_dir is not None and C.COMPRESSOR != "none" and has_trainable_comp:
            comp_path = os.path.join(saved_run_dir, "compressor.pt")
            if os.path.exists(comp_path):
                compressor.load_state_dict(torch.load(comp_path, map_location=C.DEVICE, weights_only=True))
        model = cls(tokenizer, llm, projector, compressor=compressor)
        embed_path = os.path.join(saved_run_dir, "embed.pt") if saved_run_dir is not None else None
        model.setup_embeddings(embed_path if embed_path and os.path.exists(embed_path) else None,
                               trainable=trainable and C.TRAIN_EMBEDDINGS)
        return model

    def setup_embeddings(self, embed_path=None, trainable=False):
        """
        Load a run's trained (tied) embedding matrix from embed.pt and/or make it trainable (TRAIN_EMBEDDINGS): an fp32
        master copy that both the input lookup and lm_head share. Without either, the backbone's weights stay as loaded.
        """
        embedding = self.llm.get_input_embeddings()
        self.custom_embeddings = bool(embed_path) or trainable
        if not self.custom_embeddings:
            return
        weight = torch.load(embed_path, map_location=C.DEVICE) if embed_path else embedding.weight.data
        assert weight.shape == embedding.weight.shape, f"embed.pt {tuple(weight.shape)} vs model {tuple(embedding.weight.shape)}"
        dtype = torch.float32 if trainable else embedding.weight.dtype
        embedding.weight = nn.Parameter(weight.to(C.DEVICE, dtype), requires_grad=trainable)
        output = self.llm.get_output_embeddings()
        if getattr(self.llm.config, "tie_word_embeddings", False) and output is not None:
            output.weight = embedding.weight

    @staticmethod
    def _umask_permissions(lora_dir):
        """
        safetensors' Rust writer creates adapter_model.safetensors with mode 0600 regardless of the process umask, and on
        a POSIX-ACL directory that zeroes the ACL mask, so teammates (group/ACL users) cannot read the checkpoint.
        Reset every saved LoRA file to the mode a normal open() would give: 0o666 & ~umask.
        """
        umask = os.umask(0)
        os.umask(umask)
        for name in os.listdir(lora_dir):
            path = os.path.join(lora_dir, name)
            if os.path.isfile(path):
                os.chmod(path, 0o666 & ~umask)

    def save(self, run_dir):
        self.llm.save_pretrained(os.path.join(run_dir, "lora"))
        self._umask_permissions(os.path.join(run_dir, "lora"))
        torch.save(self.projector.state_dict(), os.path.join(run_dir, "proj.pt"))
        if any(p.requires_grad for p in self.compressor.parameters()):
            torch.save(self.compressor.state_dict(), os.path.join(run_dir, "compressor.pt"))
        if self.custom_embeddings:
            torch.save(self.llm.get_input_embeddings().weight.data.to(C.DTYPE), os.path.join(run_dir, "embed.pt"))

    def embedding_parameters(self):
        weight = self.llm.get_input_embeddings().weight
        return [weight] if weight.requires_grad else []

    def lora_parameters(self):
        embedding = self.llm.get_input_embeddings().weight
        return [param for param in self.llm.parameters() if param.requires_grad and param is not embedding]

    def compressor_parameters(self):
        return [param for param in self.compressor.parameters() if param.requires_grad]

    def build_inputs(self, batch, is_train, audio_ablation="none"):
        """
        Project a collated batch's features and lay out each utterance as [BOS?][audio][prompt][target if is_train],
        padded with the pad-token embedding: right-padded for training, left-padded for batched generation.

        audio_ablation: "none" | "shuffle" (each utterance gets its batch neighbour's audio) | "zeros" (all-zero
        features, the MVN mean).

        Returns:
            inputs_embeds (batch, len, hidden), attention_mask (batch, len), labels (batch, len; -100 on everything
            but the target), and the ProjectorOutput.
        """
        features, feature_lengths = batch["features"], batch["feature_lengths"]
        utt_ids = batch.get("id")
        if audio_ablation == "shuffle":
            features, feature_lengths = features.roll(-1, 0), feature_lengths.roll(-1, 0)
            if utt_ids is not None and len(utt_ids) > 1:
                utt_ids = list(utt_ids[1:]) + [utt_ids[0]]
        elif audio_ablation == "zeros":
            features = torch.zeros_like(features)
        elif audio_ablation != "none":
            raise ValueError(f"unknown audio ablation {audio_ablation!r} (expected 'none', 'shuffle' or 'zeros')")
        proj_dtype = next(self.projector.parameters()).dtype
        features_dev = features.to(C.DEVICE, proj_dtype)
        feature_lengths_dev = feature_lengths.to(C.DEVICE)
        projected = self.projector(features_dev, feature_lengths_dev)
        if C.COMPRESSOR != "none":
            energy = compute_token_energy(features_dev, projected.lengths, C.STACK, mel_lengths=feature_lengths_dev)
            aux_features = {
                "mel": features_dev,
                "mel_lengths": feature_lengths_dev,
                "energy": energy,
                "utt_ids": utt_ids,
            }
            compress_out = self.compressor(projected.embeds, projected.lengths, C.COMPRESS_RETENTION, aux_features)
            self.last_compress_output = compress_out
            aux_loss = projected.aux_loss
            if compress_out.aux_loss is not None and (
                compress_out.aux_loss.requires_grad or float(compress_out.aux_loss.detach().item()) != 0.0
            ):
                aux_loss = compress_out.aux_loss if aux_loss is None else aux_loss + compress_out.aux_loss
            stats = {**projected.stats, **compress_out.stats}
            projected = ProjectorOutput(compress_out.z, compress_out.out_lengths, aux_loss, stats)
        else:
            self.last_compress_output = None
            projected = merge_tokens(projected)

        embed_tokens = self.llm.get_input_embeddings()
        has_bos = self.tokenizer.bos_token_id is not None
        bos_prefix = ([embed_tokens(torch.tensor([self.tokenizer.bos_token_id], device=C.DEVICE)).to(C.DTYPE)]
                      if has_bos else [])
        n_bos = int(has_bos)
        row_prompts = batch.get("prompt_ids") or [None] * len(batch["target"])
        sequences, labels = [], []
        for row, target in enumerate(batch["target"]):
            audio_embeds = projected.embeds[row, :int(projected.lengths[row])].to(C.DTYPE)
            prompt_ids = row_prompts[row] or self.prompt_token_ids
            text_token_ids = prompt_ids + (target if is_train else [])
            text_embeds = embed_tokens(torch.tensor(text_token_ids, device=C.DEVICE)).to(C.DTYPE)
            sequences.append(torch.cat([*bos_prefix, audio_embeds, text_embeds], dim=0))
            if is_train:
                labels.append([-100] * (n_bos + audio_embeds.shape[0] + len(prompt_ids)) + target)

        max_len, hidden = max(seq.shape[0] for seq in sequences), sequences[0].shape[1]
        pad_token_embed = embed_tokens(torch.tensor([self.pad_token_id], device=C.DEVICE)).to(C.DTYPE)
        inputs_embeds = pad_token_embed.expand(len(sequences), max_len, hidden).clone()
        attention_mask = torch.zeros(len(sequences), max_len, device=C.DEVICE, dtype=torch.long)
        target_labels = torch.full((len(sequences), max_len), -100, device=C.DEVICE, dtype=torch.long)
        for row, seq in enumerate(sequences):
            positions = slice(0, len(seq)) if is_train else slice(max_len - len(seq), max_len)
            inputs_embeds[row, positions] = seq
            attention_mask[row, positions] = 1
            if is_train:
                target_labels[row, :len(seq)] = torch.tensor(labels[row], device=C.DEVICE)
        return inputs_embeds, attention_mask, target_labels, projected

    def forward(self, batch):
        """Training loss (LM loss + projector aux loss) for a collated batch; also returns the masks and stats."""
        inputs_embeds, attention_mask, target_labels, projected = self.build_inputs(batch, is_train=True)
        # lm_head only at the positions that predict a target token (not over audio/prompt/pad): same mean token CE as
        # the HF loss, without materialising (batch, len, vocab) logits
        causal_lm = self.llm.get_base_model()
        hidden = causal_lm.model(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                                 use_cache=False).last_hidden_state
        shift_labels = target_labels[:, 1:]
        predict_mask = shift_labels != -100
        logits = causal_lm.lm_head(hidden[:, :-1][predict_mask]).float()
        loss = F.cross_entropy(logits, shift_labels[predict_mask])
        if projected.aux_loss is not None:
            loss = loss + projected.aux_loss
        return loss, {"attention_mask": attention_mask, "target_labels": target_labels, "projected": projected}

    @torch.no_grad()
    def generate_transcripts(self, inputs_embeds, attention_mask, audio_seconds):
        """
        Greedy-decode a left-padded batch. The batch runs up to the largest per-utterance budget
        (decode_token_budget), then each hypothesis is cut to its own budget, so a looping utterance cannot emit more
        than ~MAX_TOKENS_PER_SEC tokens per second of audio.
        """
        budgets = [decode_token_budget(sec) for sec in audio_seconds]
        extra_kwargs = {"no_repeat_ngram_size": C.NO_REPEAT_NGRAM_SIZE} if C.NO_REPEAT_NGRAM_SIZE > 0 else {}
        generated_token_ids = self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max(budgets),
            do_sample=False,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.pad_token_id,
            use_cache=True,
            **extra_kwargs,
        )
        return [self.tokenizer.decode(tokens[:budget], skip_special_tokens=True)
                for tokens, budget in zip(generated_token_ids, budgets)]

    @torch.no_grad()
    def transcribe(self, batch, audio_ablation="none"):
        """Hypotheses for a collated batch, plus the ProjectorOutput (for token counts)."""
        inputs_embeds, attention_mask, _, projected = self.build_inputs(batch, is_train=False,
                                                                        audio_ablation=audio_ablation)
        return self.generate_transcripts(inputs_embeds, attention_mask, batch["sec"]), projected

    def summary(self):
        """
        Model summary for the run log: LLM shape, parameter counts per component (frozen vs trainable, dtype), the
        projector's layers and where LoRA sits.

        Returns:
            tuple[str, dict]: the printable text and {"params_*": count} for summary.json.
        """
        def count(params):
            params = list(params)
            return sum(p.numel() for p in params), sum(p.numel() for p in params if p.requires_grad), \
                sorted({str(p.dtype).removeprefix("torch.") for p in params})

        llm_groups = defaultdict(list)
        lora_params = []
        for name, param in self.llm.named_parameters():
            if "lora_" in name:
                lora_params.append(param)
            elif ".layers." in name:
                llm_groups["decoder layers"].append(param)
            elif "embed" in name:
                llm_groups["embeddings"].append(param)
            elif "lm_head" in name:
                llm_groups["lm_head (untied)"].append(param)
            else:
                llm_groups["final norm / other"].append(param)

        rows = []  # (label, total, trainable, dtypes)
        llm_base = [p for group in llm_groups.values() for p in group]
        rows.append(("LLM base", *count(llm_base)))
        rows += [(f"  {label}", *count(params)) for label, params in llm_groups.items()]
        rows.append(("LoRA adapters", *count(lora_params)))
        rows.append((f"projector ({self.projector.name})", *count(self.projector.parameters())))
        for child_name, child in self.projector.named_children():
            n_params = sum(p.numel() for p in child.parameters())
            if n_params:
                rows.append((f"  {child_name}", *count(child.parameters())))
        comp_params = list(self.compressor.parameters())
        if comp_params:
            rows.append((f"compressor ({self.compressor.name})", *count(comp_params)))
        total = count(list(self.llm.parameters()) + list(self.projector.parameters()) + comp_params)
        rows.append(("total", *total))

        def fmt_count(n):
            return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.2f}M" if n >= 1e5 else f"{n / 1e3:.1f}K" if n else "0"

        lines = ["model summary", f"  {describe_llm(self.llm)}", f"  projector {self.projector.describe()}",
                 f"  {describe_lora_placement(self.llm)}", "",
                 f"  {'component':<28} {'params':>10} {'trainable':>10}  dtype"]
        for label, n_total, n_trainable, dtypes in rows:
            lines.append(f"  {label:<28} {fmt_count(n_total):>10} {fmt_count(n_trainable):>10}  {','.join(dtypes)}")
        lines.append(f"  trainable fraction {total[1] / total[0] * 100:.2f}%")
        lines += ["", "  projector modules:"] + [f"    {line}" for line in repr(self.projector).splitlines()]
        counts = {
            "params_total": total[0],
            "params_trainable": total[1],
            "params_llm": count(llm_base)[0],
            "params_lora": count(lora_params)[0],
            "params_projector": count(self.projector.parameters())[0],
        }
        if comp_params:
            counts["params_compressor"] = count(comp_params)[0]
        return "\n".join(lines), counts
