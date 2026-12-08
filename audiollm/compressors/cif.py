"""Level 2 learned Continuous Integrate-and-Fire (CIF) compressor."""
import math
import time

import torch
import torch.nn as nn

from audiollm.compressors.base import (
    BaseCompressor,
    CompressOutput,
    compute_stats,
    exact_budget,
    integrate_and_fire,
    make_identity_output,
    mask_padding,
)


class CIFCompressor(BaseCompressor):
    """
    Lightweight learned Continuous Integrate-and-Fire compressor (~0.39M params at hidden=1024, cif_hidden=128).
    Predicts per-token firing weights alpha_t via masked Conv1d(k=3) -> GELU -> Linear -> sigmoid,
    trained end-to-end with ASR loss + relative squared quantity loss.
    """

    name = "cif"

    def __init__(
        self,
        hidden_size: int,
        cif_hidden: int = 128,
        init_retention: float = 0.5,
        lambda_qty: float = 1.0,
        scale_to_budget: bool = True,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.cif_hidden = int(cif_hidden)
        self.lambda_qty = float(lambda_qty)
        self.scale_to_budget = bool(scale_to_budget)

        self.conv = nn.Conv1d(self.hidden_size, self.cif_hidden, kernel_size=3, padding=1)
        self.act = nn.GELU()
        self.proj = nn.Linear(self.cif_hidden, 1)

        # Warm-start anti-collapse init: alpha_t ≈ init_retention at step 0
        r = min(max(float(init_retention), 0.05), 0.95)
        nn.init.normal_(self.proj.weight, mean=0.0, std=1e-4)
        nn.init.constant_(self.proj.bias, math.log(r / (1.0 - r)))

    def predict_alpha(self, h: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Compute strictly batch-invariant firing weights alpha [B, N_max] in float32 (0 on padding)."""
        h_masked = mask_padding(h, lengths)
        conv_in = h_masked.to(dtype=self.conv.weight.dtype).transpose(1, 2)  # [B, D, N_max]
        x = self.conv(conv_in).transpose(1, 2)                               # [B, N_max, cif_hidden]
        x = mask_padding(x, lengths)
        x = self.act(x)
        logits = self.proj(x).squeeze(-1).float()                            # [B, N_max]
        alpha = torch.sigmoid(logits)
        return mask_padding(alpha, lengths)

    def forward(
        self,
        h: torch.Tensor,
        lengths: torch.Tensor,
        retention: float,
        aux_features: dict,
    ) -> CompressOutput:
        t0 = time.perf_counter()
        lengths_long = lengths.to(device=h.device, dtype=torch.long)
        extra_params = sum(p.numel() for p in self.parameters())
        if retention >= 1.0:
            zero_loss = 0.0 * sum(p.float().sum() for p in self.parameters())
            return make_identity_output(
                h,
                lengths_long,
                t0,
                aux_loss=zero_loss,
                extra_stats={
                    "extra_params": extra_params,
                    "empty_rate": 0.0,
                    "raw_mean_alpha": 1.0,
                },
            )

        alpha = self.predict_alpha(h, lengths_long)
        lengths_f = lengths_long.to(dtype=torch.float32)
        target_sum = float(retention) * lengths_f
        pred_sum = alpha.sum(dim=1)
        aux_loss = self.lambda_qty * (((pred_sum - target_sum) / target_sum.clamp(min=1.0)) ** 2).mean()

        if self.scale_to_budget:
            m_target = exact_budget(lengths_long, retention)
            scale = m_target.to(torch.float32) / pred_sum.clamp(min=1e-6)
            alpha_eff = mask_padding(alpha * scale.unsqueeze(1), lengths_long)
            z, out_lengths, group_spans = integrate_and_fire(h, alpha_eff, lengths_long, m_target)
        else:
            z, out_lengths, group_spans = integrate_and_fire(h, alpha, lengths_long, out_lengths=None)

        extra_stats = {
            "extra_params": extra_params,
            "empty_rate": float((pred_sum < 1.0).float().mean().item()),
            "raw_mean_alpha": float((pred_sum / lengths_f.clamp(min=1.0)).mean().item()),
            "qty_loss": float(aux_loss.detach().item()),
        }
        return CompressOutput(
            z=z,
            out_lengths=out_lengths,
            group_spans=group_spans,
            aux_loss=aux_loss,
            stats=compute_stats(lengths_long, out_lengths, group_spans, t0, extra_stats),
        )
