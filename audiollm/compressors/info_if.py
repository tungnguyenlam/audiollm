"""Level 0+/1 Information-Rate Integrate-and-Fire (InfoIF) compressor with CausalMelPredictor."""
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from audiollm.compressors.base import (
    BaseCompressor,
    CompressOutput,
    compute_stats,
    exact_budget,
    integrate_and_fire,
    make_identity_output,
    mask_padding,
)


class CausalMelPredictor(nn.Module):
    """
    Lightweight strictly causal next-frame Gaussian log-Mel predictor (~1.49M params at hidden=384, 2 layers).
    Predicts (mu_u, log_var_u) for frame u from x_{<u} by prepending a zero start frame and dropping the last frame.
    """

    def __init__(
        self,
        input_dim: int = 80,
        hidden_size: int = 384,
        num_layers: int = 2,
        min_log_var: float = -6.0,
        max_log_var: float = 6.0,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.min_log_var = float(min_log_var)
        self.max_log_var = float(max_log_var)
        self.gru = nn.GRU(
            input_size=self.input_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(self.hidden_size, 2 * self.input_dim)

    def forward(self, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mu, log_var) each [B, T, input_dim] strictly causally from mel_{<u}."""
        batch_size, num_frames, feat_dim = mel.shape
        if num_frames == 0:
            empty = mel.new_zeros((batch_size, 0, feat_dim))
            return empty, empty
        zero_start = mel.new_zeros((batch_size, 1, feat_dim))
        x_in = torch.cat([zero_start, mel[:, :-1, :]], dim=1)
        out, _ = self.gru(x_in)
        params = self.head(out)
        mu, log_var = params.chunk(2, dim=-1)
        log_var = log_var.clamp(min=self.min_log_var, max=self.max_log_var)
        return mu, log_var

    def frame_nll(self, mel: torch.Tensor, mel_lengths: torch.Tensor | None = None) -> torch.Tensor:
        """Per-frame diagonal-Gaussian negative log-likelihood [B, T] (padded frames masked to 0)."""
        param_dtype = next(self.parameters()).dtype
        mel_in = mel.to(dtype=param_dtype)
        mu, log_var = self.forward(mel_in)
        mel_f = mel.float()
        mu_f = mu.float()
        log_var_f = log_var.float()
        nll = 0.5 * (
            math.log(2.0 * math.pi)
            + log_var_f
            + (mel_f - mu_f).pow(2) * torch.exp(-log_var_f)
        ).sum(dim=-1)
        if mel_lengths is not None:
            nll = mask_padding(nll, mel_lengths)
        return nll

    def token_surprisal(
        self,
        mel: torch.Tensor,
        token_lengths: torch.Tensor,
        stack: int = 8,
        mel_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Average causal frame NLL over each token's `stack` frames -> [B, N_max], strictly masked for batch invariance.
        """
        batch_size, num_frames, feat_dim = mel.shape
        device = mel.device
        token_lengths_long = token_lengths.to(device=device, dtype=torch.long)
        n_max = int(token_lengths_long.max().item()) if batch_size > 0 else 0
        if batch_size == 0 or n_max == 0:
            return mel.new_zeros((batch_size, n_max), dtype=torch.float32)

        target_frames = n_max * stack
        if mel_lengths is not None:
            mel_lengths_long = mel_lengths.to(device=device, dtype=torch.long)
            nll = self.frame_nll(mel, mel_lengths=mel_lengths_long)
            if num_frames < target_frames:
                nll = F.pad(nll, (0, target_frames - num_frames), value=0.0)
            elif num_frames > target_frames:
                nll = nll[:, :target_frames]
            valid_frames = torch.arange(target_frames, device=device).unsqueeze(0) < mel_lengths_long.unsqueeze(1)
        else:
            # Pad or slice mel to target_frames with zeros before causal NLL so unbatched and batched agree exactly
            if num_frames < target_frames:
                mel_aligned = F.pad(mel, (0, 0, 0, target_frames - num_frames), value=0.0)
            elif num_frames > target_frames:
                mel_aligned = mel[:, :target_frames, :]
            else:
                mel_aligned = mel
            nll = self.frame_nll(mel_aligned, mel_lengths=None)
            valid_frames = torch.arange(target_frames, device=device).unsqueeze(0) < (token_lengths_long * stack).unsqueeze(1)

        nll_blocks = nll.reshape(batch_size, n_max, stack)
        valid_blocks = valid_frames.reshape(batch_size, n_max, stack)
        nll_sum = (nll_blocks * valid_blocks.to(torch.float32)).sum(dim=-1)
        frame_cnt = valid_blocks.sum(dim=-1).clamp(min=1).to(torch.float32)
        return mask_padding(nll_sum / frame_cnt, token_lengths_long)


class InfoIFCompressor(BaseCompressor):
    """
    Information-Rate Integrate-and-Fire compressor: allocates token budget proportionally to
    per-token acoustic surprisal from a frozen CausalMelPredictor, then pools via exact-budget IF.
    """

    name = "info_if"

    def __init__(
        self,
        predictor: CausalMelPredictor | None = None,
        predictor_path: str = "",
        s_floor: float = 0.0,
        eps: float = 1e-4,
        stack: int = 8,
        mel_dim: int = 80,
        seed: int = 0,
    ):
        super().__init__()
        self.s_floor = float(s_floor)
        self.eps = float(eps)
        self.stack = int(stack)
        if predictor is not None:
            self.predictor = predictor
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                self.predictor = CausalMelPredictor(input_dim=mel_dim)
            if predictor_path:
                state = torch.load(predictor_path, map_location="cpu", weights_only=True)
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                self.predictor.load_state_dict(state)
        for p in self.predictor.parameters():
            p.requires_grad_(False)
        self.predictor.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.predictor.eval()
        return self

    def forward(
        self,
        h: torch.Tensor,
        lengths: torch.Tensor,
        retention: float,
        aux_features: dict,
    ) -> CompressOutput:
        t0 = time.perf_counter()
        lengths_long = lengths.to(device=h.device, dtype=torch.long)
        batch_size, n_max, _ = h.shape
        if retention >= 1.0 or n_max <= 1:
            return make_identity_output(h, lengths_long, t0)

        out_lengths = exact_budget(lengths_long, retention)
        aux = aux_features or {}

        with torch.no_grad():
            if aux.get("mel") is not None:
                pred_device = next(self.predictor.parameters()).device
                mel = aux["mel"].to(device=pred_device)
                mel_lengths = aux.get("mel_lengths")
                if mel_lengths is not None:
                    mel_lengths = mel_lengths.to(device=pred_device)
                s_t = self.predictor.token_surprisal(
                    mel,
                    lengths_long.to(device=pred_device),
                    stack=self.stack,
                    mel_lengths=mel_lengths,
                ).to(device=h.device, dtype=torch.float32)
                if s_t.shape[1] < n_max:
                    s_t = F.pad(s_t, (0, n_max - s_t.shape[1]), value=0.0)
                elif s_t.shape[1] > n_max:
                    s_t = s_t[:, :n_max]
            else:
                h_f = mask_padding(h.detach().float(), lengths_long)
                diffs = torch.linalg.vector_norm(h_f[:, 1:] - h_f[:, :-1], dim=-1)
                s_t = F.pad(diffs, (1, 0), value=0.0)

            s_tilde = torch.clamp(s_t - self.s_floor, min=self.eps)
            s_tilde = mask_padding(s_tilde, lengths_long)
            alpha = out_lengths.to(torch.float32).unsqueeze(1) * s_tilde / s_tilde.sum(dim=1, keepdim=True).clamp(min=1e-8)
            alpha = mask_padding(alpha, lengths_long)

        z, out_lengths, group_spans = integrate_and_fire(h, alpha, lengths_long, out_lengths)
        valid_tokens = max(1, int(lengths_long.sum().item()))
        mean_surprisal = float(mask_padding(s_t, lengths_long).sum().item() / valid_tokens)
        return CompressOutput(
            z=z,
            out_lengths=out_lengths,
            group_spans=group_spans,
            aux_loss=h.new_zeros((), dtype=torch.float32),
            stats=compute_stats(lengths_long, out_lengths, group_spans, t0, {"mean_surprisal": mean_surprisal}),
        )
