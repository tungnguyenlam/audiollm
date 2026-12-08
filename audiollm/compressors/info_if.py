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

    def arch_dict(self) -> dict:
        return {"type": "gru", "input_dim": self.input_dim, "hidden_size": self.hidden_size,
                "num_layers": self.num_layers, "min_log_var": self.min_log_var, "max_log_var": self.max_log_var}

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


class _CausalConvBlock(nn.Module):
    """
    Pre-norm residual block: x + W_out(GELU(dilated causal conv(LN(x)))), on [B, T, C]. The dilated causal conv is
    computed as ONE GEMM over the k left-shifted copies of the input (concatenated on channels): identical maths to
    nn.Conv1d with left padding (|diff| 2e-13 in fp64), but MIOpen has no fast dilated-conv1d kernel on the
    RX 9060 XT (~500 ms per layer fwd+bwd at B=32, T=1500 vs ~9 ms as a GEMM), and GEMMs never re-tune per shape.
    """

    def __init__(self, channels: int, kernel_size: int, dilation: int):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.left_pad = (self.kernel_size - 1) * self.dilation
        self.norm = nn.LayerNorm(channels)
        self.conv = nn.Linear(self.kernel_size * channels, channels)  # taps ordered oldest ... current frame
        self.proj = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, T, C]
        num_frames = x.shape[1]
        y = F.pad(self.norm(x), (0, 0, self.left_pad, 0))  # zeros before frame 0 only: strictly causal
        taps = torch.cat(
            [y[:, j * self.dilation: j * self.dilation + num_frames] for j in range(self.kernel_size)], dim=-1
        )
        return x + self.proj(F.gelu(self.conv(taps)))


class CausalConvMelPredictor(nn.Module):
    """
    Strictly causal next-frame Gaussian log-Mel predictor built from dilated causal 1-D convolutions (a TCN), the
    workplan's allowed alternative to the GRU. Same interface and Gaussian head as CausalMelPredictor, but it is parallel
    over time: a GRU must step through ~11k frames sequentially for a 110 s clip (~2.5 s on the RX 9060 XT), which
    outweighs the prefill time that compression saves. Defaults: 192 channels, kernel 3, dilations (1..16) x 2 ->
    1.53 M params, receptive field 1 + 2 * 2 * 31 = 125 frames (1.25 s) of strictly past context.
    """

    def __init__(
        self,
        input_dim: int = 80,
        channels: int = 192,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 1, 2, 4, 8, 16),
        min_log_var: float = -6.0,
        max_log_var: float = 6.0,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.dilations = tuple(int(d) for d in dilations)
        self.min_log_var = float(min_log_var)
        self.max_log_var = float(max_log_var)
        self.inp = nn.Linear(self.input_dim, self.channels)
        self.blocks = nn.ModuleList(_CausalConvBlock(self.channels, self.kernel_size, d) for d in self.dilations)
        self.out_norm = nn.LayerNorm(self.channels)
        self.head = nn.Linear(self.channels, 2 * self.input_dim)

    @property
    def receptive_field(self) -> int:
        """Number of past frames (strictly before u) that can influence the prediction for frame u."""
        return 1 + sum((self.kernel_size - 1) * d for d in self.dilations)

    def forward(self, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mu, log_var) each [B, T, input_dim] strictly causally from mel_{<u}."""
        batch_size, num_frames, feat_dim = mel.shape
        if num_frames == 0:
            empty = mel.new_zeros((batch_size, 0, feat_dim))
            return empty, empty
        x_in = torch.cat([mel.new_zeros((batch_size, 1, feat_dim)), mel[:, :-1, :]], dim=1)  # shift: u sees < u
        x = self.inp(x_in)
        for block in self.blocks:
            x = block(x)
        params = self.head(self.out_norm(x))
        mu, log_var = params.chunk(2, dim=-1)
        log_var = log_var.clamp(min=self.min_log_var, max=self.max_log_var)
        return mu, log_var

    def arch_dict(self) -> dict:
        return {"type": "conv", "input_dim": self.input_dim, "channels": self.channels,
                "kernel_size": self.kernel_size, "dilations": list(self.dilations),
                "min_log_var": self.min_log_var, "max_log_var": self.max_log_var}

    frame_nll = CausalMelPredictor.frame_nll
    token_surprisal = CausalMelPredictor.token_surprisal


def build_mel_predictor(arch: dict | None = None, input_dim: int = 80) -> nn.Module:
    """Build a Mel predictor from a checkpoint "arch" dict. Missing "type" means the original GRU (legacy checkpoints)."""
    arch = dict(arch or {})
    kind = arch.pop("type", "gru")
    arch.setdefault("input_dim", input_dim)
    if kind == "gru":
        keys = ("input_dim", "hidden_size", "num_layers", "min_log_var", "max_log_var")
        return CausalMelPredictor(**{k: arch[k] for k in keys if k in arch})
    if kind == "conv":
        keys = ("input_dim", "channels", "kernel_size", "dilations", "min_log_var", "max_log_var")
        kwargs = {k: arch[k] for k in keys if k in arch}
        if "dilations" in kwargs:
            kwargs["dilations"] = tuple(kwargs["dilations"])
        return CausalConvMelPredictor(**kwargs)
    raise ValueError(f"unknown Mel predictor type {kind!r} (expected 'gru' or 'conv')")


def load_mel_predictor_checkpoint(path: str, input_dim: int = 80) -> nn.Module:
    """Load a predictor checkpoint ({"state_dict", "arch", ...} or a bare GRU state_dict) on CPU."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        predictor = build_mel_predictor(ckpt.get("arch"), input_dim=input_dim)
        predictor.load_state_dict(ckpt["state_dict"])
    else:
        predictor = CausalMelPredictor(input_dim=input_dim)
        predictor.load_state_dict(ckpt)
    return predictor


PREDICTOR_DTYPES = {"float64": torch.float64, "float32": torch.float32}


class InfoIFCompressor(BaseCompressor):
    """
    Information-Rate Integrate-and-Fire compressor: allocates token budget proportionally to
    per-token acoustic surprisal from a frozen CausalMelPredictor, then pools via exact-budget IF.
    """

    name = "info_if"

    def __init__(
        self,
        predictor: nn.Module | None = None,
        predictor_path: str = "",
        s_floor: float = 0.0,
        eps: float = 1e-4,
        stack: int = 8,
        mel_dim: int = 80,
        seed: int = 0,
        predictor_dtype: str = "float64",
    ):
        super().__init__()
        if predictor_dtype not in PREDICTOR_DTYPES:
            raise ValueError(f"predictor_dtype must be one of {sorted(PREDICTOR_DTYPES)}, got {predictor_dtype!r}")
        self.predictor_dtype = PREDICTOR_DTYPES[predictor_dtype]
        self.s_floor = float(s_floor)
        self.eps = float(eps)
        self.stack = int(stack)
        if predictor is not None:
            self.predictor = predictor
        elif predictor_path:
            self.predictor = load_mel_predictor_checkpoint(predictor_path, input_dim=mel_dim)
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                self.predictor = CausalMelPredictor(input_dim=mel_dim)
        for p in self.predictor.parameters():
            p.requires_grad_(False)
        self.predictor.eval()
        # The frozen predictor runs in float64 by default: in fp32 the batched MIOpen/cuDNN GRU gives surprisals that
        # depend on batch composition (|ds| ~ 6e-5 measured on the RX 9060 XT), which moves IF boundaries and breaks
        # batch invariance; float64 takes the native kernels and is invariant. predictor_dtype="float32" is ~6.5x
        # faster for the conv predictor (shifted GEMMs, no MIOpen RNN/conv kernels); use it only where
        # scripts/check_info_if_invariance.py has shown identical group spans on real data. Water-filling and IF
        # always stay in float64.
        self.predictor.to(dtype=self.predictor_dtype)

    def _ensure_predictor_dtype(self):
        if next(self.predictor.parameters()).dtype != self.predictor_dtype:
            self.predictor.to(dtype=self.predictor_dtype)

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
                self._ensure_predictor_dtype()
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
                ).to(device=h.device, dtype=torch.float64)
                if s_t.shape[1] < n_max:
                    s_t = F.pad(s_t, (0, n_max - s_t.shape[1]), value=0.0)
                elif s_t.shape[1] > n_max:
                    s_t = s_t[:, :n_max]
            else:
                h_f = mask_padding(h.detach().float(), lengths_long)
                diffs = torch.linalg.vector_norm(h_f[:, 1:] - h_f[:, :-1], dim=-1)
                s_t = F.pad(diffs, (1, 0), value=0.0).double()

            s_tilde = torch.clamp(s_t - self.s_floor, min=self.eps)
            s_tilde = mask_padding(s_tilde, lengths_long)
            alpha = water_fill_alpha(s_tilde, lengths_long, out_lengths, out_dtype=torch.float64)
            n_capped = int((alpha >= 1.0 - 1e-6).sum().item())  # padding has alpha = 0

        z, group_spans = capped_integrate_and_fire(h, alpha, lengths_long, out_lengths)
        valid_tokens = max(1, int(lengths_long.sum().item()))
        mean_surprisal = float(mask_padding(s_t, lengths_long).sum().item() / valid_tokens)
        return CompressOutput(
            z=z,
            out_lengths=out_lengths,
            group_spans=group_spans,
            aux_loss=h.new_zeros((), dtype=torch.float32),
            stats=compute_stats(
                lengths_long, out_lengths, group_spans, t0,
                {"mean_surprisal": mean_surprisal, "capped_frac": n_capped / valid_tokens},
            ),
        )


def water_fill_alpha(
    s_tilde: torch.Tensor,
    lengths: torch.Tensor,
    out_lengths: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Exact-mass IF weights with a per-token cap: alpha_t = min(1, c_i * s~_t), sum_t alpha_t = M_i exactly.

    The workplan formula alpha_t = M_i * s~_t / sum_j s~_j can give alpha_t > 1, in which case one input token
    fires several identical output tokens and wastes budget. Water-filling picks the unique c_i such that the
    capped weights still sum to M_i: sort s~ descending into v, and let k* be the first k < M_i with
    (M_i - k) * v_k <= sum_{j >= k} v_j (it always holds at k = M_i - 1). The k* largest tokens get alpha = 1 and the
    rest get c_i * s~ with c_i = (M_i - k*) / sum_{j >= k*} v_j. Every input token then feeds at most 2 outputs.

    Vectorised and batch-invariant: padding has s~ = 0 and sorts last (stable), so it never changes v_k or the
    suffix sums of valid tokens. Computed in float64 so the k* decision is robust to summation order.
    """
    _, n_max = s_tilde.shape
    device = s_tilde.device
    lengths_long = lengths.to(device=device, dtype=torch.long)
    m = out_lengths.to(device=device, dtype=torch.long)
    valid = torch.arange(n_max, device=device).unsqueeze(0) < lengths_long.unsqueeze(1)
    zero = torch.zeros((), device=device, dtype=torch.float64)
    s = torch.where(valid, s_tilde.double().clamp(min=0.0), zero)

    v, _ = torch.sort(s, dim=1, descending=True, stable=True)                     # [B, N_max]
    suffix = torch.flip(torch.cumsum(torch.flip(v, dims=[1]), dim=1), dims=[1])   # S_k = sum_{j >= k} v_j
    k_idx = torch.arange(n_max, device=device).unsqueeze(0)
    cond = ((m.unsqueeze(1) - k_idx).double() * v <= suffix * (1.0 + 1e-12)) & (k_idx < m.unsqueeze(1))
    k_star = torch.argmax(cond.to(torch.int8), dim=1)                             # first True; exists per row
    s_k = suffix.gather(1, k_star.unsqueeze(1)).squeeze(1).clamp(min=1e-300)
    c = (m - k_star).double() / s_k
    alpha = torch.minimum(torch.ones_like(s), c.unsqueeze(1) * s)
    alpha = torch.where(m.unsqueeze(1) >= lengths_long.unsqueeze(1), torch.ones_like(alpha), alpha)
    return torch.where(valid, alpha, zero).to(out_dtype)


def capped_integrate_and_fire(
    h: torch.Tensor,
    alpha: torch.Tensor,
    lengths: torch.Tensor,
    out_lengths: torch.Tensor,
    tol: float = 1e-9,
) -> tuple[torch.Tensor, list[list[tuple[int, int]]]]:
    """
    O(N) integrate-and-fire for weights with alpha_t <= 1 and sum_t alpha_t = M_i (water_fill_alpha output).

    With C_t = sum_{u <= t} alpha_u (rescaled so C_{N_i - 1} = M_i exactly) and j0 = floor(C_{t-1}), token t gives
    w0 = min(C_t, j0 + 1) - C_{t-1} to output j0 and w1 = max(C_t - (j0 + 1), 0) to output j0 + 1 (never more, since
    alpha_t <= 1). z_j = sum_t w h_t / sum_t w. Weights are computed in float64 without grad (the boundaries are not
    learned); the gradient flows through h. Unlike the shared O(N M) overlap engine in float32, the float64 prefix sum
    makes boundary decisions independent of padding / batch composition on GPU (fp32 resolution at C ~ 300 is 3e-5).
    """
    batch_size, n_max, hidden = h.shape
    device = h.device
    lengths_long = lengths.to(device=device, dtype=torch.long)
    m = out_lengths.to(device=device, dtype=torch.long)
    m_max = int(m.max().item())
    valid = torch.arange(n_max, device=device).unsqueeze(0) < lengths_long.unsqueeze(1)

    with torch.no_grad():
        a = torch.where(valid, alpha.double(), torch.zeros((), device=device, dtype=torch.float64))
        c = torch.cumsum(a, dim=1)
        total = c.gather(1, (lengths_long - 1).clamp(min=0).unsqueeze(1)).clamp(min=1e-300)
        scale = m.double().unsqueeze(1) / total
        c = c * scale
        c_prev = c - a * scale
        m_last = (m - 1).unsqueeze(1)
        j0 = torch.floor(c_prev + tol).to(torch.long).clamp(min=0)
        j0 = torch.minimum(j0, m_last)
        w0 = (torch.minimum(c, (j0 + 1).double()) - c_prev).clamp(min=0.0)
        w1 = (c - (j0 + 1).double()).clamp(min=0.0)
        has_w1 = (w1 > tol) & (j0 + 1 <= m_last)
        w1 = torch.where(has_w1, w1, torch.zeros_like(w1))
        j1 = torch.where(has_w1, j0 + 1, j0)
        w0 = torch.where(valid, w0, torch.zeros_like(w0)).to(torch.float32)
        w1 = torch.where(valid, w1, torch.zeros_like(w1)).to(torch.float32)
        scratch = torch.full_like(j0, m_max)
        idx0 = torch.where(valid, j0, scratch)
        idx1 = torch.where(valid, j1, scratch)

    h_f = torch.where(valid.unsqueeze(-1), h.float(), torch.zeros((), device=device, dtype=torch.float32))
    sums = torch.zeros(batch_size, m_max + 1, hidden, device=device, dtype=torch.float32)
    sums = sums.scatter_add(1, idx0.unsqueeze(-1).expand(-1, -1, hidden), h_f * w0.unsqueeze(-1))
    sums = sums.scatter_add(1, idx1.unsqueeze(-1).expand(-1, -1, hidden), h_f * w1.unsqueeze(-1))
    mass = torch.zeros(batch_size, m_max + 1, device=device, dtype=torch.float32)
    mass = mass.scatter_add(1, idx0, w0).scatter_add(1, idx1, w1)
    z = sums[:, :m_max] / mass[:, :m_max].clamp(min=1e-12).unsqueeze(-1)
    z = mask_padding(z, m).to(dtype=h.dtype)

    with torch.no_grad():
        big = torch.full_like(j0, 1 << 40)
        lo = torch.where(valid, j0, big).contiguous()
        hi = torch.where(valid, j1, big).contiguous()
        bins = torch.arange(m_max, device=device).unsqueeze(0).expand(batch_size, -1).contiguous()
        first = torch.searchsorted(hi, bins, right=False)
        last = torch.searchsorted(lo, bins, right=True)  # exclusive end
        first_cpu, last_cpu, m_cpu = first.cpu().tolist(), last.cpu().tolist(), m.cpu().tolist()
    group_spans = [list(zip(first_cpu[i][: m_cpu[i]], last_cpu[i][: m_cpu[i]])) for i in range(batch_size)]
    return z, group_spans
