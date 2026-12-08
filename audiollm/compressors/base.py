"""Shared interface, output dataclass, and vectorized utilities for token compressors."""
import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CompressOutput:
    z: torch.Tensor              # [B, M_max, D] compressed audio embeddings (zero-padded)
    out_lengths: torch.Tensor    # [B] LongTensor: exact M_i = max(1, int(R * N_i))
    group_spans: list            # list of length B; each element is list of (start_idx, end_idx) tuples (half-open)
    aux_loss: torch.Tensor       # scalar Tensor: 0.0 for Level 0-1; quantity_loss for CIF (Level 2)
    stats: dict = field(default_factory=dict)  # {"realized_R": float, "max_span": int, "merge_ms": float, ...}


def exact_budget(lengths: torch.Tensor, retention: float) -> torch.Tensor:
    """Exact per-utterance budget M_i = max(1, int(R * N_i)) using float64 floor."""
    lengths_long = lengths.to(dtype=torch.long)
    if retention >= 1.0:
        return lengths_long.clone()
    budget = (lengths_long.to(torch.float64) * float(retention)).floor().to(torch.long)
    budget = torch.clamp(budget, min=1)
    return torch.minimum(budget, lengths_long.clamp(min=1))


def mask_padding(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Zero out positions >= lengths along dim=1 (safe even if padded positions contain NaN/inf)."""
    if x.shape[0] == 0:
        return x
    max_len = x.shape[1]
    valid = torch.arange(max_len, device=x.device).unsqueeze(0) < lengths.to(device=x.device, dtype=torch.long).unsqueeze(1)
    while valid.ndim < x.ndim:
        valid = valid.unsqueeze(-1)
    return x.masked_fill(~valid, 0)


def compute_token_energy(
    mel: torch.Tensor,
    token_lengths: torch.Tensor,
    stack: int,
    mel_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Compute batch-invariant per-token energy [B, N_max] from MVN-normalised mel features [B, T, F].
    Averages across mel bins and valid frames in each `stack`-frame token; padded positions are 0.
    """
    batch_size, num_frames, _ = mel.shape
    device = mel.device
    token_lengths_long = token_lengths.to(device=device, dtype=torch.long)
    n_max = int(token_lengths_long.max().item()) if batch_size > 0 else 0
    if batch_size == 0 or n_max == 0:
        return mel.new_zeros((batch_size, n_max), dtype=torch.float32)

    target_frames = n_max * stack
    frame_energy = mel.float().mean(dim=-1)  # [B, T]
    if mel_lengths is not None:
        mel_lengths_long = mel_lengths.to(device=device, dtype=torch.long)
        frame_energy = mask_padding(frame_energy, mel_lengths_long)
        valid_frames = torch.arange(target_frames, device=device).unsqueeze(0) < mel_lengths_long.unsqueeze(1)
    else:
        valid_frames = torch.arange(target_frames, device=device).unsqueeze(0) < (token_lengths_long * stack).unsqueeze(1)

    if num_frames < target_frames:
        frame_energy = F.pad(frame_energy, (0, target_frames - num_frames), value=0.0)
    elif num_frames > target_frames:
        frame_energy = frame_energy[:, :target_frames]

    frame_energy = frame_energy.reshape(batch_size, n_max, stack)
    valid_frames = valid_frames.reshape(batch_size, n_max, stack)
    energy_sum = (frame_energy * valid_frames.to(torch.float32)).sum(dim=-1)
    frame_counts = valid_frames.sum(dim=-1).clamp(min=1).to(torch.float32)
    return mask_padding(energy_sum / frame_counts, token_lengths_long)


def spans_from_group_counts(counts: torch.Tensor, out_lengths: torch.Tensor) -> list[list[tuple[int, int]]]:
    """Build half-open (start_idx, end_idx) spans from contiguous group counts [B, M_max]."""
    counts_cpu = counts.to(dtype=torch.long).cpu().tolist()
    m_cpu = out_lengths.to(dtype=torch.long).cpu().tolist()
    all_spans = []
    for row_counts, m_i in zip(counts_cpu, m_cpu):
        spans = []
        cursor = 0
        for m in range(m_i):
            c = row_counts[m]
            spans.append((cursor, cursor + c))
            cursor += c
        all_spans.append(spans)
    return all_spans


def pool_contiguous_groups(
    h: torch.Tensor,
    group_ids: torch.Tensor,
    out_lengths: torch.Tensor,
    return_counts: bool = False,
):
    """
    Vectorized scatter_add_ mean-pooling of contiguous groups.
    `group_ids` has values in [0, out_lengths[i] - 1] for valid tokens and -1 for padding.
    Returns zero-padded [B, M_max, D] in `h.dtype` (and optionally group counts [B, M_max]).
    """
    batch_size, _, hidden = h.shape
    device = h.device
    out_lengths_long = out_lengths.to(device=device, dtype=torch.long)
    if batch_size == 0:
        empty = h.new_zeros((0, 0, hidden))
        return (empty, h.new_zeros((0, 0), dtype=torch.long)) if return_counts else empty

    m_max = int(out_lengths_long.max().item())
    valid = group_ids >= 0
    index = group_ids.masked_fill(~valid, m_max).to(dtype=torch.long)
    h_clean = torch.where(valid.unsqueeze(-1), h.float(), torch.zeros((), device=device, dtype=torch.float32))

    sums = torch.zeros(batch_size, m_max + 1, hidden, device=device, dtype=torch.float32)
    sums.scatter_add_(1, index.unsqueeze(-1).expand(-1, -1, hidden), h_clean)

    counts = torch.zeros(batch_size, m_max + 1, device=device, dtype=torch.float32)
    counts.scatter_add_(1, index, valid.to(torch.float32))

    pooled = sums[:, :m_max] / counts[:, :m_max].unsqueeze(-1).clamp(min=1.0)
    pooled = mask_padding(pooled, out_lengths_long).to(dtype=h.dtype)
    if return_counts:
        return pooled, counts[:, :m_max].to(dtype=torch.long)
    return pooled


def integrate_and_fire(
    h: torch.Tensor,
    weights: torch.Tensor,
    lengths: torch.Tensor,
    out_lengths: torch.Tensor | None,
    eps: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor, list[list[tuple[int, int]]]]:
    """
    Differentiable, vectorized, batch-invariant Integrate-and-Fire engine shared by InfoIF and CIF.

    Distributes each input token's weight mass across integer output bins [m, m + 1) using exact
    piecewise interval overlap:
        overlap(t, m) = clamp(min(C_t, m + 1) - max(C_{t-1}, m), min=0.0)
    where C_t = sum_{u <= t} weights_u.

    If `out_lengths` is None (CIF natural mode), M_i = max(1, floor(sum_{t < N_i} weights_{i,t})).
    """
    batch_size, n_max, hidden = h.shape
    device = h.device
    lengths_long = lengths.to(device=device, dtype=torch.long)
    if batch_size == 0:
        return h.new_zeros((0, 0, hidden)), lengths_long.clone(), []

    pos = torch.arange(n_max, device=device).unsqueeze(0)  # [1, N_max]
    valid = pos < lengths_long.unsqueeze(1)                # [B, N_max]

    zero_f = torch.zeros((), device=device, dtype=torch.float32)
    w = torch.where(valid, weights.float().clamp(min=0.0), zero_f)
    h_clean = torch.where(valid.unsqueeze(-1), h.float(), zero_f)

    if out_lengths is None:
        total_w = w.sum(dim=1)
        m_out = torch.floor(total_w).to(dtype=torch.long).clamp(min=1)
    else:
        m_out = out_lengths.to(device=device, dtype=torch.long)

    m_max = int(m_out.max().item())
    c_end = torch.cumsum(w, dim=1)  # [B, N_max]
    c_start = F.pad(c_end[:, :-1], (1, 0), value=0.0)

    bin_start = torch.arange(m_max, device=device, dtype=torch.float32).view(1, 1, m_max)
    bin_end = bin_start + 1.0

    left = torch.maximum(c_start.unsqueeze(-1), bin_start)
    right = torch.minimum(c_end.unsqueeze(-1), bin_end)
    overlap = (right - left).clamp(min=0.0)  # [B, N_max, M_max]

    bin_valid = torch.arange(m_max, device=device).unsqueeze(0) < m_out.unsqueeze(1)  # [B, M_max]
    overlap = overlap * valid.unsqueeze(-1).to(torch.float32) * bin_valid.unsqueeze(1).to(torch.float32)

    mass = overlap.sum(dim=1, keepdim=True).clamp(min=eps)  # [B, 1, M_max]
    norm_overlap = overlap / mass
    z = torch.bmm(norm_overlap.transpose(1, 2), h_clean)    # [B, M_max, D]
    z = mask_padding(z, m_out).to(dtype=h.dtype)

    with torch.no_grad():
        active = overlap > 1e-9  # [B, N_max, M_max]
        has_any = active.any(dim=1)  # [B, M_max]
        t_idx = torch.arange(n_max, device=device).view(1, n_max, 1)
        starts = torch.where(active, t_idx, torch.full_like(t_idx, n_max)).min(dim=1).values
        ends = torch.where(active, t_idx + 1, torch.zeros_like(t_idx)).max(dim=1).values

        starts_cpu = starts.cpu().tolist()
        ends_cpu = ends.cpu().tolist()
        has_any_cpu = has_any.cpu().tolist()
        m_cpu = m_out.cpu().tolist()
        n_cpu = lengths_long.cpu().tolist()

        group_spans = []
        for i in range(batch_size):
            spans_i = []
            for m in range(m_cpu[i]):
                if has_any_cpu[i][m]:
                    spans_i.append((starts_cpu[i][m], ends_cpu[i][m]))
                else:
                    spans_i.append((0, n_cpu[i]))
            group_spans.append(spans_i)

    return z, m_out, group_spans


def make_identity_output(
    h: torch.Tensor,
    lengths: torch.Tensor,
    start_time: float,
    aux_loss: torch.Tensor | None = None,
    extra_stats: dict | None = None,
) -> CompressOutput:
    """Exact identity CompressOutput for R >= 1.0 or NoMergeCompressor."""
    lengths_long = lengths.to(device=h.device, dtype=torch.long).clone()
    z = mask_padding(h, lengths_long)
    n_cpu = lengths_long.cpu().tolist()
    group_spans = [[(t, t + 1) for t in range(n)] for n in n_cpu]
    max_span = 1 if any(n > 0 for n in n_cpu) else 0
    if aux_loss is None:
        aux_loss = h.new_zeros((), dtype=torch.float32)
    stats = {
        "realized_R": 1.0,
        "max_span": max_span,
        "merge_ms": (time.perf_counter() - start_time) * 1000.0,
    }
    if extra_stats:
        stats.update(extra_stats)
    return CompressOutput(
        z=z,
        out_lengths=lengths_long,
        group_spans=group_spans,
        aux_loss=aux_loss,
        stats=stats,
    )


def compute_stats(
    lengths: torch.Tensor,
    out_lengths: torch.Tensor,
    group_spans: list,
    start_time: float,
    extra_stats: dict | None = None,
) -> dict:
    total_in = max(1, int(lengths.sum().item()))
    total_out = int(out_lengths.sum().item())
    max_span = max((end - start for spans in group_spans for start, end in spans), default=0)
    stats = {
        "realized_R": float(total_out / total_in),
        "max_span": int(max_span),
        "merge_ms": (time.perf_counter() - start_time) * 1000.0,
    }
    if extra_stats:
        stats.update(extra_stats)
    return stats


class BaseCompressor(nn.Module):
    """Shared interface for all audio token compressors (Level 0, 1, 2)."""

    name = "base"

    def forward(
        self,
        h: torch.Tensor,         # [B, N_max, D] projector output at k = 0
        lengths: torch.Tensor,   # [B] LongTensor, true lengths N_i
        retention: float,        # R in (0, 1]
        aux_features: dict,      # {"mel": [B, T, 80], "energy": [B, N_max], "utt_ids": list[str]}
    ) -> CompressOutput:
        raise NotImplementedError
