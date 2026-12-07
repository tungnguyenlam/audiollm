"""Level 0 & Level 1 heuristic compressors: none, uniform_mean, random_adjacent, silence_first, affinity_cos/l2."""
import hashlib
import time

import torch
import torch.nn.functional as F

from audiollm.compressors.base import (
    BaseCompressor,
    CompressOutput,
    compute_stats,
    compute_token_energy,
    exact_budget,
    make_identity_output,
    mask_padding,
    pool_contiguous_groups,
    spans_from_group_counts,
)


def hash32(x: torch.Tensor) -> torch.Tensor:
    """Vectorised 32-bit integer mixer (lowbias32-style) on int64 tensors; all products stay below 2^59."""
    m = 0xFFFFFFFF
    x = x & m
    x = ((x >> 16) ^ x) * 0x45D9F3B & m
    x = ((x >> 16) ^ x) * 0x45D9F3B & m
    return (x >> 16) ^ x


def utterance_seeds(utt_ids, lengths: torch.Tensor, seed: int) -> torch.Tensor:
    """One 32-bit seed per row from (seed, utt_id); falls back to the length when ids are missing.
    The only per-row Python is hashing the id strings (unavoidable for str inputs)."""
    n_cpu = lengths.cpu().tolist()
    seeds = []
    for i, n_i in enumerate(n_cpu):
        uid = utt_ids[i] if (utt_ids is not None and i < len(utt_ids) and utt_ids[i] is not None) else f"len={n_i}"
        digest = hashlib.blake2b(f"{int(seed)}:{uid}".encode("utf-8"), digest_size=4).digest()
        seeds.append(int.from_bytes(digest, "little"))
    return torch.tensor(seeds, dtype=torch.long)


class NoMergeCompressor(BaseCompressor):
    """Exact identity compressor (R = 1.0 baseline)."""

    name = "none"

    def forward(
        self,
        h: torch.Tensor,
        lengths: torch.Tensor,
        retention: float,
        aux_features: dict,
    ) -> CompressOutput:
        t0 = time.perf_counter()
        return make_identity_output(h, lengths, t0)


class UniformMeanCompressor(BaseCompressor):
    """Exact-budget uniform contiguous mean-pooling."""

    name = "uniform_mean"

    def forward(
        self,
        h: torch.Tensor,
        lengths: torch.Tensor,
        retention: float,
        aux_features: dict,
    ) -> CompressOutput:
        t0 = time.perf_counter()
        lengths_long = lengths.to(device=h.device, dtype=torch.long)
        if retention >= 1.0 or h.shape[1] <= 1:
            return make_identity_output(h, lengths_long, t0)

        out_lengths = exact_budget(lengths_long, retention)
        pos = torch.arange(h.shape[1], device=h.device).unsqueeze(0)
        valid = pos < lengths_long.unsqueeze(1)
        group_ids = (pos * out_lengths.unsqueeze(1)) // lengths_long.clamp(min=1).unsqueeze(1)
        group_ids = group_ids.masked_fill(~valid, -1)

        z, counts = pool_contiguous_groups(h, group_ids, out_lengths, return_counts=True)
        group_spans = spans_from_group_counts(counts, out_lengths)
        return CompressOutput(
            z=z,
            out_lengths=out_lengths,
            group_spans=group_spans,
            aux_loss=h.new_zeros((), dtype=torch.float32),
            stats=compute_stats(lengths_long, out_lengths, group_spans, t0),
        )


class RandomAdjacentCompressor(BaseCompressor):
    """
    Exact-budget random adjacent merging, deterministic per (utt_id, seed) and strictly batch-invariant.
    """

    name = "random_adjacent"

    def __init__(self, seed: int = 0):
        super().__init__()
        self.seed = int(seed)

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
        utt_ids = (aux_features or {}).get("utt_ids")
        row_seeds = utterance_seeds(utt_ids, lengths_long, self.seed).to(device=h.device)  # [B] int64 < 2^32
        pos = torch.arange(n_max - 1, device=h.device, dtype=torch.long).unsqueeze(0)
        pair_ok = pos < (lengths_long.unsqueeze(1) - 1)
        scores = hash32(hash32(row_seeds.unsqueeze(1) ^ ((pos * 0x9E3779B1) & 0xFFFFFFFF))).to(torch.float64)
        scores = scores.masked_fill(~pair_ok, float("-inf"))
        order = torch.argsort(scores, dim=1, descending=True, stable=True)
        rank = torch.empty_like(order)
        rank.scatter_(1, order, torch.arange(n_max - 1, device=h.device).unsqueeze(0).expand(batch_size, -1))

        k_merges = (lengths_long - out_lengths).clamp(min=0)
        merged = (rank < k_merges.unsqueeze(1)) & pair_ok

        starts = torch.cat([torch.ones(batch_size, 1, dtype=torch.bool, device=h.device), ~merged], dim=1)
        valid = torch.arange(n_max, device=h.device).unsqueeze(0) < lengths_long.unsqueeze(1)
        group_ids = (starts.to(dtype=torch.long).cumsum(dim=1) - 1).masked_fill(~valid, -1)

        z, counts = pool_contiguous_groups(h, group_ids, out_lengths, return_counts=True)
        group_spans = spans_from_group_counts(counts, out_lengths)
        return CompressOutput(
            z=z,
            out_lengths=out_lengths,
            group_spans=group_spans,
            aux_loss=h.new_zeros((), dtype=torch.float32),
            stats=compute_stats(lengths_long, out_lengths, group_spans, t0),
        )


class SilenceFirstCompressor(BaseCompressor):
    """
    Step 1: merge lowest-energy adjacent silence pairs (both tokens < theta_sil) up to K_i = N_i - M_i.
    Step 2: if remaining groups N'_i > M_i, uniformly merge intermediate groups to hit exact M_i while
            preserving original-token mean weights across each final span.
    """

    name = "silence_first"

    def __init__(self, theta_sil: float = -1.0, stack: int = 8):
        super().__init__()
        self.theta_sil = float(theta_sil)
        self.stack = int(stack)

    def _get_energy(self, h: torch.Tensor, lengths: torch.Tensor, aux_features: dict) -> torch.Tensor:
        aux = aux_features or {}
        n_max = h.shape[1]
        if aux.get("energy") is not None:
            energy = aux["energy"].to(device=h.device, dtype=torch.float32)
            if energy.shape[1] < n_max:
                energy = F.pad(energy, (0, n_max - energy.shape[1]), value=0.0)
            elif energy.shape[1] > n_max:
                energy = energy[:, :n_max]
            return mask_padding(energy, lengths)
        if aux.get("mel") is not None:
            mel = aux["mel"].to(device=h.device)
            mel_lengths = aux.get("mel_lengths")
            if mel_lengths is not None:
                mel_lengths = mel_lengths.to(device=h.device)
            energy = compute_token_energy(mel, lengths, self.stack, mel_lengths=mel_lengths)
            if energy.shape[1] < n_max:
                energy = F.pad(energy, (0, n_max - energy.shape[1]), value=0.0)
            elif energy.shape[1] > n_max:
                energy = energy[:, :n_max]
            return mask_padding(energy, lengths)
        return mask_padding(h.detach().float().norm(dim=-1), lengths)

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
        k_need = (lengths_long - out_lengths).clamp(min=0)

        with torch.no_grad():
            pos = torch.arange(n_max, device=h.device).unsqueeze(0)
            valid = pos < lengths_long.unsqueeze(1)
            energy = self._get_energy(h, lengths_long, aux_features)

            is_sil = (energy < self.theta_sil) & valid
            pair_valid = pos[:, :-1] < (lengths_long.unsqueeze(1) - 1)
            sil_pair = is_sil[:, :-1] & is_sil[:, 1:] & pair_valid

            pair_score = -(energy[:, :-1] + energy[:, 1:])
            pair_score = pair_score.masked_fill(~sil_pair, float("-inf"))

            order = torch.argsort(pair_score, dim=1, descending=True, stable=True)
            rank = torch.empty_like(order)
            rank.scatter_(1, order, torch.arange(n_max - 1, device=h.device).unsqueeze(0).expand(batch_size, -1))

            sil_count = sil_pair.sum(dim=1)
            k1 = torch.minimum(k_need, sil_count)
            merged_sil = (rank < k1.unsqueeze(1)) & sil_pair

            starts = torch.cat([torch.ones(batch_size, 1, dtype=torch.bool, device=h.device), ~merged_sil], dim=1)
            inter_ids = (starts.to(dtype=torch.long).cumsum(dim=1) - 1).masked_fill(~valid, -1)
            n_prime = lengths_long - k1  # intermediate group count >= out_lengths

            # Map intermediate groups 0..N'_i-1 uniformly onto 0..M_i-1
            group_ids = (inter_ids.clamp(min=0) * out_lengths.unsqueeze(1)) // n_prime.clamp(min=1).unsqueeze(1)
            group_ids = group_ids.masked_fill(~valid, -1)

        z, counts = pool_contiguous_groups(h, group_ids, out_lengths, return_counts=True)
        group_spans = spans_from_group_counts(counts, out_lengths)
        sil_merge_frac = float(k1.sum().item() / max(1, int(k_need.sum().item())))
        return CompressOutput(
            z=z,
            out_lengths=out_lengths,
            group_spans=group_spans,
            aux_loss=h.new_zeros((), dtype=torch.float32),
            stats=compute_stats(lengths_long, out_lengths, group_spans, t0, {"sil_merge_frac": sil_merge_frac}),
        )


class AffinityCompressor(BaseCompressor):
    """
    Exact-budget adjacent affinity merging (cosine similarity or negative L2 distance) with
    maximum span cap L_max (smoothly relaxed only if mathematically infeasible for exact budget M_i).
    """

    def __init__(self, metric: str = "cos", max_span: int = 8):
        super().__init__()
        if metric not in ("cos", "l2"):
            raise ValueError(f"unknown affinity metric {metric!r} (expected 'cos' or 'l2')")
        self.metric = metric
        self.name = f"affinity_{metric}"
        self.max_span = int(max_span)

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
        k_need = (lengths_long - out_lengths).clamp(min=0)

        with torch.no_grad():
            h_f = mask_padding(h.detach().float(), lengths_long)
            pair_valid = torch.arange(n_max - 1, device=h.device).unsqueeze(0) < (lengths_long.unsqueeze(1) - 1)
            if self.metric == "cos":
                unit = F.normalize(h_f, dim=-1, eps=1e-8)
                sim = (unit[:, :-1] * unit[:, 1:]).sum(dim=-1)
            else:
                sim = -torch.linalg.vector_norm(h_f[:, 1:] - h_f[:, :-1], dim=-1)
            sim = sim.masked_fill(~pair_valid, float("-inf"))

            order = torch.argsort(sim, dim=1, descending=True, stable=True)
            order_cpu = order.cpu().tolist()
            n_cpu = lengths_long.cpu().tolist()
            k_cpu = k_need.cpu().tolist()
            max_span = self.max_span

            group_ids_rows = []
            for i in range(batch_size):
                n_i = n_cpu[i]
                k_i = k_cpu[i]
                if k_i == 0 or n_i <= 1:
                    row = list(range(n_i)) + [-1] * (n_max - n_i)
                    group_ids_rows.append(row)
                    continue

                parent = list(range(n_i))
                size = [1] * n_i
                merged_edges = [False] * (n_i - 1)
                skipped = []
                merges = 0
                limit = max_span if max_span > 0 else n_i

                for p in order_cpu[i]:
                    if p >= n_i - 1:
                        continue
                    # Path-compressed Union-Find roots
                    ra = p
                    while parent[ra] != ra:
                        parent[ra] = parent[parent[ra]]
                        ra = parent[ra]
                    rb = p + 1
                    while parent[rb] != rb:
                        parent[rb] = parent[parent[rb]]
                        rb = parent[rb]
                    if ra == rb:
                        continue
                    if size[ra] + size[rb] <= limit:
                        parent[rb] = ra
                        size[ra] += size[rb]
                        merged_edges[p] = True
                        merges += 1
                        if merges == k_i:
                            break
                    else:
                        skipped.append(p)

                if merges < k_i:
                    for p in skipped:
                        ra = p
                        while parent[ra] != ra:
                            parent[ra] = parent[parent[ra]]
                            ra = parent[ra]
                        rb = p + 1
                        while parent[rb] != rb:
                            parent[rb] = parent[parent[rb]]
                            rb = parent[rb]
                        if ra == rb:
                            continue
                        parent[rb] = ra
                        size[ra] += size[rb]
                        merged_edges[p] = True
                        merges += 1
                        if merges == k_i:
                            break

                gid = 0
                row = [0] * n_i + [-1] * (n_max - n_i)
                for t in range(1, n_i):
                    if not merged_edges[t - 1]:
                        gid += 1
                    row[t] = gid
                group_ids_rows.append(row)

            group_ids = torch.tensor(group_ids_rows, device=h.device, dtype=torch.long)

        z, counts = pool_contiguous_groups(h, group_ids, out_lengths, return_counts=True)
        group_spans = spans_from_group_counts(counts, out_lengths)
        return CompressOutput(
            z=z,
            out_lengths=out_lengths,
            group_spans=group_spans,
            aux_loss=h.new_zeros((), dtype=torch.float32),
            stats=compute_stats(lengths_long, out_lengths, group_spans, t0),
        )
