"""Mandatory and extended unit tests for audiollm.compressors (Phase 2 Experiment Contract)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from audiollm import config as C
from audiollm.compressors import (
    COMPRESSORS,
    CIFCompressor,
    CausalMelPredictor,
    build_compressor,
    compute_token_energy,
    exact_budget,
)
from audiollm.trainer import build_lr_scheduler, build_optimizer
import train as train_lib

ALL_COMPRESSOR_NAMES = (
    "none",
    "uniform_mean",
    "random_adjacent",
    "silence_first",
    "affinity_cos",
    "affinity_l2",
    "info_if",
    "cif",
)


def _make_batch(
    lengths_list,
    hidden_size=64,
    stack=8,
    mel_dim=80,
    seed=42,
    pad_garbage=False,
    dtype=torch.float32,
):
    """Create synthetic (h, lengths, aux_features) with optional extreme garbage in padded slots."""
    g = torch.Generator().manual_seed(seed)
    batch_size = len(lengths_list)
    lengths = torch.tensor(lengths_list, dtype=torch.long)
    n_max = int(lengths.max().item())
    # Exact frame lengths corresponding to token lengths (including non-multiple-of-stack tails)
    mel_lengths_list = [max(1, n * stack - (i % stack)) for i, n in enumerate(lengths_list)]
    mel_lengths = torch.tensor(mel_lengths_list, dtype=torch.long)
    t_max = int(mel_lengths.max().item())

    h = torch.randn((batch_size, n_max, hidden_size), generator=g, dtype=dtype)
    mel = torch.randn((batch_size, t_max, mel_dim), generator=g, dtype=torch.float32)
    energy = compute_token_energy(mel, lengths, stack=stack, mel_lengths=mel_lengths)
    utt_ids = [f"utt_{i:03d}" for i in range(batch_size)]

    for i, (n_i, t_i) in enumerate(zip(lengths_list, mel_lengths_list)):
        if pad_garbage:
            if n_i < n_max:
                h[i, n_i:] = 777.0 if i % 2 == 0 else -555.0
                energy[i, n_i:] = -999.0 if i % 2 == 0 else 999.0
            if t_i < t_max:
                mel[i, t_i:] = 123.0
        else:
            if n_i < n_max:
                h[i, n_i:] = 0.0
                energy[i, n_i:] = 0.0
            if t_i < t_max:
                mel[i, t_i:] = 0.0

    aux = {
        "mel": mel,
        "mel_lengths": mel_lengths,
        "energy": energy,
        "utt_ids": utt_ids,
    }
    return h, lengths, aux


def _build_for_test(name, hidden_size=64, stack=8, retention=0.5, **overrides):
    kwargs = dict(
        seed=7,
        max_span=8,
        theta_sil=-0.2,
        s_floor=0.0,
        predictor_path="",
        cif_hidden=32,
        init_retention=retention,
        lambda_qty=1.0,
        scale_to_budget=True,
        stack=stack,
        mel_dim=80,
    )
    kwargs.update(overrides)
    torch.manual_seed(123)
    comp = build_compressor(name, hidden_size=hidden_size, **kwargs)
    return comp


class CompressorContractTests(unittest.TestCase):
    """Enforces the 4 mandatory Experiment Contract unit tests across every compressor."""

    def test_identity_at_R1(self):
        lengths_list = [7, 13, 1, 24]
        h, lengths, aux = _make_batch(lengths_list, hidden_size=64, stack=8, seed=10, pad_garbage=True)
        for name in ALL_COMPRESSOR_NAMES:
            with self.subTest(compressor=name):
                comp = _build_for_test(name, hidden_size=64, retention=0.5)
                out = comp(h, lengths, retention=1.0, aux_features=aux)
                self.assertTrue(torch.equal(out.out_lengths, lengths))
                self.assertEqual(out.z.shape, h.shape)
                self.assertEqual(out.z.dtype, h.dtype)
                self.assertAlmostEqual(float(out.aux_loss.item()), 0.0, places=7)
                self.assertAlmostEqual(out.stats["realized_R"], 1.0, places=6)
                for i, n_i in enumerate(lengths_list):
                    self.assertTrue(torch.allclose(out.z[i, :n_i], h[i, :n_i], atol=1e-6))
                    if n_i < h.shape[1]:
                        self.assertTrue(torch.equal(out.z[i, n_i:], torch.zeros_like(out.z[i, n_i:])))
                    self.assertEqual(out.group_spans[i], [(t, t + 1) for t in range(n_i)])

    def test_exact_budget(self):
        lengths_list = [1, 2, 3, 7, 10, 17, 33, 64]
        h, lengths, aux = _make_batch(lengths_list, hidden_size=64, stack=8, seed=20, pad_garbage=True)

        # Verify exact_budget matches Python int(R * N_i) on tricky values
        for r in (1.0, 0.75, 0.50, 0.35, 0.25, 0.1):
            expected = torch.tensor([n if r >= 1.0 else max(1, int(r * n)) for n in lengths_list], dtype=torch.long)
            self.assertTrue(torch.equal(exact_budget(lengths, r), expected))

        for name in ALL_COMPRESSOR_NAMES:
            for r in (0.75, 0.50, 0.35, 0.25):
                with self.subTest(compressor=name, R=r):
                    comp = _build_for_test(name, hidden_size=64, retention=r)
                    out = comp(h, lengths, retention=r, aux_features=aux)
                    expected = (
                        lengths
                        if name == "none"
                        else torch.tensor([max(1, int(r * n)) for n in lengths_list], dtype=torch.long)
                    )
                    self.assertTrue(
                        torch.equal(out.out_lengths, expected),
                        f"{name} @ R={r}: got {out.out_lengths.tolist()} != {expected.tolist()}",
                    )
                    m_max = int(expected.max().item())
                    self.assertEqual(out.z.shape, (len(lengths_list), m_max, 64))
                    self.assertEqual(len(out.group_spans), len(lengths_list))
                    for i, (n_i, m_i) in enumerate(zip(lengths_list, expected.tolist())):
                        if m_i < m_max:
                            self.assertTrue(torch.equal(out.z[i, m_i:], torch.zeros_like(out.z[i, m_i:])))
                        self.assertEqual(len(out.group_spans[i]), m_i)
                        for start, end in out.group_spans[i]:
                            self.assertGreaterEqual(start, 0)
                            self.assertLess(start, end)
                            self.assertLessEqual(end, n_i)

        # Affinity span cap: strictly obeyed when feasible, smoothly relaxed when infeasible
        for name in ("affinity_cos", "affinity_l2"):
            comp_feasible = _build_for_test(name, hidden_size=64, max_span=4)
            out_f = comp_feasible(h, lengths, retention=0.50, aux_features=aux)
            self.assertLessEqual(out_f.stats["max_span"], 4)

            comp_infeasible = _build_for_test(name, hidden_size=64, max_span=2)
            out_inf = comp_infeasible(h, lengths, retention=0.25, aux_features=aux)
            expected_25 = torch.tensor([max(1, int(0.25 * n)) for n in lengths_list], dtype=torch.long)
            self.assertTrue(torch.equal(out_inf.out_lengths, expected_25))

    def test_batch_invariance(self):
        lengths_list = [11, 29, 7, 19]
        h, lengths, aux = _make_batch(lengths_list, hidden_size=64, stack=8, seed=30, pad_garbage=True)
        perm = [2, 0, 3, 1]
        h_perm = h[perm]
        lengths_perm = lengths[perm]
        aux_perm = {
            "mel": aux["mel"][perm],
            "mel_lengths": aux["mel_lengths"][perm],
            "energy": aux["energy"][perm],
            "utt_ids": [aux["utt_ids"][p] for p in perm],
        }

        for name in ALL_COMPRESSOR_NAMES:
            for r in (0.50, 0.25):
                with self.subTest(compressor=name, R=r):
                    comp = _build_for_test(name, hidden_size=64, retention=r)
                    comp.eval()
                    out_batch = comp(h, lengths, retention=r, aux_features=aux)
                    out_perm = comp(h_perm, lengths_perm, retention=r, aux_features=aux_perm)

                    # Compare each sample in batch vs single-utterance call (no extra padding) and permuted batch
                    for i, n_i in enumerate(lengths_list):
                        t_i = int(aux["mel_lengths"][i].item())
                        h_single = h[i : i + 1, :n_i].clone()
                        len_single = lengths[i : i + 1].clone()
                        aux_single = {
                            "mel": aux["mel"][i : i + 1, :t_i].clone(),
                            "mel_lengths": aux["mel_lengths"][i : i + 1].clone(),
                            "energy": aux["energy"][i : i + 1, :n_i].clone(),
                            "utt_ids": [aux["utt_ids"][i]],
                        }
                        out_single = comp(h_single, len_single, retention=r, aux_features=aux_single)

                        m_i = int(out_batch.out_lengths[i].item())
                        self.assertEqual(m_i, int(out_single.out_lengths[0].item()))
                        self.assertEqual(out_batch.group_spans[i], out_single.group_spans[0])
                        self.assertTrue(
                            torch.allclose(out_batch.z[i, :m_i], out_single.z[0, :m_i], atol=1e-5, rtol=1e-5),
                            f"{name} batch vs single max diff = "
                            f"{(out_batch.z[i, :m_i] - out_single.z[0, :m_i]).abs().max().item():.2e}",
                        )

                        # Check permuted batch position
                        j = perm.index(i)
                        self.assertEqual(m_i, int(out_perm.out_lengths[j].item()))
                        self.assertEqual(out_batch.group_spans[i], out_perm.group_spans[j])
                        self.assertTrue(
                            torch.allclose(out_batch.z[i, :m_i], out_perm.z[j, :m_i], atol=1e-5, rtol=1e-5)
                        )

        # Also verify InfoIF batch invariance when mel_lengths is omitted (zero-padded mel)
        h_z, lengths_z, aux_z = _make_batch(lengths_list, hidden_size=64, stack=8, seed=31, pad_garbage=False)
        aux_no_ml = {"mel": aux_z["mel"], "utt_ids": aux_z["utt_ids"]}
        comp_if = _build_for_test("info_if", hidden_size=64, retention=0.5)
        out_b = comp_if(h_z, lengths_z, retention=0.5, aux_features=aux_no_ml)
        for i, n_i in enumerate(lengths_list):
            t_i = int(aux_z["mel_lengths"][i].item())
            out_s = comp_if(
                h_z[i : i + 1, :n_i],
                lengths_z[i : i + 1],
                retention=0.5,
                aux_features={"mel": aux_z["mel"][i : i + 1, :t_i], "utt_ids": [aux_z["utt_ids"][i]]},
            )
            m_i = int(out_b.out_lengths[i].item())
            self.assertTrue(torch.allclose(out_b.z[i, :m_i], out_s.z[0, :m_i], atol=1e-5))

    def test_grad_and_determinism(self):
        lengths_list = [12, 20, 9]
        h_base, lengths, aux = _make_batch(lengths_list, hidden_size=64, stack=8, seed=40, pad_garbage=True)
        g = torch.Generator().manual_seed(99)

        for name in ALL_COMPRESSOR_NAMES:
            with self.subTest(compressor=name):
                comp = _build_for_test(name, hidden_size=64, retention=0.5)

                # Determinism: two forward calls produce bit-identical outputs
                out1 = comp(h_base.clone(), lengths, retention=0.5, aux_features=aux)
                out2 = comp(h_base.clone(), lengths, retention=0.5, aux_features=aux)
                self.assertTrue(torch.equal(out1.z, out2.z))
                self.assertTrue(torch.equal(out1.out_lengths, out2.out_lengths))
                self.assertEqual(out1.group_spans, out2.group_spans)
                self.assertTrue(torch.equal(out1.aux_loss, out2.aux_loss))

                # Gradient flow to h (valid positions non-zero, padded positions zero) and trainable params
                comp.zero_grad(set_to_none=True)
                h_grad = h_base.clone().detach().requires_grad_(True)
                out = comp(h_grad, lengths, retention=0.5, aux_features=aux)
                weights = torch.randn(out.z.shape, generator=g, dtype=out.z.dtype)
                loss = (out.z * weights).sum() + out.aux_loss
                loss.backward()

                self.assertIsNotNone(h_grad.grad)
                self.assertTrue(torch.isfinite(h_grad.grad).all())
                for i, n_i in enumerate(lengths_list):
                    self.assertGreater(h_grad.grad[i, :n_i].abs().sum().item(), 0.0)
                    if n_i < h_grad.shape[1]:
                        self.assertEqual(h_grad.grad[i, n_i:].abs().sum().item(), 0.0)

                if name == "cif":
                    params = list(comp.parameters())
                    self.assertGreater(len(params), 0)
                    for p in params:
                        self.assertTrue(p.requires_grad)
                        self.assertIsNotNone(p.grad)
                        self.assertTrue(torch.isfinite(p.grad).all())
                        self.assertGreater(p.grad.abs().sum().item(), 0.0)
                elif name == "info_if":
                    for p in comp.predictor.parameters():
                        self.assertFalse(p.requires_grad)
                        self.assertIsNone(p.grad)


class CompressorExtendedTests(unittest.TestCase):
    """Checks CIF warm-start/natural mode, CausalMelPredictor causality, SilenceFirst priority, and wiring."""

    def test_cif_warm_start_params_and_natural_mode(self):
        # Parameter count check at model hidden_size=1024, cif_hidden=128 (target 0.1M - 0.5M)
        cif_1024 = CIFCompressor(hidden_size=1024, cif_hidden=128, init_retention=0.5)
        n_params = sum(p.numel() for p in cif_1024.parameters())
        self.assertGreaterEqual(n_params, 100_000)
        self.assertLessEqual(n_params, 500_000)

        # Warm-start anti-collapse: alpha_t ≈ R at step 0
        h, lengths, aux = _make_batch([16, 24, 12], hidden_size=128, stack=8, seed=50, pad_garbage=True)
        for r in (0.25, 0.50, 0.75):
            cif = CIFCompressor(hidden_size=128, cif_hidden=64, init_retention=r, scale_to_budget=True)
            alpha = cif.predict_alpha(h, lengths)
            for i, n_i in enumerate(lengths.tolist()):
                mean_a = float(alpha[i, :n_i].mean().item())
                self.assertAlmostEqual(mean_a, r, delta=0.02)
                if n_i < h.shape[1]:
                    self.assertEqual(alpha[i, n_i:].abs().sum().item(), 0.0)

            out_scaled = cif(h, lengths, retention=r, aux_features=aux)
            self.assertTrue(torch.equal(out_scaled.out_lengths, exact_budget(lengths, r)))
            self.assertIn("extra_params", out_scaled.stats)
            self.assertIn("empty_rate", out_scaled.stats)
            self.assertIn("raw_mean_alpha", out_scaled.stats)

        # Natural mode (scale_to_budget=False): floor-firing + gradients
        cif_nat = CIFCompressor(hidden_size=128, cif_hidden=64, init_retention=0.5, scale_to_budget=False)
        h_nat = h.clone().detach().requires_grad_(True)
        out_nat = cif_nat(h_nat, lengths, retention=0.5, aux_features=aux)
        alpha_nat = cif_nat.predict_alpha(h_nat.detach(), lengths)
        expected_nat = torch.floor(alpha_nat.sum(dim=1)).to(torch.long).clamp(min=1)
        self.assertTrue(torch.equal(out_nat.out_lengths, expected_nat))
        loss = (out_nat.z * torch.randn_like(out_nat.z)).sum() + out_nat.aux_loss
        loss.backward()
        self.assertGreater(h_nat.grad.abs().sum().item(), 0.0)
        for p in cif_nat.parameters():
            self.assertIsNotNone(p.grad)
            self.assertGreater(p.grad.abs().sum().item(), 0.0)

    def test_causal_mel_predictor_causality_and_batch_invariance(self):
        torch.manual_seed(0)
        pred = CausalMelPredictor(input_dim=80, hidden_size=384, num_layers=2)
        n_params = sum(p.numel() for p in pred.parameters())
        self.assertGreaterEqual(n_params, 1_000_000)
        self.assertLessEqual(n_params, 3_000_000)

        pred.eval()
        g = torch.Generator().manual_seed(77)
        mel = torch.randn((2, 40, 80), generator=g)
        mel_perturbed = mel.clone()
        cutoff = 15
        mel_perturbed[:, cutoff:, :] += 50.0  # change frames >= cutoff

        with torch.no_grad():
            mu1, lv1 = pred(mel)
            mu2, lv2 = pred(mel_perturbed)
            # Predictions for frame u <= cutoff depend strictly on frames < u (< cutoff), so must be identical!
            self.assertEqual((mu1[:, : cutoff + 1] - mu2[:, : cutoff + 1]).abs().max().item(), 0.0)
            self.assertEqual((lv1[:, : cutoff + 1] - lv2[:, : cutoff + 1]).abs().max().item(), 0.0)
            # Predictions for frame > cutoff MUST differ (non-trivial dependence on past)
            self.assertGreater((mu1[:, cutoff + 1 :] - mu2[:, cutoff + 1 :]).abs().max().item(), 0.0)

            nll1 = pred.frame_nll(mel)
            nll2 = pred.frame_nll(mel_perturbed)
            self.assertEqual((nll1[:, :cutoff] - nll2[:, :cutoff]).abs().max().item(), 0.0)

            # Batch invariance with padded frames
            mel_lengths = torch.tensor([23, 40], dtype=torch.long)
            tok_lengths = torch.tensor([3, 5], dtype=torch.long)
            mel_batch = mel.clone()
            mel_batch[0, 23:] = 999.0  # garbage in padded frames
            s_batch = pred.token_surprisal(mel_batch, tok_lengths, stack=8, mel_lengths=mel_lengths)
            s_single = pred.token_surprisal(mel[0:1, :23], tok_lengths[0:1], stack=8, mel_lengths=mel_lengths[0:1])
            self.assertTrue(torch.allclose(s_batch[0, :3], s_single[0, :3], atol=1e-5))
            self.assertEqual(s_batch[0, 3:].abs().sum().item(), 0.0)

    def test_silence_first_prioritizes_silence(self):
        # 16 tokens: first 8 are low-energy silence (< -1.0), last 8 are speech (> 0.0)
        h = torch.randn(1, 16, 32)
        lengths = torch.tensor([16], dtype=torch.long)
        energy = torch.tensor([[-3.0, -2.8, -2.5, -2.2, -2.0, -1.8, -1.5, -1.2, 0.5, 0.8, 1.0, 1.2, 0.9, 0.7, 0.6, 1.1]])
        comp = build_compressor("silence_first", hidden_size=32, theta_sil=-1.0)
        out = comp(h, lengths, retention=0.75, aux_features={"energy": energy})  # M = 12, K = 4 merges
        self.assertEqual(int(out.out_lengths[0].item()), 12)
        # Speech tokens 8..15 must remain completely unmerged
        speech_spans = out.group_spans[0][-8:]
        self.assertEqual(speech_spans, [(t, t + 1) for t in range(8, 16)])

    def test_config_cli_optimizer_and_init_from_integration(self):
        self.assertEqual(set(COMPRESSORS.keys()), set(ALL_COMPRESSOR_NAMES))

        _, cfg = C.parse_args([
            "--compressor", "cif",
            "--compress_retention", "0.5",
            "--compress_max_span", "6",
            "--compress_theta_sil", "-1.2",
            "--compress_s_floor", "0.1",
            "--compress_mel_predictor", "runs/mel_pred.pt",
            "--compress_cif_hidden", "128",
            "--compress_cif_lambda", "0.5",
            "--no-compress_cif_scale",
            "--compress_lr_mult", "2.5",
        ])
        self.assertEqual(cfg["COMPRESSOR"], "cif")
        self.assertEqual(cfg["COMPRESS_RETENTION"], 0.5)
        self.assertEqual(cfg["COMPRESS_MAX_SPAN"], 6)
        self.assertEqual(cfg["COMPRESS_THETA_SIL"], -1.2)
        self.assertEqual(cfg["COMPRESS_S_FLOOR"], 0.1)
        self.assertEqual(cfg["COMPRESS_MEL_PREDICTOR"], "runs/mel_pred.pt")
        self.assertEqual(cfg["COMPRESS_CIF_HIDDEN"], 128)
        self.assertEqual(cfg["COMPRESS_CIF_LAMBDA"], 0.5)
        self.assertFalse(cfg["COMPRESS_CIF_SCALE"])
        self.assertEqual(cfg["COMPRESS_LR_MULT"], 2.5)

        # Optimizer & LR scheduler param groups (with and without compressor / embed params)
        p_lora = [torch.nn.Parameter(torch.zeros(4, 4))]
        p_proj = [torch.nn.Parameter(torch.zeros(4, 4))]
        p_emb = [torch.nn.Parameter(torch.zeros(4, 4))]
        p_comp = [torch.nn.Parameter(torch.zeros(4, 4))]
        noop = lambda *a, **k: None

        with patch.object(C, "OPTIMIZER", "adamw"), \
             patch.object(C, "LR", 1e-4), \
             patch.object(C, "PROJ_LR_MULT", 1.5), \
             patch.object(C, "EMBED_LR_MULT", 0.25), \
             patch.object(C, "COMPRESS_LR_MULT", 2.5), \
             patch.object(C, "WARMUP_STEPS", 1), \
             patch.object(C, "PROJ_ONLY_STEPS", 0):
            # Baseline (no compressor, no embed): 2 groups
            opt2 = build_optimizer(p_lora, p_proj, noop)
            sched2 = build_lr_scheduler(opt2, total_optimizer_steps=10)
            self.assertEqual(len(opt2.param_groups), 2)
            self.assertAlmostEqual(sched2.get_last_lr()[0], 1e-4, places=10)
            self.assertAlmostEqual(sched2.get_last_lr()[1], 1.5e-4, places=10)

            # With compressor only: 3 groups, 3rd gets COMPRESS_LR_MULT (not EMBED_LR_MULT!)
            opt3 = build_optimizer(p_lora, p_proj, noop, compressor_params=p_comp)
            sched3 = build_lr_scheduler(opt3, total_optimizer_steps=10)
            self.assertEqual(len(opt3.param_groups), 3)
            self.assertAlmostEqual(sched3.get_last_lr()[2], 2.5e-4, places=10)

            # With embed + compressor: 4 groups
            opt4 = build_optimizer(p_lora, p_proj, noop, embed_params=p_emb, compressor_params=p_comp)
            sched4 = build_lr_scheduler(opt4, total_optimizer_steps=10)
            self.assertEqual(len(opt4.param_groups), 4)
            self.assertAlmostEqual(sched4.get_last_lr()[2], 0.25e-4, places=10)
            self.assertAlmostEqual(sched4.get_last_lr()[3], 2.5e-4, places=10)

        # resolve_init_from allows switching COMPRESSOR and COMPRESS_RETENTION from a baseline run
        with tempfile.TemporaryDirectory() as tmp:
            init_dir = Path(tmp) / "baseline_run"
            init_dir.mkdir()
            init_cfg = dict(C.DEFAULT_CONFIG, COMPRESSOR="none", COMPRESS_RETENTION=1.0)
            (init_dir / "config.json").write_text(json.dumps(init_cfg))
            new_cfg = dict(C.DEFAULT_CONFIG, INIT_FROM=str(init_dir), COMPRESSOR="cif", COMPRESS_RETENTION=0.5)
            resolved = train_lib.resolve_init_from(new_cfg)
            self.assertEqual(resolved["COMPRESSOR"], "cif")
            self.assertEqual(resolved["COMPRESS_RETENTION"], 0.5)


class TestCompressorRefinements(unittest.TestCase):
    """Token compression (Quý): info-IF water-filling cap and vectorised random-adjacent hashing."""

    def test_info_if_alpha_cap_and_two_output_fanout(self):
        from audiollm.compressors.info_if import water_fill_alpha

        g = torch.Generator().manual_seed(7)
        lengths = torch.tensor([1, 2, 37, 120, 200], dtype=torch.long)
        s = torch.rand((5, 200), generator=g).pow(6) * 50 + 1e-4  # heavy-tailed: uncapped alpha would exceed 1
        for r in (0.93, 0.75, 0.5, 0.25):
            m = exact_budget(lengths, r)
            alpha = water_fill_alpha(s, lengths, m)
            torch.testing.assert_close(alpha.sum(dim=1).double(), m.double(), atol=1e-3, rtol=0)
            self.assertTrue(bool((alpha <= 1.0 + 1e-6).all()))
            for i, n_i in enumerate(lengths.tolist()):
                self.assertTrue(bool((alpha[i, n_i:] == 0).all()))

        h, lengths, aux = _make_batch([5, 17, 64, 64, 3, 1, 2, 40], pad_garbage=True)
        comp = _build_for_test("info_if", hidden_size=64, retention=0.5)
        out = comp(h, lengths, retention=0.5, aux_features=aux)
        for i, spans in enumerate(out.group_spans):
            touches = torch.zeros(int(lengths[i]), dtype=torch.long)
            for start, end in spans:
                touches[start:end] += 1
            self.assertLessEqual(int(touches.max()), 2)
            self.assertGreaterEqual(int(touches.min()), 1)

    @unittest.skipUnless(torch.cuda.is_available(), "GPU-only: MIOpen/cuDNN kernels are where batch variance appears")
    def test_compression_gpu_batch_invariance(self):
        dev = "cuda"
        lengths_list = [37, 120, 5, 1, 2, 250, 64, 90]
        h, lengths, aux = _make_batch(lengths_list, hidden_size=64)
        h, lengths = h.to(dev), lengths.to(dev)
        aux = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in aux.items()}
        for name in ("random_adjacent", "silence_first", "info_if"):
            comp = _build_for_test(name, hidden_size=64).to(dev).eval()
            for r in (0.75, 0.5):
                out_b = comp(h, lengths, retention=r, aux_features=aux)
                for i, n_i in enumerate(lengths_list):
                    t_i = int(aux["mel_lengths"][i])
                    aux_i = {"mel": aux["mel"][i:i + 1, :t_i], "mel_lengths": aux["mel_lengths"][i:i + 1],
                             "energy": aux["energy"][i:i + 1, :n_i], "utt_ids": [aux["utt_ids"][i]]}
                    out_1 = comp(h[i:i + 1, :n_i], lengths[i:i + 1], retention=r, aux_features=aux_i)
                    m_i = int(out_1.out_lengths[0])
                    self.assertLess((out_1.z[0, :m_i] - out_b.z[i, :m_i]).abs().max().item(), 1e-4, (name, r, i))
                    self.assertEqual(out_1.group_spans[0], out_b.group_spans[i], (name, r, i))

    def test_random_adjacent_hash_is_device_free_and_seeded(self):
        h, lengths, aux = _make_batch([30, 30, 12])
        aux_same = dict(aux, utt_ids=["a", "a", "b"])
        out = build_compressor("random_adjacent", 64, seed=0)(h, lengths, 0.5, aux_same)
        # same utt_id and length -> identical grouping; different seed -> different grouping
        self.assertEqual(out.group_spans[0], out.group_spans[1])
        out_s1 = build_compressor("random_adjacent", 64, seed=1)(h, lengths, 0.5, aux_same)
        self.assertNotEqual(out.group_spans[0], out_s1.group_spans[0])

    def test_conv_mel_predictor_causal_and_checkpoint_roundtrip(self):
        from audiollm.compressors import CausalConvMelPredictor, load_mel_predictor_checkpoint

        torch.manual_seed(0)
        pred = CausalConvMelPredictor().eval()
        n_params = sum(p.numel() for p in pred.parameters())
        self.assertGreaterEqual(n_params, 1_000_000)
        self.assertLessEqual(n_params, 3_000_000)

        g = torch.Generator().manual_seed(77)
        mel = torch.randn((2, 300, 80), generator=g)
        cutoff = 150
        mel_perturbed = mel.clone()
        mel_perturbed[:, cutoff:, :] += 50.0
        with torch.no_grad():
            mu1, lv1 = pred(mel)
            mu2, lv2 = pred(mel_perturbed)
        # frame u depends only on frames < u: predictions up to and including `cutoff` are unchanged
        self.assertEqual((mu1[:, : cutoff + 1] - mu2[:, : cutoff + 1]).abs().max().item(), 0.0)
        self.assertEqual((lv1[:, : cutoff + 1] - lv2[:, : cutoff + 1]).abs().max().item(), 0.0)
        self.assertGreater((mu1[:, cutoff + 1:] - mu2[:, cutoff + 1:]).abs().max().item(), 0.0)
        # a single-frame change only reaches the next `receptive_field` predictions (finite context, no recurrence)
        mel_one = mel.clone()
        mel_one[:, cutoff, :] += 50.0
        with torch.no_grad():
            mu3, _ = pred(mel_one)
        far = cutoff + pred.receptive_field + 1
        self.assertGreater((mu3[:, cutoff + 1:far] - mu1[:, cutoff + 1:far]).abs().max().item(), 0.0)
        torch.testing.assert_close(mu3[:, far:], mu1[:, far:], rtol=0, atol=1e-5)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "conv.pt"
            torch.save({"state_dict": pred.state_dict(), "arch": pred.arch_dict(), "val_nll": 0.0}, path)
            loaded = load_mel_predictor_checkpoint(str(path)).eval()
            self.assertIsInstance(loaded, CausalConvMelPredictor)
            with torch.no_grad():
                torch.testing.assert_close(loaded(mel)[0], mu1, rtol=0, atol=0)
            # legacy GRU checkpoints (arch without "type") still load as the GRU
            gru = CausalMelPredictor(input_dim=80, hidden_size=32, num_layers=1)
            legacy = {"input_dim": 80, "hidden_size": 32, "num_layers": 1, "min_log_var": -6.0, "max_log_var": 6.0}
            torch.save({"state_dict": gru.state_dict(), "arch": legacy}, Path(tmp) / "gru.pt")
            self.assertIsInstance(load_mel_predictor_checkpoint(str(Path(tmp) / "gru.pt")), CausalMelPredictor)

    def test_info_if_with_conv_predictor_budget_and_batch_invariance(self):
        from audiollm.compressors import CausalConvMelPredictor
        from audiollm.compressors.info_if import InfoIFCompressor

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        lengths_list = [37, 120, 5, 1, 2, 250, 64, 90]
        for dev in devices:
            torch.manual_seed(3)
            comp = InfoIFCompressor(predictor=CausalConvMelPredictor(), s_floor=0.0, stack=8).to(dev).eval()
            h, lengths, aux = _make_batch(lengths_list, hidden_size=64, pad_garbage=True)
            h, lengths = h.to(dev), lengths.to(dev)
            aux = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in aux.items()}
            for r in (0.75, 0.5):
                out_b = comp(h, lengths, retention=r, aux_features=aux)
                torch.testing.assert_close(out_b.out_lengths.cpu(), exact_budget(lengths.cpu(), r))
                for i, n_i in enumerate(lengths_list):
                    t_i = int(aux["mel_lengths"][i])
                    aux_i = {"mel": aux["mel"][i:i + 1, :t_i], "mel_lengths": aux["mel_lengths"][i:i + 1],
                             "energy": aux["energy"][i:i + 1, :n_i], "utt_ids": [aux["utt_ids"][i]]}
                    out_1 = comp(h[i:i + 1, :n_i], lengths[i:i + 1], retention=r, aux_features=aux_i)
                    m_i = int(out_1.out_lengths[0])
                    self.assertLess((out_1.z[0, :m_i] - out_b.z[i, :m_i]).abs().max().item(), 1e-4, (dev, r, i))
                    self.assertEqual(out_1.group_spans[0], out_b.group_spans[i], (dev, r, i))


    def test_info_if_predictor_dtype_option(self):
        from audiollm.compressors import CausalConvMelPredictor
        from audiollm.compressors.info_if import InfoIFCompressor

        self.assertEqual(next(InfoIFCompressor(predictor=CausalConvMelPredictor()).predictor.parameters()).dtype,
                         torch.float64)  # default stays exact
        comp = InfoIFCompressor(predictor=CausalConvMelPredictor(), predictor_dtype="float32").eval()
        self.assertEqual(next(comp.predictor.parameters()).dtype, torch.float32)
        comp.predictor.double()  # a stray cast is undone on the next forward
        h, lengths, aux = _make_batch([37, 120, 5, 1], hidden_size=64, pad_garbage=True)
        for r in (0.75, 0.5):
            out = comp(h, lengths, retention=r, aux_features=aux)
            torch.testing.assert_close(out.out_lengths, exact_budget(lengths, r))
        self.assertEqual(next(comp.predictor.parameters()).dtype, torch.float32)
        with self.assertRaises(ValueError):
            InfoIFCompressor(predictor=CausalConvMelPredictor(), predictor_dtype="bfloat16")

if __name__ == "__main__":
    unittest.main()
