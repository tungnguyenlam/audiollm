"""Unit tests for Phase 3 evaluation, paired bootstrap + TOST, mel predictor training, and experiment configs."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from audiollm import config as C
from audiollm.compressors.info_if import CausalMelPredictor, InfoIFCompressor
from scripts.calibrate_thresholds import DEFAULT_CALIBRATION_SHA256, load_mel_predictor
from scripts.eval_and_bootstrap import (
    extract_speaker_id,
    paired_bootstrap_wer,
    run_cli,
    tost_equivalence,
    utterance_edit_counts,
)
from scripts.train_mel_predictor import (
    mel_predictor_train_step,
    save_predictor_checkpoint,
)

LOCKED_MANIFEST = "data/manifests/en_full_train.jsonl"
LOCKED_MANIFEST_SHA256 = "2c71ae0ab255487c57f32f7127fb8fee762eb78933409a2b82363a0476ac329c"
LOCKED_MVN = "data/manifests/mvn_en_full_n2000.pt"

PHASE3_CONFIGS = [
    "configs/en_base_4ep_12.5hz.json",
    "configs/level1_template.json",
    "configs/level2_cif_r075.json",
    "configs/level2_cif_r050.json",
    "configs/level3_stride16_4ep_6.25hz.json",
]


def _make_row(utt_id: str, s: int, d: int, i: int, n_words: int, speaker_id: str | None = None,
              sec: float = 3.0, realized_r: float = 1.0, merge_ms: float = 0.0) -> dict:
    return {
        "id": utt_id,
        "speaker_id": speaker_id if speaker_id is not None else extract_speaker_id(utt_id),
        "ref": "word " * n_words,
        "hyp": "word " * max(0, n_words - d + i),
        "norm_ref": ("word " * n_words).strip(),
        "norm_hyp": ("word " * max(0, n_words - d + i)).strip(),
        "s": s,
        "d": d,
        "i": i,
        "n_words": n_words,
        "sec": sec,
        "realized_R": realized_r,
        "merge_ms": merge_ms,
    }


class EvalAndBootstrapTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_extract_speaker_id_patterns(self):
        self.assertEqual(extract_speaker_id("4507-16021-0047"), "4507")
        self.assertEqual(extract_speaker_id("AMI_IS1009b_H03_FIO089_0023485_0026102"), "FIO089")
        self.assertEqual(
            extract_speaker_id("20180613-0900-PLENARY-24-en_20180613-21:40:52_2"),
            "20180613-0900-PLENARY-24-en_20180613-21:40:52",
        )
        self.assertEqual(extract_speaker_id("POD1000000005_S0000339"), "POD1000000005")
        self.assertEqual(extract_speaker_id("4483338/281.wav"), "4483338")
        self.assertEqual(extract_speaker_id("fleurs_utt_42"), "fleurs_utt_42")

    def test_utterance_edit_counts(self):
        s, d, i, n = utterance_edit_counts("the quick brown fox", "the fast brown")
        self.assertEqual((s, d, i, n), (1, 1, 0, 4))
        self.assertEqual(utterance_edit_counts("", "extra words"), (0, 0, 2, 0))
        self.assertEqual(utterance_edit_counts("hello world", ""), (0, 2, 0, 2))

    def test_tost_equivalence_regimes(self):
        rng = np.random.default_rng(123)
        # Tight around 0 -> equivalent, not significant
        near_zero = rng.normal(0.0, 0.02, size=2000)
        res_eq = tost_equivalence(near_zero, delta_bound=0.30)
        self.assertTrue(res_eq["equivalent_tost"])
        self.assertFalse(res_eq["significant_95"])

        # Clear improvement well below -delta_bound -> significant, not equivalent
        improved = rng.normal(-1.5, 0.1, size=2000)
        res_imp = tost_equivalence(improved, delta_bound=0.30)
        self.assertFalse(res_imp["equivalent_tost"])
        self.assertTrue(res_imp["significant_95"])
        self.assertLess(res_imp["ci_95"][1], 0.0)

        # Wide noisy spread around 0 -> neither equivalent nor significant
        noisy = rng.normal(0.0, 1.0, size=2000)
        res_noisy = tost_equivalence(noisy, delta_bound=0.30)
        self.assertFalse(res_noisy["equivalent_tost"])
        self.assertFalse(res_noisy["significant_95"])

    def test_paired_bootstrap_alignment_and_determinism(self):
        ref_rows = [_make_row(f"100-1-{k:04d}", s=2, d=0, i=0, n_words=20) for k in range(20)]
        cand_rows = [_make_row(f"100-1-{k:04d}", s=1, d=0, i=0, n_words=20) for k in range(20)]

        # Shuffled order should still align strictly by ID and give exact deterministic delta = -5.0%
        res1 = paired_bootstrap_wer(ref_rows, list(reversed(cand_rows)), n_resamples=500, seed=2026)
        res2 = paired_bootstrap_wer(ref_rows, cand_rows, n_resamples=500, seed=2026)
        self.assertAlmostEqual(res1["ref_wer"], 10.0, places=6)
        self.assertAlmostEqual(res1["cand_wer"], 5.0, places=6)
        self.assertAlmostEqual(res1["delta_wer"], -5.0, places=6)
        self.assertEqual(res1["ci_95"], res2["ci_95"])
        self.assertTrue(res1["significant_95"])
        self.assertFalse(res1["equivalent_tost"])

        # Mismatched IDs must fail loudly
        bad_cand = cand_rows[:-1] + [_make_row("999-9-9999", s=1, d=0, i=0, n_words=20)]
        with self.assertRaises(ValueError):
            paired_bootstrap_wer(ref_rows, bad_cand, n_resamples=100, seed=0)

        # Duplicate IDs must fail loudly
        dup_cand = cand_rows[:-1] + [cand_rows[0]]
        with self.assertRaises(ValueError):
            paired_bootstrap_wer(ref_rows, dup_cand, n_resamples=100, seed=0)

    def test_speaker_cluster_vs_utterance_resampling(self):
        # 10 speakers x 8 utterances each; speaker-correlated deltas (+20% on half, -20% on half)
        ref_rows, cand_rows = [], []
        for spk in range(10):
            for u in range(8):
                uid = f"{1000 + spk}-1-{u:04d}"
                ref_rows.append(_make_row(uid, s=4, d=0, i=0, n_words=20))
                cand_s = 8 if spk < 5 else 0
                cand_rows.append(_make_row(uid, s=cand_s, d=0, i=0, n_words=20))

        spk_res = paired_bootstrap_wer(ref_rows, cand_rows, n_resamples=1000, seed=2026, cluster_by_speaker=True)
        utt_res = paired_bootstrap_wer(ref_rows, cand_rows, n_resamples=1000, seed=2026, cluster_by_speaker=False)

        self.assertEqual(spk_res["cluster_mode"], "speaker")
        self.assertEqual(spk_res["n_clusters"], 10)
        self.assertEqual(utt_res["cluster_mode"], "utterance")
        self.assertEqual(utt_res["n_clusters"], 80)

        spk_width = spk_res["ci_95"][1] - spk_res["ci_95"][0]
        utt_width = utt_res["ci_95"][1] - utt_res["ci_95"][0]
        # Cluster-correlated errors produce substantially wider CIs under speaker clustering
        self.assertGreater(spk_width, utt_width * 1.5)

        # Singleton speakers fall back cleanly to utterance mode
        singleton_ref = [_make_row(f"utt_{k}", s=2, d=0, i=0, n_words=20) for k in range(15)]
        singleton_cand = [_make_row(f"utt_{k}", s=2, d=0, i=0, n_words=20) for k in range(15)]
        s_res = paired_bootstrap_wer(singleton_ref, singleton_cand, n_resamples=200, seed=2026, cluster_by_speaker=True)
        self.assertEqual(s_res["cluster_mode"], "utterance")
        self.assertEqual(s_res["n_clusters"], 15)

    def test_bootstrap_only_and_master_jsonl_schema(self):
        # Strictly inside temp directory — never dirties repo results/
        results_root = self.root / "results"
        ref_dir = results_root / "L0_no_merge_R1.00_s0"
        cand_dir = results_root / "L0_silence_first_R0.75_s0"
        ref_dir.mkdir(parents=True)
        cand_dir.mkdir(parents=True)

        ref_rows, cand_rows = [], []
        for spk in range(12):
            for u in range(4):
                uid = f"{2000 + spk}-10-{u:04d}"
                ref_rows.append(_make_row(uid, s=2, d=0, i=0, n_words=25, realized_r=1.0, merge_ms=0.0))
                cand_rows.append(_make_row(uid, s=2, d=0, i=0, n_words=25, realized_r=0.75, merge_ms=0.45))

        (ref_dir / "librispeech_clean.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in ref_rows), encoding="utf-8"
        )
        (cand_dir / "librispeech_clean.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in cand_rows), encoding="utf-8"
        )
        master_jsonl = results_root / "master_results.jsonl"

        record = run_cli([
            "--bootstrap_only",
            "--eval_dir", str(cand_dir),
            "--compare_against", str(ref_dir),
            "--arm", "silence_first",
            "--level", "0",
            "--retention", "0.75",
            "--seed", "0",
            "--sets", "librispeech_clean",
            "--bootstrap_samples", "300",
            "--bootstrap_seed", "2026",
            "--results_dir", str(results_root),
            "--master_jsonl", str(master_jsonl),
        ])

        expected_top_keys = {
            "timestamp", "git_commit", "git_dirty", "arm", "level", "R", "seed",
            "manifest_sha256", "extra_params", "run_dir", "tag", "metrics", "comparisons",
        }
        self.assertTrue(expected_top_keys.issubset(record.keys()))
        self.assertEqual(record["arm"], "silence_first")
        self.assertEqual(record["level"], "0")
        self.assertAlmostEqual(record["R"], 0.75)

        m = record["metrics"]["librispeech_clean"]
        for k in ("wer", "sub", "del", "ins", "n_utt", "audio_hours", "rtfx", "realized_R", "avg_merge_ms"):
            self.assertIn(k, m)
        self.assertAlmostEqual(m["wer"], 8.0, places=2)
        self.assertAlmostEqual(m["realized_R"], 0.75, places=4)

        cmp_res = record["comparisons"][ref_dir.name]["librispeech_clean"]
        for k in ("delta_wer", "ci_95", "ci_90", "delta_bound", "equivalent_tost", "significant_95"):
            self.assertIn(k, cmp_res)
        self.assertTrue(cmp_res["equivalent_tost"])
        self.assertFalse(cmp_res["significant_95"])

        lines = [json.loads(line) for line in master_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["tag"], cand_dir.name)

    def test_causal_mel_predictor_training_step_and_checkpoint_reload(self):
        torch.manual_seed(0)
        model = CausalMelPredictor(input_dim=80, hidden_size=32, num_layers=1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

        mel = torch.randn(4, 32, 80)
        mel_lengths = torch.tensor([32, 24, 16, 12], dtype=torch.long)

        losses = [
            mel_predictor_train_step(model, mel, mel_lengths, optimizer, device="cpu", use_amp=False, grad_clip=1.0)
            for _ in range(8)
        ]
        self.assertTrue(all(np.isfinite(x) for x in losses))
        self.assertLess(losses[-1], losses[0])

        ckpt_path = self.root / "predictor.pt"
        save_predictor_checkpoint(ckpt_path, model, metadata={"val_nll": losses[-1], "best_step": 8})

        # Reload with weights_only=True via both calibrate_thresholds and InfoIFCompressor
        reloaded = load_mel_predictor(ckpt_path, device="cpu")
        self.assertEqual(reloaded.hidden_size, 32)
        self.assertEqual(reloaded.num_layers, 1)

        # Default architecture checkpoint loads directly into InfoIFCompressor(predictor_path=...)
        default_model = CausalMelPredictor(input_dim=80, hidden_size=384, num_layers=2)
        default_ckpt = self.root / "predictor_default.pt"
        save_predictor_checkpoint(default_ckpt, default_model, metadata={"val_nll": 100.0})
        comp = InfoIFCompressor(predictor_path=str(default_ckpt), s_floor=0.0, stack=8, mel_dim=80)
        h = torch.randn(2, 4, 16)
        lengths = torch.tensor([4, 3], dtype=torch.long)
        out = comp(h, lengths, retention=0.5, aux_features={"mel": mel[:2], "mel_lengths": mel_lengths[:2]})
        self.assertEqual(out.out_lengths.tolist(), [2, 1])

    def test_calibration_thresholds_artifact_and_phase3_configs(self):
        thresh_path = REPO_ROOT / "data/manifests/calibration_thresholds.json"
        self.assertTrue(thresh_path.exists(), f"Missing calibrated thresholds file: {thresh_path}")
        thresh = json.loads(thresh_path.read_text(encoding="utf-8"))
        self.assertEqual(thresh["calibration_manifest_sha256"], DEFAULT_CALIBRATION_SHA256)
        self.assertEqual(thresh["stack"], 8)
        self.assertEqual(thresh["n_utterances"], 512)
        self.assertGreater(thresh["n_tokens"], 50000)
        theta_sil = float(thresh["theta_sil"])
        self.assertLess(theta_sil, 0.0)
        for q in ("p10", "p15", "p20", "p25", "p30", "p50"):
            self.assertIn(q, thresh["energy_percentiles"])

        loaded_cfgs = {}
        for rel_path in PHASE3_CONFIGS:
            cfg_path = REPO_ROOT / rel_path
            self.assertTrue(cfg_path.exists(), f"Missing config: {cfg_path}")
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            unknown = [k for k in raw if k.isupper() and k not in C.DEFAULT_CONFIG]
            self.assertEqual(unknown, [], f"Unknown keys in {rel_path}: {unknown}")

            _, parsed = C.parse_args(["--config", str(cfg_path)])
            loaded_cfgs[rel_path] = parsed

            # Strict methodology contract: locked manifest, SHA-256, MVN, no Hub, zero augmentation
            self.assertEqual(parsed["TRAIN_MANIFEST"], LOCKED_MANIFEST, rel_path)
            self.assertEqual(parsed["TRAIN_MANIFEST_SHA256"], LOCKED_MANIFEST_SHA256, rel_path)
            self.assertEqual(parsed["MVN_PATH"], LOCKED_MVN, rel_path)
            self.assertEqual(parsed["HUB_REPO"], "", rel_path)
            self.assertTrue(parsed["SAVE_EPOCH_CHECKPOINTS"], rel_path)
            self.assertEqual(parsed["SPECAUG_FREQ_MASKS"], 0, rel_path)
            self.assertEqual(parsed["SPECAUG_TIME_MASKS"], 0, rel_path)
            self.assertEqual(parsed["WAVE_SPEEDS"], "", rel_path)
            self.assertEqual(parsed["NOISE_BANK"], "", rel_path)
            self.assertEqual(parsed["NOISE_P"], 0.0, rel_path)
            self.assertEqual(parsed["GAIN_DB"], 0.0, rel_path)
            self.assertEqual(parsed["CORRECTION_P"], 0.0, rel_path)
            self.assertAlmostEqual(parsed["COMPRESS_THETA_SIL"], theta_sil, places=5, msg=rel_path)

        # Level 3 native 6.25 Hz control must be identical to base except STACK and RUN_NAME
        base_cfg = loaded_cfgs["configs/en_base_4ep_12.5hz.json"]
        lvl3_cfg = loaded_cfgs["configs/level3_stride16_4ep_6.25hz.json"]
        self.assertEqual(base_cfg["STACK"], 8)
        self.assertEqual(lvl3_cfg["STACK"], 16)
        self.assertEqual(lvl3_cfg["RUN_NAME"], "level3_stride16_4ep_6.25hz_seed0")
        for key in C.DEFAULT_CONFIG:
            if key in ("STACK", "RUN_NAME"):
                continue
            self.assertEqual(base_cfg[key], lvl3_cfg[key], f"Mismatch between base and level3 on {key}")

        # Level 2 CIF checks
        cif75 = loaded_cfgs["configs/level2_cif_r075.json"]
        cif50 = loaded_cfgs["configs/level2_cif_r050.json"]
        for cfg, expected_r in ((cif75, 0.75), (cif50, 0.50)):
            self.assertEqual(cfg["COMPRESSOR"], "cif")
            self.assertAlmostEqual(cfg["COMPRESS_RETENTION"], expected_r)
            self.assertEqual(cfg["COMPRESS_CIF_HIDDEN"], 128)
            self.assertAlmostEqual(cfg["COMPRESS_CIF_LAMBDA"], 1.0)
            self.assertTrue(cfg["COMPRESS_CIF_SCALE"])
            self.assertAlmostEqual(cfg["COMPRESS_LR_MULT"], 2.5)


if __name__ == "__main__":
    unittest.main()
