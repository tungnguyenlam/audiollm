"""Tests for locked training manifests, SHA-256 verification, MVN_PATH loading, and epoch checkpoints."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from audiollm import config as C
from audiollm.data import compute_file_sha256, load_train_items, verify_file_sha256
from audiollm.features import compute_or_load_mvn_stats, load_run_mvn_stats
from audiollm.trainer import save_epoch_checkpoint


class FakeModel:
    def save(self, run_dir):
        run_dir = Path(run_dir)
        (run_dir / "lora").mkdir(parents=True, exist_ok=True)
        (run_dir / "lora" / "adapter_model.safetensors").write_bytes(b"lora-weights")
        (run_dir / "proj.pt").write_bytes(b"proj-weights")


class ManifestAndCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_train_manifest_loading_and_sha256_verification(self):
        manifest = self.root / "train.jsonl"
        rows = [
            {"id": "utt1", "path": "/tmp/a.flac", "text": "hello world", "sec": 2.5, "source": "s1"},
            {"id": "utt2", "path": "/tmp/b.flac", "text": "test two", "sec": 3.0, "source": "s2"},
        ]
        manifest.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        digest = compute_file_sha256(manifest)

        self.assertEqual(verify_file_sha256(manifest, digest.upper()), digest)
        with self.assertRaises(ValueError):
            verify_file_sha256(manifest, "0" * 64)

        with patch.object(C, "TRAIN_MANIFEST", str(manifest)), \
             patch.object(C, "TRAIN_MANIFEST_SHA256", digest), \
             patch.object(C, "REPLAY_SPLIT", ""):
            loaded = load_train_items()
        self.assertEqual(loaded, rows)

        with patch.object(C, "TRAIN_MANIFEST", str(manifest)), \
             patch.object(C, "TRAIN_MANIFEST_SHA256", "deadbeef"), \
             patch.object(C, "REPLAY_SPLIT", ""):
            with self.assertRaises(ValueError):
                load_train_items()

    def test_mvn_path_direct_loading(self):
        mvn_file = self.root / "mvn_locked.pt"
        stats = {"mean": torch.zeros(80), "std": torch.ones(80)}
        torch.save(stats, mvn_file)

        with patch.object(C, "MVN_PATH", str(mvn_file)):
            loaded = compute_or_load_mvn_stats([])
            self.assertTrue(torch.equal(loaded["mean"], stats["mean"]))
            self.assertTrue(torch.equal(loaded["std"], stats["std"]))

            empty_run = self.root / "run_no_mvn"
            empty_run.mkdir()
            loaded_run = load_run_mvn_stats(empty_run)
            self.assertTrue(torch.equal(loaded_run["mean"], stats["mean"]))

    def test_save_epoch_checkpoint(self):
        run_dir = self.root / "run_epoch_test"
        run_dir.mkdir()
        torch.save({"mean": torch.zeros(80), "std": torch.ones(80)}, run_dir / "mvn.pt")
        (run_dir / "config.json").write_text(json.dumps({"EPOCHS": 3}))

        epoch_dir = save_epoch_checkpoint(
            run_dir, 1, FakeModel(), {"epoch": 1, "step": 100, "best_val_wer": 8.5}
        )
        self.assertEqual(epoch_dir, run_dir / "epoch_1")
        self.assertTrue((epoch_dir / "lora" / "adapter_model.safetensors").exists())
        self.assertTrue((epoch_dir / "proj.pt").exists())
        self.assertTrue((epoch_dir / "mvn.pt").exists())
        self.assertTrue((epoch_dir / "config.json").exists())
        summary = json.loads((epoch_dir / "summary.json").read_text())
        self.assertEqual(summary["epoch"], 1)
        self.assertEqual(summary["step"], 100)
        self.assertFalse((epoch_dir / "base_model").exists())

    def test_cli_flags_exposed(self):
        _, cfg = C.parse_args([
            "--train_manifest", "data/manifests/en_full_train.jsonl",
            "--train_manifest_sha256", "abc123",
            "--mvn_path", "data/manifests/mvn_en_full_n2000.pt",
            "--save_epoch_checkpoints",
        ])
        self.assertEqual(cfg["TRAIN_MANIFEST"], "data/manifests/en_full_train.jsonl")
        self.assertEqual(cfg["TRAIN_MANIFEST_SHA256"], "abc123")
        self.assertEqual(cfg["MVN_PATH"], "data/manifests/mvn_en_full_n2000.pt")
        self.assertTrue(cfg["SAVE_EPOCH_CHECKPOINTS"])

    def test_saved_lora_files_follow_umask(self):
        """safetensors writes 0600; SpeechLLM.save must reset LoRA files so teammates can read checkpoints."""
        import os
        from safetensors.torch import save_file
        from audiollm.model import SpeechLLM

        with tempfile.TemporaryDirectory() as tmp:
            lora = Path(tmp) / "lora"
            lora.mkdir()
            save_file({"w": torch.zeros(2)}, str(lora / "adapter_model.safetensors"))
            (lora / "adapter_config.json").write_text("{}")
            old = os.umask(0o022)
            try:
                SpeechLLM._umask_permissions(str(lora))
            finally:
                os.umask(old)
            for name in ("adapter_model.safetensors", "adapter_config.json"):
                self.assertEqual((lora / name).stat().st_mode & 0o777, 0o644, name)


if __name__ == "__main__":
    unittest.main()
