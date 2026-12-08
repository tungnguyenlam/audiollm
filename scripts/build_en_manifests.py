#!/usr/bin/env python3
"""
Build locked Phase-1 English training manifest, disjoint Calibration-512 split,
canonical MVN statistics, and provenance metadata under data/manifests/.

Outputs:
    data/manifests/en_full_train.jsonl
    data/manifests/en_full_train.sha256
    data/manifests/calibration_512.jsonl
    data/manifests/calibration_512.sha256
    data/manifests/mvn_en_full_n2000.pt
    data/manifests/manifest_meta.json

Run with:
    .venv/bin/python scripts/build_en_manifests.py
"""
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from audiollm import config as C
from audiollm.data import load_split, load_validation_items
from audiollm.features import extract_log_mel_spectrogram

TRAIN_SPLITS = [
    "train-clean-100",
    "train-clean-360",
    "train-other-500",
    "ami_ihm/train",
    "fleurs_en/train",
    "voxpopuli_en/train",
    "tedlium3/train",
    "gigaspeech_m/train",
    "spgispeech_s/train",
]

VAL_SPLITS = [
    "dev-clean",
    "ami_ihm/validation",
    "fleurs_en/validation",
    "dev-other",
    "voxpopuli_en/validation",
    "tedlium3/validation",
    "gigaspeech_m/validation",
    "spgispeech_s/validation",
]

TEST_LIBRISPEECH_SPLITS = ["test-clean", "test-other"]
LOCAL_TEST_GLOBS = {
    "fleurs_en": "data/corpora/fleurs_en/parquet-data/en_us/test-*.parquet",
    "edacc": "data/corpora/edacc/data/test-*.parquet",
}
ESB_DIR = Path("data/esb")
OUT_DIR = Path("data/manifests")

MIN_SEC = 1.0
MAX_SEC = 30.0
VAL_N = 200
CALIBRATION_N = 512
CALIBRATION_SEED = 2026

MVN_SEED = 0
MVN_N = 2000
SR = 16000
N_FFT = 400
HOP = 160
N_MELS = 80


def sanitize_id(raw_id: str) -> str:
    """Match unpack_parquet_asr_corpora.py ID sanitization so cross-format collisions are caught."""
    return re.sub(r"[^\w.-]", "", str(raw_id))


def expand_id_set(ids) -> set[str]:
    out = set()
    for raw_id in ids:
        s = str(raw_id)
        out.add(s)
        out.add(sanitize_id(s))
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl_and_sha256(records: list[dict], jsonl_path: Path, sha_path: Path) -> str:
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    digest = sha256_file(jsonl_path)
    sha_path.write_text(f"{digest}  {jsonl_path.name}\n", encoding="utf-8")
    return digest


def collect_test_ids() -> tuple[set[str], dict[str, int]]:
    """Collect all test utterance IDs across LibriSpeech, data/esb/, and local fleurs_en/edacc test sets."""
    test_ids: set[str] = set()
    counts: dict[str, int] = {}

    for split in TEST_LIBRISPEECH_SPLITS:
        items = load_split(split, lang="en")
        counts[split] = len(items)
        test_ids.update(expand_id_set(r["id"] for r in items))

    esb_parquets = sorted(ESB_DIR.rglob("*.parquet"))
    esb_per_corpus: dict[str, int] = defaultdict(int)
    for pq_path in esb_parquets:
        corpus = pq_path.parent.name
        ids = pq.read_table(pq_path, columns=["id"])["id"].to_pylist()
        esb_per_corpus[f"esb/{corpus}"] += len(ids)
        test_ids.update(expand_id_set(ids))
    counts.update(dict(sorted(esb_per_corpus.items())))

    for name, pattern in LOCAL_TEST_GLOBS.items():
        shards = sorted(Path().glob(pattern))
        n_rows = 0
        for shard in shards:
            pf = pq.ParquetFile(shard)
            cols = pf.schema_arrow.names
            n = pf.metadata.num_rows
            n_rows += n
            for idx in range(n):
                test_ids.add(f"{shard.stem}_{idx}")
            if "id" in cols:
                raw_ids = pq.read_table(shard, columns=["id"])["id"].to_pylist()
                test_ids.update(expand_id_set(raw_ids))
        counts[f"local/{name}"] = n_rows

    return test_ids, counts


def collect_validation_sets() -> tuple[dict[str, list[dict]], set[str], set[str]]:
    """Load full validation splits and the exact dev-200 selection per split."""
    val_all_by_split: dict[str, list[dict]] = {}
    val_all_ids: set[str] = set()
    dev200_ids: set[str] = set()

    for split in VAL_SPLITS:
        full_items = load_split(split, lang="en")
        val_all_by_split[split] = full_items
        val_all_ids.update(expand_id_set(r["id"] for r in full_items))

        dev200 = load_validation_items(split)
        dev200_ids.update(expand_id_set(r["id"] for r in dev200))

    return val_all_by_split, val_all_ids, dev200_ids


def summarize_records(records: list[dict]) -> dict:
    per_split: dict[str, dict] = {}
    by_source: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_source[rec["source"]].append(rec)
    for source in sorted(by_source):
        items = by_source[source]
        total_sec = sum(r["sec"] for r in items)
        per_split[source] = {
            "utterances": len(items),
            "hours": round(total_sec / 3600.0, 4),
            "total_sec": round(total_sec, 3),
        }
    total_sec = sum(r["sec"] for r in records)
    return {
        "utterances": len(records),
        "hours": round(total_sec / 3600.0, 4),
        "total_sec": round(total_sec, 3),
        "per_split": per_split,
    }


def main() -> None:
    # Enforce canonical config constants for reproducibility
    C.apply_config({
        "LANG": "en",
        "SEED": MVN_SEED,
        "VAL_N": VAL_N,
        "MIN_TRAIN_SEC": MIN_SEC,
        "MAX_TRAIN_SEC": MAX_SEC,
        "MVN_N": MVN_N,
        "SR": SR,
        "N_FFT": N_FFT,
        "HOP": HOP,
        "N_MELS": N_MELS,
    })

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Collecting validation and test ID sets...")
    val_all_by_split, val_all_ids, dev200_ids = collect_validation_sets()
    test_ids, test_source_counts = collect_test_ids()
    print(f"  val_all_ids={len(val_all_ids)}, dev200_ids={len(dev200_ids)}, test_ids={len(test_ids)}")

    # ------------------------------------------------------------------
    # 1. Build en_full_train.jsonl
    # ------------------------------------------------------------------
    print("Building en_full_train.jsonl...")
    train_records: list[dict] = []
    seen_train_ids: set[str] = set()
    excluded_val_collisions: dict[str, int] = {}
    excluded_test_collisions: dict[str, int] = {}
    excluded_duplicate_ids: dict[str, int] = {}

    for source in TRAIN_SPLITS:
        raw_items = load_split(source, lang="en")
        in_range = [r for r in raw_items if MIN_SEC <= r["sec"] <= MAX_SEC]
        n_val_col = 0
        n_test_col = 0
        n_dup = 0
        kept = 0
        for rec in in_range:
            uid = rec["id"]
            suid = sanitize_id(uid)
            if uid in val_all_ids or suid in val_all_ids:
                n_val_col += 1
                continue
            if uid in test_ids or suid in test_ids:
                n_test_col += 1
                continue
            if uid in seen_train_ids:
                n_dup += 1
                continue
            seen_train_ids.add(uid)
            train_records.append({
                "id": uid,
                "path": rec["path"],
                "text": rec["text"],
                "sec": rec["sec"],
                "source": source,
            })
            kept += 1
        excluded_val_collisions[source] = n_val_col
        excluded_test_collisions[source] = n_test_col
        excluded_duplicate_ids[source] = n_dup
        print(
            f"  {source:25s}: kept={kept:7d}, val_coll={n_val_col}, "
            f"test_coll={n_test_col}, dup={n_dup}"
        )

    train_records.sort(key=lambda r: (r["source"], r["id"]))
    train_id_expanded = expand_id_set(r["id"] for r in train_records)
    assert len(train_records) == len({r["id"] for r in train_records}), "Duplicate IDs in en_full_train!"
    assert len(train_id_expanded & val_all_ids) == 0, "Train/Val ID overlap detected!"
    assert len(train_id_expanded & test_ids) == 0, "Train/Test ID overlap detected!"

    train_jsonl = OUT_DIR / "en_full_train.jsonl"
    train_sha_file = OUT_DIR / "en_full_train.sha256"
    train_sha256 = write_jsonl_and_sha256(train_records, train_jsonl, train_sha_file)
    train_summary = summarize_records(train_records)
    print(
        f"Wrote {train_jsonl}: {train_summary['utterances']} utts, "
        f"{train_summary['hours']:.2f} h, sha256={train_sha256}"
    )

    # ------------------------------------------------------------------
    # 2. Build disjoint calibration_512.jsonl from remaining validation splits
    # ------------------------------------------------------------------
    print("Building calibration_512.jsonl...")
    calib_pools: dict[str, list[dict]] = {}
    for source in VAL_SPLITS:
        candidates = []
        seen_split_ids: set[str] = set()
        for rec in val_all_by_split[source]:
            if not (MIN_SEC <= rec["sec"] <= MAX_SEC):
                continue
            uid = rec["id"]
            suid = sanitize_id(uid)
            if uid in dev200_ids or suid in dev200_ids:
                continue
            if uid in test_ids or suid in test_ids:
                continue
            if uid in train_id_expanded or suid in train_id_expanded:
                continue
            if uid in seen_split_ids:
                continue
            seen_split_ids.add(uid)
            candidates.append({
                "id": uid,
                "path": rec["path"],
                "text": rec["text"],
                "sec": rec["sec"],
                "source": source,
            })
        candidates.sort(key=lambda r: r["id"])
        calib_pools[source] = candidates

    # Stratified allocation across the 8 validation splits (evenly distributed)
    allocations: dict[str, int] = {s: 0 for s in VAL_SPLITS}
    remaining = CALIBRATION_N
    while remaining > 0:
        avail_splits = [s for s in VAL_SPLITS if allocations[s] < len(calib_pools[s])]
        if not avail_splits:
            raise RuntimeError(f"Not enough remaining validation utterances for {CALIBRATION_N} calibration samples")
        share = max(1, remaining // len(avail_splits))
        for s in avail_splits:
            if remaining == 0:
                break
            take = min(share, len(calib_pools[s]) - allocations[s], remaining)
            allocations[s] += take
            remaining -= take

    rng = random.Random(CALIBRATION_SEED)
    calib_records: list[dict] = []
    for source in VAL_SPLITS:
        k = allocations[source]
        chosen = rng.sample(calib_pools[source], k)
        calib_records.extend(chosen)
        print(f"  calib {source:25s}: sampled {k:3d} / {len(calib_pools[source]):5d} available")

    calib_records.sort(key=lambda r: (r["source"], r["id"]))
    calib_ids_expanded = expand_id_set(r["id"] for r in calib_records)

    # Hard disjointness assertions
    assert len(calib_records) == CALIBRATION_N, f"Expected {CALIBRATION_N}, got {len(calib_records)}"
    assert len({r["id"] for r in calib_records}) == CALIBRATION_N, "Duplicate IDs in calibration_512!"
    assert len(calib_ids_expanded & dev200_ids) == 0, "Calibration/dev-200 overlap detected!"
    assert len(calib_ids_expanded & test_ids) == 0, "Calibration/test overlap detected!"
    assert len(calib_ids_expanded & train_id_expanded) == 0, "Calibration/train overlap detected!"

    calib_jsonl = OUT_DIR / "calibration_512.jsonl"
    calib_sha_file = OUT_DIR / "calibration_512.sha256"
    calib_sha256 = write_jsonl_and_sha256(calib_records, calib_jsonl, calib_sha_file)
    calib_summary = summarize_records(calib_records)
    print(
        f"Wrote {calib_jsonl}: {calib_summary['utterances']} utts, "
        f"{calib_summary['hours']:.2f} h, sha256={calib_sha256}"
    )

    # ------------------------------------------------------------------
    # 3. Compute canonical MVN stats over en_full_train.jsonl
    # ------------------------------------------------------------------
    print(f"Computing canonical MVN stats (SEED={MVN_SEED}, MVN_N={MVN_N})...")
    mvn_rng = random.Random(MVN_SEED)
    sampled_for_mvn = mvn_rng.sample(train_records, min(MVN_N, len(train_records)))
    concatenated_mel_features = torch.cat(
        [extract_log_mel_spectrogram(item["path"]) for item in sampled_for_mvn]
    )
    mvn_stats = {
        "mean": concatenated_mel_features.mean(dim=0),
        "std": concatenated_mel_features.std(dim=0),
    }
    assert mvn_stats["mean"].shape == (N_MELS,), f"Unexpected mean shape {mvn_stats['mean'].shape}"
    assert mvn_stats["std"].shape == (N_MELS,), f"Unexpected std shape {mvn_stats['std'].shape}"
    assert torch.isfinite(mvn_stats["mean"]).all() and torch.isfinite(mvn_stats["std"]).all(), "Non-finite MVN!"
    assert (mvn_stats["std"] > 0).all(), "Non-positive MVN std!"

    mvn_path = OUT_DIR / "mvn_en_full_n2000.pt"
    torch.save(mvn_stats, mvn_path)
    mvn_sha256 = sha256_file(mvn_path)
    print(
        f"Wrote {mvn_path}: frames={concatenated_mel_features.shape[0]}, "
        f"mean_range=[{mvn_stats['mean'].min():.3f}, {mvn_stats['mean'].max():.3f}], "
        f"std_range=[{mvn_stats['std'].min():.3f}, {mvn_stats['std'].max():.3f}], sha256={mvn_sha256}"
    )

    # ------------------------------------------------------------------
    # 4. Write manifest_meta.json
    # ------------------------------------------------------------------
    meta = {
        "en_full_train": {
            "path": str(train_jsonl),
            "sha256": train_sha256,
            "sha256_file": str(train_sha_file),
            "splits": TRAIN_SPLITS,
            "filters": {"lang": "en", "min_sec": MIN_SEC, "max_sec": MAX_SEC, "non_empty_text": True},
            "excluded_val_collisions": excluded_val_collisions,
            "excluded_test_collisions": excluded_test_collisions,
            "excluded_duplicate_ids": excluded_duplicate_ids,
            **train_summary,
        },
        "calibration_512": {
            "path": str(calib_jsonl),
            "sha256": calib_sha256,
            "sha256_file": str(calib_sha_file),
            "source_pool": "remaining_validation_splits_excluding_dev200",
            "val_splits": VAL_SPLITS,
            "val_n_excluded_per_split": VAL_N,
            "seed": CALIBRATION_SEED,
            **calib_summary,
        },
        "mvn": {
            "path": str(mvn_path),
            "sha256": mvn_sha256,
            "source_manifest": str(train_jsonl),
            "seed": MVN_SEED,
            "mvn_n": MVN_N,
            "sr": SR,
            "n_fft": N_FFT,
            "hop": HOP,
            "n_mels": N_MELS,
            "total_frames": int(concatenated_mel_features.shape[0]),
        },
        "overlap_assertions": {
            "train_vs_val_all_overlap": len(train_id_expanded & val_all_ids),
            "train_vs_test_overlap": len(train_id_expanded & test_ids),
            "calib_vs_dev200_overlap": len(calib_ids_expanded & dev200_ids),
            "calib_vs_test_overlap": len(calib_ids_expanded & test_ids),
            "calib_vs_train_overlap": len(calib_ids_expanded & train_id_expanded),
            "dev200_id_count": len(dev200_ids),
            "val_all_id_count": len(val_all_ids),
            "test_id_count": len(test_ids),
            "test_source_counts": test_source_counts,
            "all_passed": True,
        },
    }
    meta_path = OUT_DIR / "manifest_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {meta_path}")


if __name__ == "__main__":
    main()
