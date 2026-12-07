"""
Corpora and batching: split specs -> utterance records, SpeechDataset (features + target ids), samplers, DataLoader.

A record is {"id", "path", "text", "sec"}. The dataset emits frame-level features from a featurizer
(audiollm/features.py); how frames become tokens is up to the projector, so the data side never depends on it.
"""
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

import soundfile as sf
import torch

from audiollm import config as C
from audiollm.vietnamese import normalize_vi_text


# ---------------------------------------------------------------- corpora
def load_librispeech_split(split_name):
    """
    Scan LibriSpeech directory for the given split and return a deterministic list of utterances.

    Returns:
        list[dict]: A list of dicts with keys:
            - 'id': utterance ID (e.g., '103-1240-0000')
            - 'path': absolute path to the .flac file
            - 'text': ground-truth transcript (lowercased)
            - 'sec': audio duration in seconds
    """
    split_dir = Path(C.DATA, split_name)
    manifest_path = split_dir / "manifest.jsonl"
    if manifest_path.exists():
        return [json.loads(line) for line in manifest_path.read_text().splitlines()]

    utterance_records = []
    for transcript_file in sorted(split_dir.rglob("*.trans.txt")):
        for line in transcript_file.read_text().splitlines():
            utterance_id, text = line.split(" ", 1)
            audio_path = transcript_file.parent / f"{utterance_id}.flac"
            utterance_records.append({
                "id": utterance_id,
                "path": str(audio_path),
                "text": text.lower(),
                "sec": sf.info(str(audio_path)).duration,
            })
    if utterance_records and (split_dir / ".done").exists():
        manifest_path.write_text("".join(json.dumps(r) + "\n" for r in utterance_records))
    return utterance_records


def normalize_training_text(text, lang=None):
    """Training target / reference text: English ASCII [a-z0-9' ], or Vietnamese NFC + spoken numbers (LANG='vi')."""
    if (lang or C.LANG) == "vi":
        return normalize_vi_text(text)
    if text.strip() == "IGNORE_TIME_SEGMENT_IN_SCORING":
        return ""
    text = re.sub(r"<[^>]+>|\[[^\]]+\]", " ", text)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", text)).strip()


def load_split(split_spec, lang=None):
    """
    Utterances for a split spec: a LibriSpeech split name ("train-clean-100"), an unpacked corpus split
    ("ami_ihm/train", see unpack_parquet_asr_corpora.py), or several of them joined with "+". A "*K" suffix
    ("fleurs_en/train*6") repeats that split's utterances K times; a fractional K adds a SEED-fixed random subset.
    A "#corr" suffix ("zac2026/dev#corr") keeps only utterances whose manifest has an ASR "hyp" and marks them
    mode="correct": they are decoded in correction mode (CORRECTION_PROMPT with that hypothesis).
    Returns the same dicts as load_librispeech_split(), with text normalised by normalize_training_text().
    """
    records = []
    for part in split_spec.split("+"):
        part, _, mode = part.partition("#")
        name, _, weight_text = part.partition("*")
        weight = float(weight_text) if weight_text else 1.0
        if "/" in name:
            manifest = Path(C.ASR_CORPORA, name, "manifest.jsonl")
            split_records = [json.loads(line) for line in manifest.read_text().splitlines()]
        else:
            split_records = load_librispeech_split(name)
        for record in split_records:
            record["text"] = normalize_training_text(record["text"], lang)
        split_records = [record for record in split_records if record["text"]]
        if mode == "corr":
            split_records = [dict(record, mode="correct") for record in split_records if record.get("hyp")]
        elif mode:
            raise ValueError(f"unknown split mode #{mode} in {split_spec!r} (expected #corr)")
        repeats, fraction = int(weight), weight - int(weight)
        records += split_records * repeats
        if fraction > 0:
            records += random.Random(C.SEED).sample(split_records, round(fraction * len(split_records)))
    return records


def unweighted_split(split_spec):
    """Split spec without "*K" weights or "#mode": "a*2+b#corr" -> "a+b"."""
    return re.sub(r"#\w+", "", re.sub(r"\*[0-9.]+", "", split_spec))


def parse_val_splits(val_split):
    """VAL_SPLIT "dev-clean,ami_ihm/validation" -> ["dev-clean", "ami_ihm/validation"]."""
    return [name.strip() for name in val_split.split(",") if name.strip()]


def load_validation_items(split_name):
    """
    Fixed VAL_N-utterance subset of one dev split, sorted by id. LibriSpeech keeps the first VAL_N ids so dev-clean
    stays comparable with older runs; a corpus split ("ami_ihm/validation") is ordered by meeting/speaker, so it gets a
    SEED-fixed random sample of the utterances inside the training length range instead.
    """
    items = sorted(load_split(split_name), key=lambda it: it["id"])
    if "/" not in split_name:
        return items[:C.VAL_N]
    items = [item for item in items if C.MIN_TRAIN_SEC <= item["sec"] <= C.MAX_TRAIN_SEC]
    return sorted(random.Random(C.SEED).sample(items, min(C.VAL_N, len(items))), key=lambda it: it["id"])


def compute_file_sha256(path):
    """Streaming SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_file_sha256(path, expected_sha256):
    """Verify a file's SHA-256 hex digest matches expected_sha256; raises ValueError on mismatch."""
    expected = expected_sha256.strip().lower()
    actual = compute_file_sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")
    return actual


def load_train_items():
    """TRAIN_MANIFEST (locked JSONL) if set, else TRAIN_SPLIT utterances inside [MIN_TRAIN_SEC, MAX_TRAIN_SEC]."""
    if C.TRAIN_MANIFEST:
        manifest_path = Path(C.TRAIN_MANIFEST)
        if not manifest_path.exists():
            raise FileNotFoundError(f"TRAIN_MANIFEST not found: {manifest_path}")
        if C.TRAIN_MANIFEST_SHA256:
            verify_file_sha256(manifest_path, C.TRAIN_MANIFEST_SHA256)
        with open(manifest_path, encoding="utf-8") as handle:
            items = [json.loads(line) for line in handle if line.strip()]
        if C.REPLAY_SPLIT:
            if not 0 < C.REPLAY_FRACTION < 1:
                raise ValueError("REPLAY_FRACTION must be between 0 and 1")
            replay = load_split(C.REPLAY_SPLIT, lang="en")
            items += [dict(item, replay=True) for item in replay if C.MIN_TRAIN_SEC <= item["sec"] <= C.MAX_TRAIN_SEC]
        return items
    items = load_split(C.TRAIN_SPLIT)
    if C.REPLAY_SPLIT:
        if not 0 < C.REPLAY_FRACTION < 1:
            raise ValueError("REPLAY_FRACTION must be between 0 and 1")
        replay = load_split(C.REPLAY_SPLIT, lang="en")
        items += [dict(item, replay=True) for item in replay]
    return [item for item in items if C.MIN_TRAIN_SEC <= item["sec"] <= C.MAX_TRAIN_SEC]


# ---------------------------------------------------------------- dataset
class SpeechDataset(torch.utils.data.Dataset):
    """
    Utterance records -> {"features": (num_frames, feature_dim), "target": token ids + [EOS], "text", "id", "sec",
    "prompt_ids" (None = the model's PROMPT)}.
    augment (e.g. features.SpecAugment, train set only) maps the features to augmented features of the same shape;
    wave_augment (features.WaveAugment, train only) maps the waveform before feature extraction.
    noiser (asr_noise.Noiser, train only, with CORRECTION_P > 0) turns a fraction of utterances into correction
    examples. An item with mode="correct" (eval, "#corr" splits) always uses correction mode with its manifest "hyp".
    """

    def __init__(self, dataset_items, featurizer, tokenizer, augment=None, wave_augment=None, noiser=None):
        self.dataset_items = dataset_items
        self.featurizer = featurizer
        self.tokenizer = tokenizer
        self.augment = augment
        self.wave_augment = wave_augment
        self.noiser = noiser

    def correction_hypothesis(self, item):
        """Hypothesis text for this utterance's correction prompt, or None for plain transcription."""
        if item.get("mode") == "correct":
            return item["hyp"]
        if item.get("replay") or self.noiser is None or random.random() >= C.CORRECTION_P:
            return None
        if item.get("hyp") and random.random() < C.CORRECTION_REAL_P:
            return item["hyp"]
        if random.random() < C.CORRECTION_CLEAN_P:
            return item["text"]
        return self.noiser.corrupt(item["text"])

    def prompt_ids(self, hypothesis):
        if hypothesis is None:
            return None
        prompt = C.CORRECTION_PROMPT.format(hyp=" " + hypothesis if hypothesis else "")
        return self.tokenizer(prompt, add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.dataset_items)

    def __getitem__(self, index):
        item = self.dataset_items[index]
        # Target transcript: a leading space and a trailing [EOS] token
        target_token_ids = (
            self.tokenizer(" " + item["text"], add_special_tokens=False).input_ids
            + [self.tokenizer.eos_token_id]
        )
        if self.wave_augment is not None:
            features = self.featurizer.from_waveform(self.wave_augment(self.featurizer.load_waveform(item["path"])))
        else:
            features = self.featurizer(item["path"])  # (num_frames, feature_dim), full frame rate
        return {
            "features": self.augment(features) if self.augment else features,
            "target": target_token_ids,
            "text": item["text"],
            "id": item["id"],
            "sec": item["sec"],
            "prompt_ids": self.prompt_ids(self.correction_hypothesis(item)),
        }


def collate_speech_batch(items):
    """
    List of SpeechDataset items -> one batch dict: "features" zero-padded to (batch, max_frames, feature_dim)
    (zero = the MVN mean), "feature_lengths" (batch,), and the per-utterance lists "target", "text", "id", "sec".
    """
    feature_lengths = torch.tensor([item["features"].shape[0] for item in items])
    features = items[0]["features"].new_zeros(len(items), int(feature_lengths.max()), items[0]["features"].shape[1])
    for row, item in enumerate(items):
        features[row, :item["features"].shape[0]] = item["features"]
    batch = {key: [item.get(key) for item in items] for key in ("target", "text", "id", "sec", "prompt_ids")}
    return dict(batch, features=features, feature_lengths=feature_lengths)


# ---------------------------------------------------------------- batching
def replay_epoch_indices(items, epoch, fraction, seed):
    """One full primary pass plus a rotating replay slice; exhaust catalog before reshuffling."""
    primary = [i for i, item in enumerate(items) if not item.get("replay")]
    replay = [i for i, item in enumerate(items) if item.get("replay")]
    if not primary or not replay:
        raise ValueError("Replay mixing requires nonempty primary and replay catalogs")
    count = round(len(primary) * fraction / (1 - fraction))
    selected = []
    start = epoch * count
    while len(selected) < count:
        cycle, offset = divmod(start + len(selected), len(replay))
        order = replay.copy()
        random.Random(seed + cycle).shuffle(order)
        selected.extend(order[offset:offset + count - len(selected)])
    return primary + selected


def create_length_batched_sampler(dataset_items, batch_size, seed):
    """
    Bucket utterances by audio duration to minimize padding overhead:
    shuffle items, sort within chunks of 50 batches, then shuffle the resulting batches.
    """
    rng = random.Random(seed)
    item_indices = list(range(len(dataset_items)))
    rng.shuffle(item_indices)

    chunk_size = batch_size * 50
    batches = []
    for chunk_start in range(0, len(item_indices), chunk_size):
        chunk_indices = item_indices[chunk_start : chunk_start + chunk_size]
        sorted_chunk = sorted(chunk_indices, key=lambda idx: dataset_items[idx]["sec"])
        batches += [
            sorted_chunk[batch_start : batch_start + batch_size]
            for batch_start in range(0, len(sorted_chunk), batch_size)
        ]
    rng.shuffle(batches)
    return batches


def create_token_batched_sampler(dataset_items, sequence_lengths, max_tokens, chunk_size, seed):
    """
    Like create_length_batched_sampler, but each batch holds as many utterances as fit in max_tokens padded
    positions: len(batch) * max(sequence_lengths in batch) <= max_tokens (an utterance longer than max_tokens gets a
    batch of its own). Short utterances then come in big batches and long ones in small batches.
    """
    rng = random.Random(seed)
    item_indices = list(range(len(dataset_items)))
    rng.shuffle(item_indices)

    batches = []
    for chunk_start in range(0, len(item_indices), chunk_size):
        sorted_chunk = sorted(item_indices[chunk_start : chunk_start + chunk_size], key=lambda idx: sequence_lengths[idx])
        batch = []
        for idx in sorted_chunk:  # ascending, so the newest item is always the batch's longest
            if batch and (len(batch) + 1) * sequence_lengths[idx] > max_tokens:
                batches.append(batch)
                batch = []
            batch.append(idx)
        batches.append(batch)
    rng.shuffle(batches)
    return batches


def init_dataloader_worker(_worker_id):
    """Set torch single-threaded inside each DataLoader worker process to prevent CPU oversubscription."""
    torch.set_num_threads(1)


def create_dataloader(speech_dataset, batch_sampler):
    """Create a PyTorch DataLoader configured with multi-worker prefetching."""
    return torch.utils.data.DataLoader(
        speech_dataset,
        batch_sampler=batch_sampler,
        collate_fn=collate_speech_batch,
        num_workers=C.NUM_WORKERS,
        worker_init_fn=init_dataloader_worker,
        persistent_workers=False,
    )
