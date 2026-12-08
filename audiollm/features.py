"""
Featurizer: waveform -> MVN-normalised frame-level features (num_frames, feature_dim) at SR / HOP frames per second.

Features stay at the full frame rate; grouping frames into tokens is the projector's job (audiollm/projectors/).
"""
import functools
import gc
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from audiollm import config as C
from audiollm.data import load_split, unweighted_split


@functools.lru_cache(maxsize=None)
def build_htk_mel_filterbank(sr, n_fft, n_mels):
    """
    Construct an HTK-style triangular mel filterbank matrix.

    Returns:
        torch.Tensor: Filterbank weights of shape (n_mels, n_fft // 2 + 1), e.g. (80, 201).
    """
    hz_to_mel = lambda freq_hz: 2595.0 * np.log10(1.0 + freq_hz / 700.0)
    mel_to_hz = lambda mel_val: 700.0 * (10.0 ** (mel_val / 2595.0) - 1.0)

    # Linearly spaced points in mel scale converted back to Hz
    mel_bin_frequencies_hz = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(sr / 2), n_mels + 2))
    fft_frequencies_hz = np.fft.rfftfreq(n_fft, 1.0 / sr)

    filterbank_weights = np.zeros((n_mels, len(fft_frequencies_hz)))
    for mel_idx in range(n_mels):
        left_hz = mel_bin_frequencies_hz[mel_idx]
        center_hz = mel_bin_frequencies_hz[mel_idx + 1]
        right_hz = mel_bin_frequencies_hz[mel_idx + 2]
        # Triangular filter response
        filterbank_weights[mel_idx] = np.maximum(
            0.0,
            np.minimum(
                (fft_frequencies_hz - left_hz) / (center_hz - left_hz),
                (right_hz - fft_frequencies_hz) / (right_hz - center_hz),
            ),
        )
    return torch.tensor(filterbank_weights, dtype=torch.float32)


@functools.lru_cache(maxsize=None)
def stft_window(n_fft):
    return torch.hann_window(n_fft)


def log_mel_from_waveform(waveform):
    """(num_samples,) float32 mono waveform at SR -> (num_frames, N_MELS) log mel-spectrogram."""
    # Short-Time Fourier Transform (STFT) -> Power Spectrogram
    stft_complex = torch.stft(
        torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32)),
        n_fft=C.N_FFT,
        hop_length=C.HOP,
        window=stft_window(C.N_FFT),
        return_complex=True,
    )
    power_spectrogram = stft_complex.abs() ** 2

    # Project power spectrogram onto mel filterbank bins and compute log
    mel_energies = build_htk_mel_filterbank(C.SR, C.N_FFT, C.N_MELS) @ power_spectrogram
    log_mel = torch.log(mel_energies + 1e-6).T  # Transpose to shape (num_frames, N_MELS)
    return log_mel


def read_audio_waveform(audio_filepath, max_retries=6, retry_delay=0.25):
    """Load an SR mono float32 waveform, retrying transient libsndfile/OS read errors."""
    last_error = None
    for attempt in range(max_retries):
        try:
            waveform, sample_rate = sf.read(audio_filepath, dtype="float32")
            assert sample_rate == C.SR, f"Expected sample rate {C.SR}, but got {sample_rate} for {audio_filepath}"
            return waveform
        except (sf.LibsndfileError, OSError) as err:
            last_error = err
            if attempt + 1 < max_retries:
                delay = retry_delay * (2 ** attempt)
                print(
                    f"[warn] audio read failed for {audio_filepath} ({err}); "
                    f"retrying in {delay:.2f}s ({attempt + 1}/{max_retries - 1})",
                    file=sys.stderr,
                    flush=True,
                )
                gc.collect()
                time.sleep(delay)
    raise RuntimeError(
        f"Failed to read audio file {audio_filepath} after {max_retries} attempts: {last_error}"
    ) from last_error


def extract_log_mel_spectrogram(audio_filepath):
    """Load an SR audio file -> (num_frames, N_MELS) log mel-spectrogram."""
    return log_mel_from_waveform(read_audio_waveform(audio_filepath))


def mvn_split():
    """Split spec whose MVN stats are used: MVN_SPLIT, else TRAIN_SPLIT without "*K" weights."""
    return C.MVN_SPLIT or unweighted_split(C.TRAIN_SPLIT)


def mvn_cache_path():
    """MVN stats depend on the split, sample size and every feature-extraction knob, so all of them are in the name."""
    return Path(C.DATA, f"mvn_{mvn_split().replace('/', '-')}_n{C.MVN_N}_sr{C.SR}_fft{C.N_FFT}_hop{C.HOP}_mel{C.N_MELS}.pt")


def compute_or_load_mvn_stats(dataset_items):
    """
    Compute global Mean-Variance Normalization (MVN) statistics over a sample of train utterances.
    If MVN_PATH is set, loads that locked stats file directly. Otherwise caches the resulting mean and std vectors
    in mvn_cache_path(). dataset_items is only used when mvn_split() is the (unweighted) TRAIN_SPLIT (or when
    TRAIN_MANIFEST is set); otherwise the MVN split is loaded.

    Returns:
        dict: {"mean": torch.Tensor(N_MELS,), "std": torch.Tensor(N_MELS,)}
    """
    if C.MVN_PATH:
        mvn_path = Path(C.MVN_PATH)
        if not mvn_path.exists():
            raise FileNotFoundError(f"MVN_PATH not found: {mvn_path}")
        return torch.load(mvn_path, map_location="cpu", weights_only=True)
    cache_filepath = mvn_cache_path()
    if cache_filepath.exists():
        return torch.load(cache_filepath)
    if not C.TRAIN_MANIFEST and mvn_split() != C.TRAIN_SPLIT:
        dataset_items = [item for item in load_split(mvn_split()) if C.MIN_TRAIN_SEC <= item["sec"] <= C.MAX_TRAIN_SEC]

    deterministic_rng = random.Random(C.SEED)
    sampled_items = deterministic_rng.sample(dataset_items, min(C.MVN_N, len(dataset_items)))
    concatenated_mel_features = torch.cat(
        [extract_log_mel_spectrogram(item["path"]) for item in sampled_items]
    )
    mvn_stats = {
        "mean": concatenated_mel_features.mean(dim=0),
        "std": concatenated_mel_features.std(dim=0),
    }
    torch.save(mvn_stats, cache_filepath)
    return mvn_stats


def load_run_mvn_stats(run_dir):
    """A run's MVN stats: runs/<id>/mvn.pt (saved since 2026-10-28, travels with the run), else MVN_PATH or the data/ cache."""
    run_copy = Path(run_dir, "mvn.pt")
    if run_copy.exists():
        return torch.load(run_copy)
    if C.MVN_PATH:
        return torch.load(C.MVN_PATH, map_location="cpu", weights_only=True)
    return torch.load(mvn_cache_path())


class LogMelFeaturizer:
    """
    MVN-normalised 80-d HTK log-mel at 100 Hz (SR, N_FFT, HOP, N_MELS). The single featurizer for now; a new one
    (another mel count, raw waveform patches, ...) implements the same three members.
    """

    def __init__(self, mvn_stats):
        self.mvn_stats = mvn_stats
        self.feature_dim = C.N_MELS
        self.frame_rate = C.SR / C.HOP  # frames per second

    def from_waveform(self, waveform):
        return (log_mel_from_waveform(waveform) - self.mvn_stats["mean"]) / self.mvn_stats["std"]

    @staticmethod
    def load_waveform(audio_filepath):
        return read_audio_waveform(audio_filepath)

    def __call__(self, audio_filepath):
        """(num_frames, feature_dim) normalised features of one audio file."""
        return (extract_log_mel_spectrogram(audio_filepath) - self.mvn_stats["mean"]) / self.mvn_stats["std"]


class SpecAugment:
    """
    Frequency + time masking on (num_frames, feature_dim) normalised features (no time warping). Masked bins become 0,
    the MVN mean. Runs inside DataLoader workers, whose torch RNGs PyTorch seeds differently per worker and epoch.
    """

    def __init__(self, freq_masks, freq_width, time_masks, time_width, max_time_ratio):
        self.freq_masks, self.freq_width = freq_masks, freq_width
        self.time_masks, self.time_width, self.max_time_ratio = time_masks, time_width, max_time_ratio

    @classmethod
    def from_config(cls):
        """SpecAugment from the SPECAUG_* config, or None when both mask counts are 0."""
        if not (C.SPECAUG_FREQ_MASKS or C.SPECAUG_TIME_MASKS):
            return None
        return cls(C.SPECAUG_FREQ_MASKS, C.SPECAUG_FREQ_WIDTH, C.SPECAUG_TIME_MASKS, C.SPECAUG_TIME_WIDTH,
                   C.SPECAUG_MAX_TIME_RATIO)

    def __repr__(self):
        return (f"SpecAugment({self.freq_masks} freq masks <= {self.freq_width} bins, {self.time_masks} time masks "
                f"<= min({self.time_width} frames, {self.max_time_ratio:g} x utt))")

    @staticmethod
    def _mask(features, dim, num_masks, max_width):
        size = features.shape[dim]
        for _ in range(num_masks):
            width = int(torch.randint(0, min(max_width, size) + 1, ()))
            start = int(torch.randint(0, size - width + 1, ()))
            features.narrow(dim, start, width).zero_()

    def __call__(self, features):
        features = features.clone()
        self._mask(features, 1, self.freq_masks, self.freq_width)
        self._mask(features, 0, self.time_masks, min(self.time_width, int(self.max_time_ratio * features.shape[0])))
        return features


class WaveAugment:
    """
    Waveform-level train augmentation, applied before the log-mel (so it runs in DataLoader workers):
    speed perturbation (WAVE_SPEEDS, resampled with linear interpolation; pitch moves with speed, Kaldi-style),
    additive noise from a memory-mapped NOISE_BANK crop at an SNR drawn from NOISE_SNR with probability NOISE_P,
    and a random gain of +-GAIN_DB dB. Randomness comes from torch's RNG (seeded per worker by the DataLoader).
    """

    def __init__(self, speeds, noise_bank, noise_p, snr_range, gain_db):
        self.speeds, self.noise_bank_path, self.noise_p = speeds, noise_bank, noise_p
        self.snr_lo, self.snr_hi = snr_range
        self.gain_db = gain_db
        self._bank = None

    @classmethod
    def from_config(cls):
        speeds = [float(s) for s in C.WAVE_SPEEDS.split(",") if s.strip()]
        noise_p = C.NOISE_P if C.NOISE_BANK else 0.0
        if not (any(s != 1.0 for s in speeds) or noise_p > 0 or C.GAIN_DB > 0):
            return None
        snr = tuple(float(x) for x in C.NOISE_SNR.split(","))
        return cls(speeds, C.NOISE_BANK, noise_p, snr, C.GAIN_DB)

    def __repr__(self):
        return (f"WaveAugment(speeds {self.speeds or [1.0]}, noise p {self.noise_p:g} at SNR {self.snr_lo:g}-{self.snr_hi:g} dB"
                f" from {self.noise_bank_path or '-'}, gain +-{self.gain_db:g} dB)")

    def bank(self):
        if self._bank is None:
            self._bank = np.load(self.noise_bank_path, mmap_mode="r")
        return self._bank

    def __call__(self, waveform):
        wav = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32))
        if self.speeds:
            speed = self.speeds[int(torch.randint(len(self.speeds), ()))]
            if speed != 1.0 and wav.numel() > 1:
                new_len = max(1, int(round(wav.numel() / speed)))
                wav = torch.nn.functional.interpolate(wav[None, None], size=new_len, mode="linear",
                                                      align_corners=False)[0, 0]
        if self.noise_p > 0 and float(torch.rand(())) < self.noise_p:
            bank = self.bank()
            n = wav.numel()
            if len(bank) > n:
                start = int(torch.randint(len(bank) - n, ()))
                noise = torch.from_numpy(np.asarray(bank[start:start + n], dtype=np.float32))
                snr_db = self.snr_lo + (self.snr_hi - self.snr_lo) * float(torch.rand(()))
                p_sig = wav.pow(2).mean().clamp_min(1e-10)
                p_noise = noise.pow(2).mean().clamp_min(1e-10)
                wav = wav + noise * torch.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10)))
        if self.gain_db > 0:
            wav = wav * 10 ** ((float(torch.rand(())) * 2 - 1) * self.gain_db / 20)
        return wav.numpy()
