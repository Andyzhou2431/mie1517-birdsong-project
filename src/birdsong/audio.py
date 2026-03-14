from __future__ import annotations

import random
import wave
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import torch

from .settings import FeatureConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fix_length_np(y: np.ndarray, cfg: FeatureConfig, training: bool = False) -> np.ndarray:
    target = cfg.clip_samples
    if len(y) < target:
        y = np.pad(y, (0, target - len(y)), mode="constant")
    elif len(y) > target:
        if training:
            start = random.randint(0, len(y) - target)
        else:
            start = (len(y) - target) // 2
        y = y[start : start + target]
    return y.astype(np.float32)


def fix_time_bins_np(mel: np.ndarray, cfg: FeatureConfig, training: bool = False) -> np.ndarray:
    target = cfg.time_bins
    frames = mel.shape[1]
    if frames < target:
        mel = np.pad(mel, ((0, 0), (0, target - frames)), mode="constant")
    elif frames > target:
        if training:
            start = random.randint(0, frames - target)
        else:
            start = (frames - target) // 2
        mel = mel[:, start : start + target]
    return mel.astype(np.float32)


def normalize_db(mel_db: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    mel_db = np.clip(mel_db, -cfg.top_db, 0.0)
    return mel_db / (cfg.top_db / 2.0) + 1.0


def denormalize_db(mel_norm: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    return (mel_norm - 1.0) * (cfg.top_db / 2.0)


def waveform_to_logmel(y: np.ndarray, cfg: FeatureConfig, training: bool = False) -> np.ndarray:
    mel_power = librosa.feature.melspectrogram(
        y=y,
        sr=cfg.sample_rate,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=cfg.fmax,
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel_power, ref=np.max)
    mel_norm = normalize_db(mel_db, cfg)
    mel_norm = fix_time_bins_np(mel_norm, cfg, training=training)
    return mel_norm.astype(np.float32)


def load_audio(path: Path, cfg: FeatureConfig, training: bool = False) -> np.ndarray:
    y, _ = librosa.load(path, sr=cfg.sample_rate, mono=True)
    return fix_length_np(y, cfg, training=training)


def mel_to_audio(mel_norm: np.ndarray | torch.Tensor, cfg: FeatureConfig, n_iter: int | None = None) -> np.ndarray:
    if isinstance(mel_norm, torch.Tensor):
        mel_norm = mel_norm.detach().cpu().float().numpy()
    if mel_norm.ndim == 3:
        mel_norm = mel_norm.squeeze(0)
    mel_db = denormalize_db(mel_norm, cfg)
    mel_power = librosa.db_to_power(mel_db)
    y_hat = librosa.feature.inverse.mel_to_audio(
        mel_power,
        sr=cfg.sample_rate,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        fmin=cfg.fmin,
        fmax=cfg.fmax,
        power=2.0,
        n_iter=n_iter or cfg.griffin_lim_iters,
    )
    return y_hat.astype(np.float32)


def save_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def save_spectrogram_figure(path: Path, mel_norm: np.ndarray | torch.Tensor, cfg: FeatureConfig, title: str) -> None:
    if isinstance(mel_norm, torch.Tensor):
        mel_norm = mel_norm.detach().cpu().float().numpy()
    if mel_norm.ndim == 3:
        mel_norm = mel_norm.squeeze(0)
    mel_db = denormalize_db(mel_norm, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    image = librosa.display.specshow(
        mel_db,
        sr=cfg.sample_rate,
        hop_length=cfg.hop_length,
        x_axis="time",
        y_axis="mel",
        fmax=cfg.fmax,
        ax=ax,
    )
    ax.set_title(title)
    fig.colorbar(image, ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
