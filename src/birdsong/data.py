from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .audio import load_audio, waveform_to_logmel
from .paths import ARTIFACTS_DIR, FEATURE_CACHE_DIR, RAW_WAV_DIR, ensure_dir
from .settings import AugmentationConfig, FeatureConfig


def load_label_mapping() -> tuple[dict[str, int], dict[int, str]]:
    mapping = json.loads((ARTIFACTS_DIR / "label2idx.json").read_text(encoding="utf-8"))
    idx_to_label = {idx: label for label, idx in mapping.items()}
    return mapping, idx_to_label


def resolve_audio_path(raw_path: str | Path) -> Path:
    candidate = Path(str(raw_path))
    if candidate.exists():
        return candidate
    filename = candidate.name
    fallback = RAW_WAV_DIR / filename
    if fallback.exists():
        return fallback
    if "wavfiles" in candidate.parts:
        return RAW_WAV_DIR / filename
    raise FileNotFoundError(f"Could not resolve audio path for {raw_path}")


def load_split_dataframe(split: str) -> pd.DataFrame:
    path = ARTIFACTS_DIR / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing split table: {path}")
    df = pd.read_csv(path)
    if "split" not in df.columns:
        df["split"] = split
    return df


def validate_split_integrity() -> dict[str, int]:
    counts: dict[str, int] = {}
    seen_ids: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        df = load_split_dataframe(split)
        counts[split] = int(len(df))
        seen_ids[split] = set(df["recording_id"].astype(str))
    counts["overlap_train_val"] = len(seen_ids["train"] & seen_ids["val"])
    counts["overlap_train_test"] = len(seen_ids["train"] & seen_ids["test"])
    counts["overlap_val_test"] = len(seen_ids["val"] & seen_ids["test"])
    return counts


def _stable_cache_path(split: str, audio_path: Path, cache_root: Path) -> Path:
    key = hashlib.md5(str(audio_path).encode("utf-8")).hexdigest()[:12]
    return cache_root / split / f"{audio_path.stem}_{key}.npy"


def _apply_feature_augmentation(feature: np.ndarray, cfg: AugmentationConfig) -> np.ndarray:
    if not cfg.enabled:
        return feature
    out = feature.copy()
    if cfg.gain_jitter > 0:
        out = np.clip(out + np.random.uniform(-cfg.gain_jitter, cfg.gain_jitter), -1.0, 1.0)
    if cfg.noise_std > 0:
        noise = np.random.normal(0.0, cfg.noise_std, size=out.shape).astype(np.float32)
        out = np.clip(out + noise, -1.0, 1.0)
    if cfg.max_time_mask_width > 0:
        width = np.random.randint(0, cfg.max_time_mask_width + 1)
        if width > 0 and width < out.shape[1]:
            start = np.random.randint(0, out.shape[1] - width)
            out[:, start : start + width] = 0.0
    return out.astype(np.float32)


class BirdSpectrogramDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        feature_cfg: FeatureConfig,
        split: str,
        training: bool = False,
        subset_size: int | None = None,
        seed: int = 42,
        cache_root: Path | None = None,
        augment_cfg: AugmentationConfig | None = None,
    ) -> None:
        self.df = df.copy().reset_index(drop=True)
        if subset_size is not None and subset_size < len(self.df):
            if training:
                self.df = self.df.sample(n=subset_size, random_state=seed).reset_index(drop=True)
            else:
                self.df = self.df.head(subset_size).reset_index(drop=True)
        self.feature_cfg = feature_cfg
        self.split = split
        self.training = training
        self.cache_root = ensure_dir(cache_root or FEATURE_CACHE_DIR)
        self.augment_cfg = augment_cfg or AugmentationConfig(enabled=False)

    def __len__(self) -> int:
        return len(self.df)

    def _load_feature(self, row: pd.Series) -> tuple[np.ndarray, Path, Path]:
        audio_path = resolve_audio_path(row["filepath"])
        cache_path = _stable_cache_path(self.split, audio_path, self.cache_root)
        ensure_dir(cache_path.parent)
        if cache_path.exists():
            mel = np.load(cache_path).astype(np.float32)
        else:
            waveform = load_audio(audio_path, self.feature_cfg, training=False)
            mel = waveform_to_logmel(waveform, self.feature_cfg, training=False)
            np.save(cache_path, mel.astype(np.float16))
        return mel, audio_path, cache_path

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int | str]:
        row = self.df.iloc[index]
        mel, audio_path, cache_path = self._load_feature(row)
        if self.training:
            mel = _apply_feature_augmentation(mel, self.augment_cfg)
        return {
            "mel": torch.from_numpy(mel).unsqueeze(0),
            "label_idx": torch.tensor(int(row["label_idx"]), dtype=torch.long),
            "species_label": str(row["species_label"]),
            "filepath": str(audio_path),
            "cache_path": str(cache_path),
        }


def build_dataloader(
    split: str,
    feature_cfg: FeatureConfig,
    batch_size: int,
    num_workers: int,
    training: bool,
    subset_size: int | None = None,
    seed: int = 42,
    augment_cfg: AugmentationConfig | None = None,
) -> tuple[BirdSpectrogramDataset, DataLoader]:
    dataset = BirdSpectrogramDataset(
        df=load_split_dataframe(split),
        feature_cfg=feature_cfg,
        split=split,
        training=training,
        subset_size=subset_size,
        seed=seed,
        augment_cfg=augment_cfg,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return dataset, loader


def build_inference_example(audio_path: str | Path, feature_cfg: FeatureConfig) -> dict[str, np.ndarray | str]:
    resolved = resolve_audio_path(audio_path)
    waveform = load_audio(resolved, feature_cfg, training=False)
    mel = waveform_to_logmel(waveform, feature_cfg, training=False)
    return {"filepath": str(resolved), "waveform": waveform, "mel": mel}
