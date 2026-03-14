from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from .audio import mel_to_audio, save_spectrogram_figure, save_wav
from .diffusion import DiffusionScheduler
from .model import ConditionalUNet
from .paths import ensure_dir
from .settings import FeatureConfig, ModelConfig


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[ConditionalUNet, DiffusionScheduler, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_cfg = ModelConfig(**checkpoint["model_config"])
    feature_cfg = FeatureConfig(**checkpoint["feature_config"])
    scheduler = DiffusionScheduler(timesteps=int(checkpoint["training_config"]["diffusion_timesteps"]))
    model = ConditionalUNet(model_cfg).to(device)
    model.load_state_dict(checkpoint["model_state"])
    scheduler = scheduler.to(device)
    meta = {
        "feature_config": feature_cfg,
        "model_config": model_cfg,
        "label_to_idx": checkpoint["label_to_idx"],
        "idx_to_label": {int(k): v for k, v in checkpoint["idx_to_label"].items()},
        "run_name": checkpoint["run_name"],
        "training_config": checkpoint["training_config"],
    }
    return model, scheduler, meta


@torch.no_grad()
def generate_samples(
    model: ConditionalUNet,
    scheduler: DiffusionScheduler,
    labels: torch.Tensor,
    feature_cfg: FeatureConfig,
    device: torch.device,
    num_samples: int,
    seed: int | None = None,
    guidance_scale: float = 1.0,
) -> torch.Tensor:
    labels = labels.to(device)
    shape = (num_samples, 1, feature_cfg.n_mels, feature_cfg.time_bins)
    return scheduler.sample_loop(
        model,
        shape=shape,
        device=device,
        labels=labels,
        seed=seed,
        guidance_scale=guidance_scale,
        null_label_idx=model.null_label_idx,
    )


def export_generated_batch(
    mels: torch.Tensor,
    labels: list[str],
    output_dir: Path,
    feature_cfg: FeatureConfig,
    seed: int,
) -> Path:
    ensure_dir(output_dir)
    metadata_path = output_dir / "metadata.csv"
    rows: list[dict[str, str | int]] = []
    for idx, mel in enumerate(mels):
        label = labels[idx]
        stem = f"{idx:03d}_{label.replace(' ', '_').replace('/', '_')}"
        npy_path = output_dir / f"{stem}.npy"
        png_path = output_dir / f"{stem}.png"
        wav_path = output_dir / f"{stem}.wav"
        np.save(npy_path, mel.detach().cpu().numpy().astype(np.float32))
        save_spectrogram_figure(png_path, mel, feature_cfg, title=f"Generated: {label}")
        audio = mel_to_audio(mel, feature_cfg)
        save_wav(wav_path, audio, feature_cfg.sample_rate)
        rows.append(
            {
                "sample_index": idx,
                "species_label": label,
                "npy_path": str(npy_path),
                "png_path": str(png_path),
                "wav_path": str(wav_path),
                "seed": seed,
            }
        )
    with metadata_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return metadata_path


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
