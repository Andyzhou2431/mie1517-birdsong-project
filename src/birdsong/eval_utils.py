from __future__ import annotations

import csv
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .audio import save_spectrogram_figure, save_wav
from .data import build_dataloader, build_inference_example
from .paths import ARTIFACTS_DIR, ensure_dir
from .settings import EvalConfig, FeatureConfig


class SpectrogramClassifier(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x).flatten(1))


def accuracy(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    return float((predictions.argmax(dim=1) == targets).float().mean().item())


def train_classifier(
    feature_cfg: FeatureConfig,
    eval_cfg: EvalConfig,
    num_classes: int,
    device: torch.device,
) -> tuple[SpectrogramClassifier, list[dict[str, float]]]:
    _, train_loader = build_dataloader(
        split="train",
        feature_cfg=feature_cfg,
        batch_size=eval_cfg.classifier_batch_size,
        num_workers=eval_cfg.classifier_num_workers,
        training=True,
        subset_size=eval_cfg.classifier_train_subset,
        seed=eval_cfg.seed,
    )
    _, val_loader = build_dataloader(
        split="val",
        feature_cfg=feature_cfg,
        batch_size=eval_cfg.classifier_batch_size,
        num_workers=eval_cfg.classifier_num_workers,
        training=False,
        subset_size=eval_cfg.classifier_val_subset,
        seed=eval_cfg.seed,
    )
    model = SpectrogramClassifier(num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=eval_cfg.classifier_learning_rate,
        weight_decay=eval_cfg.classifier_weight_decay,
    )
    history: list[dict[str, float]] = []
    for epoch in range(1, eval_cfg.classifier_epochs + 1):
        model.train()
        total_loss = 0.0
        total_acc = 0.0
        total_batches = 0
        for batch in train_loader:
            x = batch["mel"].to(device)
            y = batch["label_idx"].to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            total_acc += accuracy(logits.detach(), y)
            total_batches += 1
        val_metrics = evaluate_classifier(model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(total_batches, 1),
                "train_acc": total_acc / max(total_batches, 1),
                "val_loss": val_metrics["loss"],
                "val_acc": val_metrics["accuracy"],
            }
        )
    return model, history


def evaluate_classifier(model: SpectrogramClassifier, loader, device: torch.device) -> dict[str, float | list[list[int]]]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    total_batches = 0
    all_preds: list[int] = []
    all_targets: list[int] = []
    with torch.no_grad():
        for batch in loader:
            x = batch["mel"].to(device)
            y = batch["label_idx"].to(device)
            logits = model(x)
            total_loss += float(F.cross_entropy(logits, y).item())
            total_acc += accuracy(logits, y)
            total_batches += 1
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_targets.extend(y.cpu().tolist())
    num_classes = max(max(all_targets, default=0), max(all_preds, default=0)) + 1
    confusion = np.zeros((num_classes, num_classes), dtype=int)
    for target, pred in zip(all_targets, all_preds):
        confusion[target, pred] += 1
    return {
        "loss": total_loss / max(total_batches, 1),
        "accuracy": total_acc / max(total_batches, 1),
        "confusion_matrix": confusion.tolist(),
    }


def plot_classifier_history(history: list[dict[str, float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="val")
    axes[0].set_title("Classifier Loss")
    axes[0].legend()
    axes[1].plot(epochs, [row["train_acc"] for row in history], label="train")
    axes[1].plot(epochs, [row["val_acc"] for row in history], label="val")
    axes[1].set_title("Classifier Accuracy")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(confusion_matrix: list[list[int]], labels: list[str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.array(confusion_matrix)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Classifier Confusion Matrix")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_generated_consistency(
    model: SpectrogramClassifier,
    generated_metadata: Path,
    label_to_idx: dict[str, int],
    device: torch.device,
) -> dict[str, float | list[dict[str, str | int]]]:
    df = pd.read_csv(generated_metadata)
    details: list[dict[str, str | int]] = []
    correct = 0
    with torch.no_grad():
        for row in df.itertuples(index=False):
            mel_arr = np.load(row.npy_path).astype(np.float32)
            mel = torch.from_numpy(mel_arr)
            if mel.ndim == 2:
                mel = mel.unsqueeze(0).unsqueeze(0)
            elif mel.ndim == 3:
                mel = mel.unsqueeze(0)
            else:
                raise ValueError(f"Unexpected generated sample shape: {mel_arr.shape}")
            mel = mel.to(device)
            logits = model(mel)
            pred_idx = int(logits.argmax(dim=1).item())
            expected_idx = int(label_to_idx[row.species_label])
            correct += int(pred_idx == expected_idx)
            details.append(
                {
                    "species_label": row.species_label,
                    "predicted_label_idx": pred_idx,
                    "expected_label_idx": expected_idx,
                    "wav_path": row.wav_path,
                }
            )
    return {"generated_target_accuracy": correct / max(len(df), 1), "generated_details": details}


def create_listening_test_bundle(
    feature_cfg: FeatureConfig,
    generated_metadata: Path,
    output_dir: Path,
    bundle_size: int,
    seed: int,
) -> dict[str, str | int]:
    ensure_dir(output_dir)
    generated = pd.read_csv(generated_metadata)
    fake_count = bundle_size // 2
    real_count = bundle_size - fake_count
    fake_rows = generated.sample(n=min(fake_count, len(generated)), random_state=seed).to_dict("records")
    real_rows = pd.read_csv(ARTIFACTS_DIR / "test.csv").sample(
        n=min(real_count, len(pd.read_csv(ARTIFACTS_DIR / "test.csv"))),
        random_state=seed,
    ).to_dict("records")

    answer_key_rows: list[dict[str, str | int]] = []
    for index, row in enumerate(real_rows):
        example = build_inference_example(row["filepath"], feature_cfg)
        wav_path = output_dir / f"listen_real_{index:02d}.wav"
        png_path = output_dir / f"listen_real_{index:02d}.png"
        save_wav(wav_path, example["waveform"], feature_cfg.sample_rate)
        save_spectrogram_figure(png_path, example["mel"], feature_cfg, title=f"Real: {row['species_label']}")
        answer_key_rows.append(
            {
                "clip_id": f"clip_{index:02d}",
                "truth": "real",
                "species_label": row["species_label"],
                "wav_path": str(wav_path),
                "png_path": str(png_path),
            }
        )

    offset = len(answer_key_rows)
    for fake_index, row in enumerate(fake_rows):
        clip_id = offset + fake_index
        answer_key_rows.append(
            {
                "clip_id": f"clip_{clip_id:02d}",
                "truth": "generated",
                "species_label": row["species_label"],
                "wav_path": row["wav_path"],
                "png_path": row["png_path"],
            }
        )

    rng = random.Random(seed)
    rng.shuffle(answer_key_rows)
    manifest_rows = [
        {
            "clip_id": row["clip_id"],
            "wav_path": row["wav_path"],
            "png_path": row["png_path"],
            "rater_guess": "",
            "rater_notes": "",
        }
        for row in answer_key_rows
    ]

    manifest_path = output_dir / "listening_test_manifest.csv"
    answer_key_path = output_dir / "listening_test_answer_key.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)
    with answer_key_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(answer_key_rows[0].keys()))
        writer.writeheader()
        writer.writerows(answer_key_rows)
    return {
        "manifest_path": str(manifest_path),
        "answer_key_path": str(answer_key_path),
        "bundle_size": len(manifest_rows),
    }
