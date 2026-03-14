from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from birdsong.audio import save_spectrogram_figure, set_seed
from birdsong.data import build_dataloader, load_label_mapping, validate_split_integrity
from birdsong.diffusion import DiffusionScheduler
from birdsong.model import ConditionalUNet
from birdsong.paths import ARTIFACTS_DIR, ensure_dir
from birdsong.settings import AugmentationConfig, FeatureConfig, ModelConfig, TrainingConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a conditional diffusion model for bird-song spectrograms.")
    parser.add_argument("--run-name", default="conditional_diffusion")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--diffusion-timesteps", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-subset", type=int, default=None)
    parser.add_argument("--val-subset", type=int, default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--disable-conditioning", action="store_true")
    parser.add_argument("--enable-augment", action="store_true")
    parser.add_argument("--disable-amp", action="store_true")
    parser.add_argument("--label-drop-prob", type=float, default=0.1)
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def save_history(history: list[dict[str, float]], out_dir: Path) -> None:
    csv_path = out_dir / "history.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([row["epoch"] for row in history], [row["train_loss"] for row in history], label="train")
    ax.plot([row["epoch"] for row in history], [row["val_loss"] for row in history], label="val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Diffusion Training Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "history.png", dpi=150)
    plt.close(fig)


def evaluate_epoch(model, scheduler, loader, device, use_amp: bool) -> float:
    model.eval()
    total = 0.0
    batches = 0
    with torch.no_grad():
        for batch in loader:
            x0 = batch["mel"].to(device)
            labels = batch["label_idx"].to(device) if model.cfg.use_conditioning else None
            noise = torch.randn_like(x0)
            timesteps = scheduler.sample_timesteps(x0.shape[0], device)
            noisy = scheduler.q_sample(x0, timesteps, noise=noise)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                pred = model(noisy, timesteps, labels)
                total += float(F.mse_loss(pred, noise).item())
            batches += 1
    return total / max(batches, 1)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)
    torch.set_float32_matmul_precision("high")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    label_to_idx, idx_to_label = load_label_mapping()
    split_report = validate_split_integrity()

    feature_cfg = FeatureConfig()
    model_cfg = ModelConfig(num_classes=len(label_to_idx), use_conditioning=not args.disable_conditioning)
    if model_cfg.use_conditioning:
        model_cfg.label_vocab_size = len(label_to_idx) + 1
    training_cfg = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        diffusion_timesteps=args.diffusion_timesteps,
        label_drop_prob=args.label_drop_prob,
        seed=args.seed,
        device=str(device),
        train_subset=args.train_subset,
        val_subset=args.val_subset,
    )
    augment_cfg = AugmentationConfig(enabled=args.enable_augment)

    run_dir = ensure_dir(ARTIFACTS_DIR / "checkpoints" / args.run_name)
    preview_dir = ensure_dir(run_dir / "preview")
    ensure_dir(ARTIFACTS_DIR / "generated_audio" / args.run_name)
    ensure_dir(ARTIFACTS_DIR / "eval" / args.run_name)

    train_ds, train_loader = build_dataloader(
        split="train",
        feature_cfg=feature_cfg,
        batch_size=training_cfg.batch_size,
        num_workers=training_cfg.num_workers,
        training=True,
        subset_size=training_cfg.train_subset,
        seed=training_cfg.seed,
        augment_cfg=augment_cfg,
    )
    _, val_loader = build_dataloader(
        split="val",
        feature_cfg=feature_cfg,
        batch_size=training_cfg.batch_size,
        num_workers=training_cfg.num_workers,
        training=False,
        subset_size=training_cfg.val_subset,
        seed=training_cfg.seed,
    )

    model = ConditionalUNet(model_cfg).to(device)
    scheduler = DiffusionScheduler(timesteps=training_cfg.diffusion_timesteps).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training_cfg.learning_rate, weight_decay=training_cfg.weight_decay)
    use_amp = device.type == "cuda" and not args.disable_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_val = float("inf")
    history: list[dict[str, float]] = []
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val = float(checkpoint.get("best_val_loss", best_val))
        history = checkpoint.get("history", [])

    for epoch in range(start_epoch, training_cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        batches = 0
        for batch in train_loader:
            x0 = batch["mel"].to(device)
            labels = batch["label_idx"].to(device) if model_cfg.use_conditioning else None
            if labels is not None and training_cfg.label_drop_prob > 0 and model.null_label_idx is not None:
                drop_mask = torch.rand(labels.shape, device=device) < training_cfg.label_drop_prob
                labels = labels.clone()
                labels[drop_mask] = model.null_label_idx
            noise = torch.randn_like(x0)
            timesteps = scheduler.sample_timesteps(x0.shape[0], device)
            noisy = scheduler.q_sample(x0, timesteps, noise=noise)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                pred = model(noisy, timesteps, labels)
                loss = F.mse_loss(pred, noise)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), training_cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
            batches += 1

        val_loss = evaluate_epoch(model, scheduler, val_loader, device, use_amp)
        history.append({"epoch": epoch, "train_loss": running_loss / max(batches, 1), "val_loss": val_loss})

        sample_batch = next(iter(val_loader))
        save_spectrogram_figure(
            preview_dir / f"val_example_epoch_{epoch:03d}.png",
            sample_batch["mel"][0],
            feature_cfg,
            title=f"Validation Feature Example Epoch {epoch}",
        )

        checkpoint_payload = {
            "epoch": epoch,
            "run_name": args.run_name,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "model_config": model_cfg.to_dict(),
            "feature_config": feature_cfg.to_dict(),
            "training_config": training_cfg.to_dict(),
            "label_to_idx": label_to_idx,
            "idx_to_label": {str(k): v for k, v in idx_to_label.items()},
            "history": history,
            "best_val_loss": best_val,
            "split_report": split_report,
        }
        torch.save(checkpoint_payload, run_dir / "last.pt")
        if val_loss < best_val:
            best_val = val_loss
            checkpoint_payload["best_val_loss"] = best_val
            torch.save(checkpoint_payload, run_dir / "best.pt")

    save_history(history, run_dir)
    (run_dir / "training_config.json").write_text(
        json.dumps(
            {
                "feature_config": feature_cfg.to_dict(),
                "model_config": model_cfg.to_dict(),
                "training_config": training_cfg.to_dict(),
                "augmentation_config": augment_cfg.to_dict(),
                "split_report": split_report,
                "train_size": len(train_ds),
                "use_amp": use_amp,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
