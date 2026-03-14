from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from birdsong.data import build_dataloader
from birdsong.eval_utils import (
    create_listening_test_bundle,
    evaluate_classifier,
    evaluate_generated_consistency,
    plot_classifier_history,
    plot_confusion_matrix,
    train_classifier,
)
from birdsong.inference import export_generated_batch, generate_samples, load_checkpoint, save_json
from birdsong.paths import ARTIFACTS_DIR, ensure_dir
from birdsong.settings import EvalConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train evaluation probe and package bird-song results.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--classifier-epochs", type=int, default=6)
    parser.add_argument("--classifier-train-subset", type=int, default=None)
    parser.add_argument("--classifier-val-subset", type=int, default=None)
    parser.add_argument("--classifier-test-subset", type=int, default=None)
    parser.add_argument("--generated-samples-per-class", type=int, default=4)
    parser.add_argument("--listening-test-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--guidance-scale", type=float, default=2.5)
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    model, scheduler, meta = load_checkpoint(Path(args.checkpoint), device)
    model.eval()
    eval_cfg = EvalConfig(
        classifier_epochs=args.classifier_epochs,
        classifier_train_subset=args.classifier_train_subset,
        classifier_val_subset=args.classifier_val_subset,
        classifier_test_subset=args.classifier_test_subset,
        generated_samples_per_class=args.generated_samples_per_class,
        listening_test_size=args.listening_test_size,
        seed=args.seed,
        device=str(device),
    )

    run_dir = ensure_dir(ARTIFACTS_DIR / "eval" / meta["run_name"])
    generated_eval_dir = ensure_dir(run_dir / "generated_samples")
    labels_sorted = [meta["idx_to_label"][idx] for idx in sorted(meta["idx_to_label"].keys())]

    classifier, classifier_history = train_classifier(
        feature_cfg=meta["feature_config"],
        eval_cfg=eval_cfg,
        num_classes=len(labels_sorted),
        device=device,
    )
    plot_classifier_history(classifier_history, run_dir / "classifier_history.png")

    _, test_loader = build_dataloader(
        split="test",
        feature_cfg=meta["feature_config"],
        batch_size=eval_cfg.classifier_batch_size,
        num_workers=eval_cfg.classifier_num_workers,
        training=False,
        subset_size=eval_cfg.classifier_test_subset,
        seed=eval_cfg.seed,
    )
    real_metrics = evaluate_classifier(classifier, test_loader, device)
    plot_confusion_matrix(real_metrics["confusion_matrix"], labels_sorted, run_dir / "real_test_confusion_matrix.png")

    generated_metadata_paths: list[Path] = []
    for label_idx, species_label in sorted(meta["idx_to_label"].items()):
        labels = torch.full((eval_cfg.generated_samples_per_class,), int(label_idx), dtype=torch.long)
        generated = generate_samples(
            model=model,
            scheduler=scheduler,
            labels=labels,
            feature_cfg=meta["feature_config"],
            device=device,
            num_samples=eval_cfg.generated_samples_per_class,
            seed=eval_cfg.seed + int(label_idx),
            guidance_scale=args.guidance_scale,
        )
        species_dir = ensure_dir(generated_eval_dir / species_label.replace(" ", "_"))
        generated_metadata_paths.append(
            export_generated_batch(
                mels=generated,
                labels=[species_label] * eval_cfg.generated_samples_per_class,
                output_dir=species_dir,
                feature_cfg=meta["feature_config"],
                seed=eval_cfg.seed + int(label_idx),
            )
        )

    combined_metadata = run_dir / "generated_eval_metadata.csv"
    with combined_metadata.open("w", newline="", encoding="utf-8") as handle:
        writer = None
        for path in generated_metadata_paths:
            with path.open("r", encoding="utf-8") as source:
                reader = csv.DictReader(source)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=reader.fieldnames)
                    writer.writeheader()
                for row in reader:
                    writer.writerow(row)

    generated_metrics = evaluate_generated_consistency(
        model=classifier,
        generated_metadata=combined_metadata,
        label_to_idx=meta["label_to_idx"],
        device=device,
    )
    listening_bundle = create_listening_test_bundle(
        feature_cfg=meta["feature_config"],
        generated_metadata=combined_metadata,
        output_dir=run_dir / "listening_test",
        bundle_size=eval_cfg.listening_test_size,
        seed=eval_cfg.seed,
    )

    summary = {
        "run_name": meta["run_name"],
        "checkpoint": str(args.checkpoint),
        "real_test_accuracy": real_metrics["accuracy"],
        "real_test_loss": real_metrics["loss"],
        "generated_target_accuracy": generated_metrics["generated_target_accuracy"],
        "guidance_scale": args.guidance_scale,
        "listening_test_bundle": listening_bundle,
        "labels": labels_sorted,
        "classifier_history": classifier_history,
    }
    save_json(run_dir / "metrics_summary.json", summary)
    save_json(run_dir / "generated_consistency_details.json", generated_metrics)
    save_json(run_dir / "real_test_metrics.json", real_metrics)
    save_json(run_dir / "evaluation_config.json", eval_cfg.to_dict())


if __name__ == "__main__":
    main()
