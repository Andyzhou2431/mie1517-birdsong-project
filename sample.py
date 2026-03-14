from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from birdsong.inference import export_generated_batch, generate_samples, load_checkpoint
from birdsong.paths import ARTIFACTS_DIR, ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate bird-song samples from a trained diffusion checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--species", default=None)
    parser.add_argument("--label-idx", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--guidance-scale", type=float, default=2.5)
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    checkpoint_path = Path(args.checkpoint)
    model, scheduler, meta = load_checkpoint(checkpoint_path, device)
    model.eval()

    label_to_idx = meta["label_to_idx"]
    idx_to_label = meta["idx_to_label"]
    if args.species is None and args.label_idx is None:
        raise ValueError("Provide either --species or --label-idx.")
    if args.species is not None:
        label_idx = int(label_to_idx[args.species])
        species_label = args.species
    else:
        label_idx = int(args.label_idx)
        species_label = idx_to_label[label_idx]

    labels = torch.full((args.num_samples,), label_idx, dtype=torch.long)
    generated = generate_samples(
        model=model,
        scheduler=scheduler,
        labels=labels,
        feature_cfg=meta["feature_config"],
        device=device,
        num_samples=args.num_samples,
        seed=args.seed,
        guidance_scale=args.guidance_scale,
    )
    output_dir = Path(args.output_dir) if args.output_dir else ensure_dir(
        ARTIFACTS_DIR / "generated_audio" / meta["run_name"] / species_label.replace(" ", "_")
    )
    export_generated_batch(
        mels=generated,
        labels=[species_label] * args.num_samples,
        output_dir=output_dir,
        feature_cfg=meta["feature_config"],
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
