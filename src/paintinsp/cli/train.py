"""paint-train CLI and training pipeline."""
from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="paint-train", description="Train paint defect models")
    parser.add_argument("--model-type", choices=["detection", "segmentation", "anomaly", "classification"],
                        default="detection")
    parser.add_argument("--dataset", default="data/synthetic")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="runs/train")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--export-onnx", action="store_true")
    args = parser.parse_args()

    from paintinsp.config.loader import get_config
    from paintinsp.training.trainer import DefectTrainer

    config = get_config()
    config.training_model_type = args.model_type  # type: ignore[attr-defined]

    print(f"\n  🎨 PaintInsp Training")
    print(f"  Model: {args.model_type}  |  Dataset: {args.dataset}  |  Epochs: {args.epochs}")
    print(f"  Device: {args.device}  |  Batch: {args.batch_size}\n")

    trainer = DefectTrainer(config)
    trainer.train(
        model_type=args.model_type,
        dataset_path=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
        output_dir=args.output,
    )
