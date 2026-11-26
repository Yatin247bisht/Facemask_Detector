"""Evaluate a saved model on the reproducible held-out test split."""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import discover_samples, split_samples
from .metadata import load_metadata
from .model import load_saved_model, make_datasets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("Dataset/data"))
    parser.add_argument(
        "--model", type=Path, default=Path("artifacts/models/face_mask_detector.keras")
    )
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    metadata_path = args.metadata or args.model.with_name("metadata.json")
    try:
        metadata = load_metadata(metadata_path)
        image_size = metadata["image_size"]
        threshold = metadata["threshold"]
        samples = discover_samples(args.dataset_dir)
        splits = split_samples(samples, seed=args.seed)
        _, _, test_data = make_datasets(
            splits, image_size=image_size, batch_size=args.batch_size, seed=args.seed
        )
        model = load_saved_model(args.model, image_size=image_size)
        loss, accuracy = model.evaluate(test_data, verbose=0)
        probabilities = model.predict(test_data, verbose=0).reshape(-1)
        predictions = probabilities >= threshold
        actual = [sample.label == 1 for sample in splits.test]
        true_positive = sum(expected and predicted for expected, predicted in zip(actual, predictions))
        true_negative = sum(not expected and not predicted for expected, predicted in zip(actual, predictions))
        false_positive = sum(not expected and predicted for expected, predicted in zip(actual, predictions))
        false_negative = sum(expected and not predicted for expected, predicted in zip(actual, predictions))

        print(f"Test images: {len(splits.test)}")
        print(f"Loss: {loss:.4f} | accuracy: {accuracy:.4f}")
        print("Confusion matrix (rows: actual, columns: predicted; without_mask, with_mask):")
        print(f"                 predicted 0   predicted 1")
        print(f"actual 0 (no mask)      {true_negative:5d}         {false_positive:5d}")
        print(f"actual 1 (mask)         {false_negative:5d}         {true_positive:5d}")
    except (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
        parser.error(f"Evaluation failed: {exc}")


if __name__ == "__main__":
    main()
