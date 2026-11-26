"""Train, evaluate, and save the face-mask classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import CLASS_TO_LABEL, discover_samples, split_samples
from .model import build_model, make_datasets, require_tensorflow


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("Dataset/data"))
    parser.add_argument("--models-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 1:
        parser.error("--epochs, --batch-size, and --image-size must be positive.")

    try:
        samples = discover_samples(args.dataset_dir)
        splits = split_samples(samples, seed=args.seed)
        train_data, validation_data, test_data = make_datasets(
            splits,
            image_size=args.image_size,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        tf = require_tensorflow()
        tf.keras.utils.set_random_seed(args.seed)

        model = build_model(args.image_size)
        args.models_dir.mkdir(parents=True, exist_ok=True)
        model_path = args.models_dir / "face_mask_detector.keras"
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=3, restore_best_weights=True
            )
        ]
        model.fit(
            train_data,
            validation_data=validation_data,
            epochs=args.epochs,
            callbacks=callbacks,
        )
        test_loss, test_accuracy = model.evaluate(test_data, return_dict=False, verbose=0)
        model.save(model_path)

        metadata = {
            "image_size": args.image_size,
            "threshold": 0.5,
            "classes": {
                str(label): class_name
                for class_name, label in CLASS_TO_LABEL.items()
            },
            "display_confidence_threshold": 0.8,
            "seed": args.seed,
            "split_sizes": {
                "train": len(splits.train),
                "validation": len(splits.validation),
                "test": len(splits.test),
            },
            "test_loss": float(test_loss),
            "test_accuracy": float(test_accuracy),
        }
        metadata_path = args.models_dir / "metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"Saved model: {model_path}")
        print(f"Saved metadata: {metadata_path}")
        print(f"Test loss: {test_loss:.4f} | test accuracy: {test_accuracy:.4f}")
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
