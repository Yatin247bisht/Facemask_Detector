"""Dataset discovery and deterministic, stratified splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split


CLASS_TO_LABEL = {"without_mask": 0, "with_mask": 1}
LABEL_TO_CLASS = {label: name for name, label in CLASS_TO_LABEL.items()}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class ImageSample:
    path: Path
    label: int


@dataclass(frozen=True)
class DatasetSplits:
    train: list[ImageSample]
    validation: list[ImageSample]
    test: list[ImageSample]


def discover_samples(dataset_dir: str | Path) -> list[ImageSample]:
    """Find valid images in the two expected class folders."""
    root = Path(dataset_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {root}. Expected folders "
            "'with_mask' and 'without_mask'."
        )

    samples: list[ImageSample] = []
    skipped = 0
    for class_name, label in CLASS_TO_LABEL.items():
        class_dir = root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Missing class folder: {class_dir}. Expected folders "
                "'with_mask' and 'without_mask'."
            )

        candidates = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        for path in candidates:
            try:
                with Image.open(path) as image:
                    image.verify()
            except (
                OSError,
                UnidentifiedImageError,
                ValueError,
                Image.DecompressionBombError,
            ):
                skipped += 1
                continue
            samples.append(ImageSample(path=path, label=label))

    if skipped:
        warnings.warn(
            f"Skipped {skipped} unreadable image file(s). "
            "Check the dataset if this was unexpected.",
            stacklevel=2,
        )

    counts = {label: sum(sample.label == label for sample in samples) for label in LABEL_TO_CLASS}
    empty_classes = [LABEL_TO_CLASS[label] for label, count in counts.items() if count == 0]
    if empty_classes:
        raise ValueError(
            "No readable images found for class(es): "
            + ", ".join(empty_classes)
            + f". Check the contents of {root}."
        )
    return samples


def split_samples(
    samples: list[ImageSample],
    *,
    test_fraction: float = 0.2,
    validation_fraction: float = 0.1,
    seed: int = 42,
) -> DatasetSplits:
    """Create reproducible train/validation/test splits with class proportions preserved."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    if not 0 < validation_fraction < 1 - test_fraction:
        raise ValueError("validation_fraction must be between 0 and 1 - test_fraction.")

    paths = list(range(len(samples)))
    labels = [sample.label for sample in samples]
    try:
        train_validation, test = train_test_split(
            paths,
            test_size=test_fraction,
            random_state=seed,
            stratify=labels,
        )
        train_labels = [labels[index] for index in train_validation]
        validation_relative_fraction = validation_fraction / (1 - test_fraction)
        train, validation = train_test_split(
            train_validation,
            test_size=validation_relative_fraction,
            random_state=seed,
            stratify=train_labels,
        )
    except ValueError as exc:
        raise ValueError(
            "Unable to make stratified train/validation/test splits. "
            "Add more readable images to each class."
        ) from exc

    return DatasetSplits(
        train=[samples[index] for index in train],
        validation=[samples[index] for index in validation],
        test=[samples[index] for index in test],
    )
