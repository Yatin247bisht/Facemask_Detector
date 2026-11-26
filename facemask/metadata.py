"""Read and validate metadata saved alongside a trained classifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .data import CLASS_TO_LABEL


def load_metadata(path: str | Path) -> dict[str, Any]:
    metadata_path = Path(path)
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(
            "Model metadata is missing. Train the model again to create "
            "`artifacts/models/metadata.json`."
        ) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read model metadata: {exc}") from exc

    if not isinstance(metadata, dict):
        raise ValueError("Model metadata must be a JSON object.")
    try:
        image_size = int(metadata["image_size"])
        threshold = float(metadata.get("threshold", 0.5))
        display_confidence_threshold = float(
            metadata.get("display_confidence_threshold", 0.8)
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Model metadata must contain a valid image_size.") from exc
    expected_classes = {str(label): name for name, label in CLASS_TO_LABEL.items()}
    if metadata.get("classes") != expected_classes:
        raise ValueError(
            "Model metadata has a missing or incompatible class mapping. "
            "Expected 0=without_mask and 1=with_mask. Retrain with "
            "'python -m facemask.train' and use its matching model and metadata."
        )
    if image_size < 1:
        raise ValueError("Model image_size must be greater than zero.")
    if not 0 <= threshold <= 1:
        raise ValueError("Model threshold must be between 0 and 1.")
    if not 0.5 < display_confidence_threshold <= 1:
        raise ValueError(
            "display_confidence_threshold must be greater than 0.5 and at most 1."
        )
    metadata["image_size"] = image_size
    metadata["threshold"] = threshold
    metadata["display_confidence_threshold"] = display_confidence_threshold
    return metadata
