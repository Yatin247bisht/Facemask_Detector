"""Resolve runtime model artifacts, including persistent deployment volumes."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping


def model_artifact_paths(
    project_root: str | Path,
    environ: Mapping[str, str] | None = None,
) -> tuple[Path, Path]:
    """Return model and metadata paths, overridable for deployment-mounted volumes."""
    variables = os.environ if environ is None else environ
    default_model = Path(project_root) / "artifacts" / "models" / "face_mask_detector.keras"
    model_path = Path(variables.get("FACEMASK_MODEL_PATH", str(default_model))).expanduser()
    metadata_path = Path(
        variables.get("FACEMASK_METADATA_PATH", str(model_path.with_name("metadata.json")))
    ).expanduser()
    return model_path, metadata_path
