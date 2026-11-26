"""Face localization and optional classifier overlays for webcam frames."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .data import LABEL_TO_CLASS
from .predict import interpret_probability, predict_probability


def load_face_detector(cv2_module: Any | None = None) -> tuple[Any, Any]:
    """Load OpenCV's bundled frontal-face cascade and return it with OpenCV."""
    if cv2_module is None:
        try:
            import cv2 as cv2_module
        except ImportError as exc:
            raise RuntimeError(
                "Live face detection requires OpenCV. Install the camera-demo "
                "dependencies with 'python -m pip install -r requirements-live-demo.txt'."
            ) from exc

    cascade_path = Path(cv2_module.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2_module.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"Could not load OpenCV face detector: {cascade_path}")
    return cv2_module, detector


def annotate_frame(
    frame: np.ndarray,
    detector: Any,
    cv2_module: Any,
    *,
    model: Any | None = None,
    image_size: int = 128,
    threshold: float = 0.5,
    display_confidence_threshold: float = 0.8,
) -> tuple[np.ndarray, int]:
    """Draw face boxes and, when trained weights are available, classifier results."""
    gray = cv2_module.cvtColor(frame, cv2_module.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    cv2_module.putText(
        frame,
        f"Faces detected: {len(faces)}",
        (12, 28),
        cv2_module.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    for face_number, (x, y, width, height) in enumerate(faces, start=1):
        probability = None
        if model is not None:
            face_bgr = frame[y : y + height, x : x + width]
            face_rgb = cv2_module.cvtColor(face_bgr, cv2_module.COLOR_BGR2RGB)
            probability = predict_probability(model, Image.fromarray(face_rgb), image_size)
            label, confidence, uncertain = interpret_probability(
                probability,
                threshold=threshold,
                display_confidence_threshold=display_confidence_threshold,
            )
            status = (
                f"uncertain, leans {LABEL_TO_CLASS[label].replace('_', ' ')}"
                if uncertain
                else LABEL_TO_CLASS[label].replace("_", " ")
            )
            text = f"Face {face_number} [x={x}, y={y}]: {status} ({confidence:.0%})"
            color = (
                (0, 165, 255)
                if uncertain
                else ((0, 180, 0) if label else (0, 0, 220))
            )
        else:
            text = f"Face {face_number} [x={x}, y={y}]: detected"
            color = (0, 180, 220)

        cv2_module.rectangle(frame, (x, y), (x + width, y + height), color, 2)
        cv2_module.putText(
            frame,
            text,
            (x, max(y - 10, 20)),
            cv2_module.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    return frame, len(faces)
