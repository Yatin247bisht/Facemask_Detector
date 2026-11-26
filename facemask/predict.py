"""Classify one image or run an optional OpenCV webcam preview."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from .data import CLASS_TO_LABEL, LABEL_TO_CLASS
from .metadata import load_metadata
from .model import load_saved_model

DEFAULT_DISPLAY_CONFIDENCE_THRESHOLD = 0.8


def interpret_probability(
    mask_probability: float,
    *,
    threshold: float = 0.5,
    display_confidence_threshold: float = DEFAULT_DISPLAY_CONFIDENCE_THRESHOLD,
) -> tuple[int, float, bool]:
    """Return suggested label, top-class score, and whether to show an uncertain state."""
    if not 0 <= threshold <= 1:
        raise ValueError("Decision threshold must be between 0 and 1.")
    if not 0.5 < display_confidence_threshold <= 1:
        raise ValueError("Display confidence threshold must be greater than 0.5 and at most 1.")
    if not np.isfinite(mask_probability) or not 0 <= mask_probability <= 1:
        raise ValueError("Mask probability must be a finite value between 0 and 1.")

    suggested_label = (
        CLASS_TO_LABEL["with_mask"]
        if mask_probability >= threshold
        else CLASS_TO_LABEL["without_mask"]
    )
    top_class_score = (
        mask_probability
        if suggested_label == CLASS_TO_LABEL["with_mask"]
        else 1.0 - mask_probability
    )
    return suggested_label, top_class_score, top_class_score < display_confidence_threshold


def predict_probability(model: object, image: Image.Image, image_size: int) -> float:
    """Return the model's probability that an RGB face crop shows a mask."""
    resized = image.convert("RGB").resize((image_size, image_size))
    batch = np.asarray(resized, dtype=np.float32)[None, ...]
    output_shape = getattr(model, "output_shape", None)
    if output_shape is not None:
        if isinstance(output_shape, list) or len(output_shape) != 2 or output_shape[-1] != 1:
            raise ValueError(
                "This app requires a single-sigmoid binary model with output shape "
                "(batch, 1). This model is incompatible; retrain it with "
                "'python -m facemask.train'."
            )
    predictions = np.asarray(model.predict(batch, verbose=0)).reshape(-1)
    if predictions.size != 1 or not np.isfinite(predictions[0]):
        raise ValueError(
            "The model returned an invalid prediction. A legacy two-output model may be "
            "incompatible; retrain with 'python -m facemask.train'."
        )
    probability = float(predictions[0])
    if not 0 <= probability <= 1:
        raise ValueError(f"The model returned a probability outside [0, 1]: {probability}.")
    return probability


def classify_image(
    model: object,
    image_path: Path,
    image_size: int,
    threshold: float,
    display_confidence_threshold: float = DEFAULT_DISPLAY_CONFIDENCE_THRESHOLD,
) -> None:
    try:
        with Image.open(image_path) as source:
            probability = predict_probability(model, source, image_size)
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Could not read image {image_path}: {exc}") from exc

    label, confidence, uncertain = interpret_probability(
        probability,
        threshold=threshold,
        display_confidence_threshold=display_confidence_threshold,
    )
    if uncertain:
        print(f"Prediction: uncertain (leans {LABEL_TO_CLASS[label]})")
    else:
        print(f"Prediction: {LABEL_TO_CLASS[label]}")
    print(f"Top-class score: {confidence:.1%} (with-mask score: {probability:.1%})")
    print("This is an image-classifier estimate, not a medical or safety determination.")


def run_webcam(
    model: object,
    image_size: int,
    threshold: float,
    camera_index: int,
    display_confidence_threshold: float = DEFAULT_DISPLAY_CONFIDENCE_THRESHOLD,
) -> None:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Webcam preview requires OpenCV. Install it with "
            "'python -m pip install -r requirements-webcam.txt'."
        ) from exc

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"Could not load OpenCV face detector: {cascade_path}")
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Could not open webcam {camera_index}. Check that it is connected and not in use."
        )

    try:
        print("Webcam preview started. Press q in the preview window to quit.")
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("The webcam stopped returning frames.")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
            for x, y, width, height in faces:
                face = cv2.cvtColor(frame[y : y + height, x : x + width], cv2.COLOR_BGR2RGB)
                probability = predict_probability(
                    model, Image.fromarray(face), image_size
                )
                label, confidence, uncertain = interpret_probability(
                    probability,
                    threshold=threshold,
                    display_confidence_threshold=display_confidence_threshold,
                )
                text = (
                    f"Uncertain (leans {LABEL_TO_CLASS[label]}, {confidence:.0%})"
                    if uncertain
                    else f"{LABEL_TO_CLASS[label]} ({confidence:.0%})"
                )
                color = (
                    (0, 165, 255)
                    if uncertain
                    else ((0, 180, 0) if label else (0, 0, 220))
                )
                cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
                cv2.putText(
                    frame, text, (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                )
            cv2.imshow("Face-mask classifier - press q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Path to a face image")
    source.add_argument("--webcam", action="store_true", help="Classify detected faces live")
    parser.add_argument(
        "--model", type=Path, default=Path("artifacts/models/face_mask_detector.keras")
    )
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--camera-index", type=int, default=0)
    args = parser.parse_args()

    metadata_path = args.metadata or args.model.with_name("metadata.json")
    try:
        metadata = load_metadata(metadata_path)
        image_size = metadata["image_size"]
        threshold = metadata["threshold"]
        display_confidence_threshold = metadata["display_confidence_threshold"]
        model = load_saved_model(args.model, image_size=image_size)
        if args.webcam:
            run_webcam(
                model,
                image_size,
                threshold,
                args.camera_index,
                display_confidence_threshold,
            )
        else:
            classify_image(
                model, args.image, image_size, threshold, display_confidence_threshold
            )
    except (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
