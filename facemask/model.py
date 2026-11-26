"""TensorFlow model construction and image input pipelines."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .data import DatasetSplits, ImageSample


def require_tensorflow() -> Any:
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required for training and model inference. "
            "Use Python 3.10–3.12 and install the dependencies with "
            "'python -m pip install -r requirements.txt'."
        ) from exc
    return tf


def build_model(image_size: int = 128) -> Any:
    """Build a compact binary classifier; one sigmoid output pairs with binary loss."""
    tf = require_tensorflow()
    layers = tf.keras.layers

    inputs = layers.Input(shape=(image_size, image_size, 3))
    x = layers.Rescaling(1.0 / 255)(inputs)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="face_mask_classifier")
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def make_datasets(
    splits: DatasetSplits,
    *,
    image_size: int = 128,
    batch_size: int = 32,
    seed: int = 42,
) -> tuple[Any, Any, Any]:
    tf = require_tensorflow()

    def dataset_for(samples: list[ImageSample], *, shuffle: bool) -> Any:
        if not samples:
            raise ValueError("A dataset split is empty; provide more images.")
        paths = [str(sample.path) for sample in samples]
        labels = [float(sample.label) for sample in samples]
        dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

        def load_image(path: Any, label: Any) -> tuple[Any, Any]:
            contents = tf.io.read_file(path)
            image = tf.io.decode_image(contents, channels=3, expand_animations=False)
            image.set_shape((None, None, 3))
            image = tf.image.resize(image, (image_size, image_size))
            return image, tf.expand_dims(label, axis=-1)

        dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
        if shuffle:
            dataset = dataset.shuffle(
                min(len(samples), 2048), seed=seed, reshuffle_each_iteration=True
            )
        return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return (
        dataset_for(splits.train, shuffle=True),
        dataset_for(splits.validation, shuffle=False),
        dataset_for(splits.test, shuffle=False),
    )


def load_saved_model(
    model_path: str | Path, *, image_size: int | None = None
) -> Any:
    path = Path(model_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {path}. Train a model first with "
            "'python -m facemask.train'."
        )
    tf = require_tensorflow()
    try:
        model = tf.keras.models.load_model(path)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Could not load model file {path}: {exc}") from exc

    validate_classifier_contract(model, path, image_size=image_size)
    return model


def validate_classifier_contract(
    model: Any,
    model_path: str | Path = "saved model",
    *,
    image_size: int | None = None,
) -> None:
    """Reject model artifacts whose input scale, shape, or binary output is incompatible."""
    path = Path(model_path)
    input_shape = getattr(model, "input_shape", None)
    output_shape = getattr(model, "output_shape", None)
    if (
        isinstance(input_shape, list)
        or input_shape is None
        or len(input_shape) != 4
        or input_shape[-1] != 3
    ):
        raise RuntimeError(
            f"Model {path} has incompatible input shape {input_shape!r}; "
            "expected (batch, height, width, 3). Retrain with 'python -m facemask.train'."
        )
    if image_size is not None and any(
        dimension not in (None, image_size) for dimension in input_shape[1:3]
    ):
        raise RuntimeError(
            f"Model {path} expects spatial input {input_shape[1:3]!r}, but metadata "
            f"specifies {image_size}x{image_size}. Use matching model and metadata files."
        )
    if (
        isinstance(output_shape, list)
        or output_shape is None
        or len(output_shape) != 2
        or output_shape[-1] != 1
    ):
        raise RuntimeError(
            f"Model {path} has incompatible output shape {output_shape!r}; expected "
            "(batch, 1) for the with_mask sigmoid score. Legacy two-output models "
            "cannot be interpreted safely; retrain with 'python -m facemask.train'."
        )

    rescaling_layers = [
        layer
        for layer in getattr(model, "layers", [])
        if layer.__class__.__name__ == "Rescaling"
    ]
    valid_rescaling = False
    for layer in rescaling_layers:
        scale = layer.get_config().get("scale")
        try:
            valid_rescaling = math.isclose(float(scale), 1.0 / 255.0, rel_tol=1e-5)
        except (TypeError, ValueError):
            valid_rescaling = False
        if valid_rescaling:
            break
    if not valid_rescaling:
        raise RuntimeError(
            f"Model {path} does not contain the expected Rescaling(1/255) layer. "
            "The app supplies RGB pixels in the 0–255 range; this model may use "
            "different preprocessing. Retrain with 'python -m facemask.train'."
        )
